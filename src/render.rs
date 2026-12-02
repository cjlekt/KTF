use bytemuck::{Pod, Zeroable};
use eframe::{
    egui,
    egui_wgpu::{self, wgpu, CallbackResources, ScreenDescriptor},
};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::{imported_rig::ImportedAppearance, microstructure::Vertex};

pub const DEPTH_BITS: u8 = 24;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_projection: [[f32; 4]; 4],
    eye_and_grid: [f32; 4],
    options: [f32; 4],
    details: [f32; 4],
    backlight: [f32; 4],
    display_style: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct StaticVertex {
    uv: [f32; 2],
    rest: [f32; 3],
}

impl From<&Vertex> for StaticVertex {
    fn from(vertex: &Vertex) -> Self {
        Self { uv: vertex.uv, rest: vertex.dsn.rest_position }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DynamicVertex {
    position: [f32; 3],
    normal: [f32; 3],
    edge_and_mask: [f32; 2],
    strain: [[i16; 4]; 2],
    rotation: [i16; 4],
    raw_metric: [[i16; 4]; 2],
    optics: [f32; 3],
}

impl From<&Vertex> for DynamicVertex {
    fn from(v: &Vertex) -> Self {
        Self {
            position: v.position, normal: v.normal, edge_and_mask: v.edge_and_mask,
            strain: v.dsn.strain, rotation: v.dsn.rotation, raw_metric: v.dsn.raw_metric,
            optics: v.optics,
        }
    }
}

#[derive(Default, serde::Serialize)]
pub(crate) struct Upload {
    dynamic_bytes: usize,
    static_bytes: usize,
    staging_growths: usize,
    rayon_workers_seen: u32,
}

struct Resources {
    pipeline: wgpu::RenderPipeline,
    binding: wgpu::BindGroup,
    uniforms: wgpu::Buffer,
    vertices: wgpu::Buffer,
    static_vertices: wgpu::Buffer,
    static_data: Vec<StaticVertex>,
    staging: Vec<DynamicVertex>,
    indices: wgpu::Buffer,
    index_count: u32,
    materials: Vec<wgpu::BindGroup>,
    ranges: Vec<(std::ops::Range<u32>, usize)>,
    srgb: bool,
}

struct BakedNormal(wgpu::TextureView, wgpu::Sampler);

fn baked_normal_texture(state: &egui_wgpu::RenderState) -> (wgpu::TextureView, wgpu::Sampler) {
    static MIPS: std::sync::OnceLock<Vec<image::RgbaImage>> = std::sync::OnceLock::new();
    let mips = MIPS.get_or_init(|| {
        let mut base = image::load_from_memory_with_format(
            include_bytes!("../assets/body-normal.png"),
            image::ImageFormat::Png,
        )
        .expect("bundled body normal map")
        .into_rgba8();
        // The supplied PNG encodes neutral XY as sRGB 188, which is 0.5 in linear space.
        let linear: [u8; 256] = std::array::from_fn(|i| {
            let x = i as f32 / 255.0;
            let x = if x < 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
            (x * 255.0).round() as u8
        });
        for pixel in base.pixels_mut() {
            for component in &mut pixel.0[..3] {
                *component = linear[*component as usize];
            }
        }
        let mut levels = vec![base];
        while let Some(previous) = levels.last().filter(|m| m.width() > 1 || m.height() > 1) {
            levels.push(image::imageops::resize(
                previous,
                (previous.width() / 2).max(1),
                (previous.height() / 2).max(1),
                image::imageops::FilterType::Triangle,
            ));
        }
        levels
    });
    let texture = state.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("KTF baked body normals"),
        size: wgpu::Extent3d {
            width: mips[0].width(),
            height: mips[0].height(),
            depth_or_array_layers: 1,
        },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, data) in mips.iter().enumerate() {
        state.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(data.width() * 4),
                rows_per_image: Some(data.height()),
            },
            wgpu::Extent3d {
                width: data.width(),
                height: data.height(),
                depth_or_array_layers: 1,
            },
        );
    }
    let sampler = state.device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    (texture.create_view(&Default::default()), sampler)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    base: [f32; 4],
    pbr: [f32; 4],
    emissive: [f32; 4],
    controls: [f32; 4],
}

fn material_image(
    state: &egui_wgpu::RenderState,
    image: &image::RgbaImage,
    srgb: bool,
) -> wgpu::TextureView {
    let max = state.device.limits().max_texture_dimension_2d;
    let scale = (max as f32 / image.width().max(image.height()) as f32).min(1.0);
    let resized = (scale < 1.0).then(|| {
        image::imageops::resize(
            image,
            ((image.width() as f32 * scale) as u32).max(1),
            ((image.height() as f32 * scale) as u32).max(1),
            image::imageops::FilterType::Triangle,
        )
    });
    let image = resized.as_ref().unwrap_or(image);
    let size = wgpu::Extent3d {
        width: image.width(),
        height: image.height(),
        depth_or_array_layers: 1,
    };
    let texture = state.device.create_texture_with_data(
        &state.queue,
        &wgpu::TextureDescriptor {
            label: Some("Imported PBR image"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if srgb {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        image.as_raw(),
    );
    texture.create_view(&Default::default())
}

fn material_groups(
    state: &egui_wgpu::RenderState,
    layout: &wgpu::BindGroupLayout,
    appearance: Option<&ImportedAppearance>,
    index_count: u32,
) -> (Vec<wgpu::BindGroup>, Vec<(std::ops::Range<u32>, usize)>) {
    let white = material_image(
        state,
        &image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])),
        false,
    );
    let sampler = state.device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let mut cache = std::collections::HashMap::new();
    let mut groups = Vec::new();
    for material in std::iter::once(None).chain(
        appearance
            .into_iter()
            .flat_map(|a| a.materials.iter().map(Some)),
    ) {
        let mut params = MaterialUniform::zeroed();
        let mut views = [&white; 5];
        if let Some(m) = material {
            for (slot, id) in m.textures.into_iter().enumerate() {
                if let Some((id, image)) =
                    id.and_then(|i| appearance?.images.get(i)?.as_ref().map(|im| (i, im)))
                {
                    let srgb = slot == 0 || slot == 4;
                    cache
                        .entry((id, srgb))
                        .or_insert_with(|| material_image(state, image, srgb));
                }
            }
            for (slot, id) in m.textures.into_iter().enumerate() {
                if let Some(view) = id.and_then(|id| cache.get(&(id, slot == 0 || slot == 4))) {
                    views[slot] = view;
                }
            }
            params = MaterialUniform {
                base: m.base,
                pbr: m.pbr,
                emissive: [m.emissive[0], m.emissive[1], m.emissive[2], 0.0],
                controls: [
                    1.0,
                    if std::ptr::eq(views[1], &white) {
                        0.0
                    } else {
                        1.0
                    },
                    m.occlusion,
                    0.0,
                ],
            };
        }
        let uniform = state
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Imported PBR factors"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::Sampler(&sampler),
        });
        entries.extend(
            views
                .into_iter()
                .enumerate()
                .map(|(i, view)| wgpu::BindGroupEntry {
                    binding: i as u32 + 2,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        groups.push(state.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("KTF material"),
            layout,
            entries: &entries,
        }));
    }
    let mut ranges: Vec<(std::ops::Range<u32>, usize)> = Vec::new();
    if let Some(appearance) = appearance.filter(|a| a.face_material.len() as u32 * 9 == index_count)
    {
        for (i, material) in appearance.face_material.iter().enumerate() {
            let material = material.map_or(0, |m| m + 1);
            let start = i as u32 * 9;
            if let Some((range, _)) = ranges.last_mut().filter(|(_, id)| *id == material) {
                range.end += 9;
            } else {
                ranges.push((start..start + 9, material));
            }
        }
    } else {
        ranges.push((0..index_count, 0));
    }
    (groups, ranges)
}

pub fn set_imported_materials(state: &egui_wgpu::RenderState, appearance: &ImportedAppearance) {
    let mut renderer = state.renderer.write();
    let gpu = renderer
        .callback_resources
        .get_mut::<Resources>()
        .expect("KTF renderer initialized");
    (gpu.materials, gpu.ranges) = material_groups(
        state,
        &gpu.pipeline.get_bind_group_layout(1),
        Some(appearance),
        gpu.index_count,
    );
}

pub fn init(state: &egui_wgpu::RenderState, vertices: &[Vertex], indices: &[u32]) {
    let device = &state.device;
    let shader = device.create_shader_module(wgpu::include_wgsl!("surface.wgsl"));
    let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("KTF camera"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("KTF surface"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[
                wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<DynamicVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 3 => Float32x2, 5 => Snorm16x4, 6 => Snorm16x4, 7 => Snorm16x4, 8 => Snorm16x4, 9 => Snorm16x4, 10 => Float32x3],
                },
                wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<StaticVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![2 => Float32x2, 4 => Float32x3],
                },
            ],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(state.target_format.into())],
        }),
        multiview: None,
        cache: None,
    });
    let (normal_view, normal_sampler) = {
        let mut renderer = state.renderer.write();
        let resources = &mut renderer.callback_resources;
        if resources.get::<BakedNormal>().is_none() {
            let (view, sampler) = baked_normal_texture(state);
            resources.insert(BakedNormal(view, sampler));
        }
        let cached = resources
            .get::<BakedNormal>()
            .expect("baked normals initialized");
        (cached.0.clone(), cached.1.clone())
    };
    let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("KTF camera binding"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&normal_sampler),
            },
        ],
    });
    let staging: Vec<_> = vertices.iter().map(DynamicVertex::from).collect();
    let static_data: Vec<_> = vertices.iter().map(StaticVertex::from).collect();
    let static_vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("KTF static vertex attributes"),
        contents: bytemuck::cast_slice(&static_data),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    });
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("KTF surface vertices"),
        contents: bytemuck::cast_slice(&staging),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("KTF surface triangles"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let (materials, ranges) = material_groups(
        state,
        &pipeline.get_bind_group_layout(1),
        None,
        indices.len() as u32,
    );
    state.renderer.write().callback_resources.insert(Resources {
        pipeline,
        binding,
        uniforms,
        vertices: vertex_buffer,
        static_vertices,
        static_data,
        staging,
        indices: index_buffer,
        index_count: indices.len() as u32,
        materials,
        ranges,
        srgb: state.target_format.is_srgb(),
    });
}

#[derive(Clone, Copy)]
pub struct SkinLighting {
    pub scattering: bool,
    pub intensity: f32,
    pub angle_degrees: f32,
}

impl Default for SkinLighting {
    fn default() -> Self {
        Self {
            scattering: true,
            intensity: 0.53,
            angle_degrees: 0.0,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum TopologyDisplay {
    #[default]
    Surface,
    Edges,
    Wire,
}

#[derive(Clone, Copy)]
pub struct Display {
    pub grid: bool,
    pub body: bool,
    pub opacity: f32,
    pub mask: bool,
    pub joint_weights: bool,
    pub clay: bool,
    pub topology: TopologyDisplay,
    pub relief: bool,
    pub normal_map: bool,
    pub animated_folds: bool,
    pub folds_only: bool,
    pub dsn: bool,
    pub strain: bool,
    pub polygon_strain: bool,
    pub lighting: SkinLighting,
}

impl Resources {
    fn upload(&mut self, queue: &wgpu::Queue, vertices: &[Vertex], parallel: bool) -> Upload {
        assert_eq!(vertices.len(), self.static_data.len(), "surface topology changed without init");
        let growth = self.staging.capacity();
        self.staging.resize(vertices.len(), DynamicVertex::zeroed());
        let workers = std::sync::atomic::AtomicU64::new(0);
        let reservation = (parallel && vertices.len() >= 8192)
            .then(|| crate::ipc_native::COMPUTE.try_lock().ok()).flatten();
        if let Some(pool) = reservation.as_ref().and_then(|_| crate::core::pool()) {
            use rayon::prelude::*;
            pool.install(|| {
                self.staging.par_chunks_mut(4096).zip(vertices.par_chunks(4096)).for_each(|(out, input)| {
                    if let Some(i) = rayon::current_thread_index().filter(|&i| i < 64) {
                        workers.fetch_or(1u64 << i, std::sync::atomic::Ordering::Relaxed);
                    }
                    for (out, vertex) in out.iter_mut().zip(input) { *out = vertex.into(); }
                });
            });
        } else {
            for (out, vertex) in self.staging.iter_mut().zip(vertices) { *out = vertex.into(); }
        }
        let mut static_dirty = false;
        for (previous, vertex) in self.static_data.iter_mut().zip(vertices) {
            let current = StaticVertex::from(vertex);
            if *previous != current {
                *previous = current;
                static_dirty = true;
            }
        }
        if static_dirty {
            queue.write_buffer(&self.static_vertices, 0, bytemuck::cast_slice(&self.static_data));
        }
        queue.write_buffer(&self.vertices, 0, bytemuck::cast_slice(&self.staging));
        Upload {
            dynamic_bytes: std::mem::size_of_val(self.staging.as_slice()),
            static_bytes: if static_dirty { std::mem::size_of_val(self.static_data.as_slice()) } else { 0 },
            staging_growths: usize::from(self.staging.capacity() != growth),
            rayon_workers_seen: workers.into_inner().count_ones(),
        }
    }
}

pub fn upload(state: &egui_wgpu::RenderState, vertices: &[Vertex], parallel: bool) -> Upload {
    state.renderer.write().callback_resources.get_mut::<Resources>()
        .expect("KTF renderer is initialized").upload(&state.queue, vertices, parallel)
}

pub fn draw(
    painter: &egui::Painter,
    rect: egui::Rect,
    view_projection: Mat4,
    eye: Vec3,
    display: Display,
) {
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        DrawSurface {
            view_projection,
            eye,
            display,
            viewport_height: rect.height(),
        },
    ));
}

struct DrawSurface {
    view_projection: Mat4,
    eye: Vec3,
    display: Display,
    viewport_height: f32,
}

impl egui_wgpu::CallbackTrait for DrawSurface {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let gpu = resources
            .get_mut::<Resources>()
            .expect("KTF renderer is initialized");
        let lamp = Quat::from_rotation_y(self.display.lighting.angle_degrees.to_radians())
            * self.view_projection.row(3).truncate().normalize_or_zero();
        let uniforms = Uniforms {
            view_projection: self.view_projection.to_cols_array_2d(),
            eye_and_grid: self
                .eye
                .extend(u8::from(self.display.grid) as f32)
                .to_array(),
            options: [
                u8::from(gpu.srgb) as f32,
                u8::from(self.display.body) as f32,
                u8::from(self.display.mask) as f32,
                (u8::from(self.display.relief)
                    + 2 * u8::from(self.display.normal_map)
                    + 4 * u8::from(self.display.animated_folds)) as f32,
            ],
            details: [
                (u8::from(self.display.dsn) + u8::from(self.display.folds_only)) as f32,
                self.view_projection.row(1).truncate().length()
                    * self.viewport_height
                    * screen.pixels_per_point
                    * 0.5,
                (u8::from(self.display.strain) + 2 * u8::from(self.display.polygon_strain)) as f32,
                u8::from(self.display.lighting.scattering) as f32,
            ],
            backlight: lamp.extend(self.display.lighting.intensity).to_array(),
            display_style: [self.display.opacity, u8::from(self.display.joint_weights) as f32,
                u8::from(self.display.clay) as f32, self.display.topology as u8 as f32],
        };
        queue.write_buffer(&gpu.uniforms, 0, bytemuck::bytes_of(&uniforms));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let gpu = &resources
            .get::<Resources>()
            .expect("KTF renderer is initialized");
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(0, &gpu.binding, &[]);
        pass.set_vertex_buffer(0, gpu.vertices.slice(..));
        pass.set_vertex_buffer(1, gpu.static_vertices.slice(..));
        pass.set_index_buffer(gpu.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (range, material) in &gpu.ranges {
            pass.set_bind_group(1, &gpu.materials[*material], &[]);
            pass.draw_indexed(range.clone(), 0, 0..1);
        }
    }
}
