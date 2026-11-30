//! Isolated G2 measurement of swept vertex AABBs on already captured geometry.
use eframe::egui_wgpu::wgpu::{self, util::DeviceExt};
use serde_json::json;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

const SHADER: &str = r#"
struct Bounds { lo: vec4f, hi: vec4f }
@group(0) @binding(0) var<storage, read> points: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> boxes: array<Bounds>;
@compute @workgroup_size(128)
fn swept(@builtin(global_invocation_id) tid: vec3u) {
    let vertex = tid.x;
    if vertex >= arrayLength(&boxes) { return; }
    let a = points[2u * vertex];
    let b = points[2u * vertex + 1u];
    let padding = 1e-6 + max(abs(a), abs(b)) * 9.536743e-7;
    boxes[vertex].lo = min(a, b) - padding;
    boxes[vertex].hi = max(a, b) + padding;
}
"#;

pub(crate) fn run(
    source: &Path,
    vertices: usize,
    output: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if !(1..=1_000_000).contains(&vertices) {
        return Err("Invalid vertex count".into());
    }
    let mut stream = File::open(source)?;
    // Abrupt pose and its predecessor, stored at the audit's actual vertex precision.
    let mut points = vec![[0f32; 3]; 2 * vertices];
    stream.seek(SeekFrom::Start((128 * vertices * 12) as u64))?;
    stream.read_exact(bytemuck::cast_slice_mut(&mut points))?;
    if points
        .iter()
        .flatten()
        .any(|x| !x.is_finite() || x.abs() > 1e12)
    {
        return Err("Non-finite or out-of-range geometry".into());
    }
    let pairs: Vec<[[f32; 4]; 2]> = (0..vertices)
        .map(|i| {
            let [x, y, z] = points[i];
            let [u, v, w] = points[i + vertices];
            [[x, y, z, 0.], [u, v, w, 0.]]
        })
        .collect();
    let results = pollster::block_on(measure(&pairs))?;
    serde_json::to_writer_pretty(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)?,
        &results,
    )?;
    Ok(())
}

async fn measure(pairs: &[[[f32; 4]; 2]]) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .ok_or("No WGPU compute adapter")?;
    let description = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default(), None)
        .await?;
    let source = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("G2 captured inputs"),
        contents: bytemuck::cast_slice(pairs),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let bytes = source.size();
    let buffer = |label, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let target = buffer(
        "G2 bounds",
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let readback = buffer(
        "G2 readback",
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("G2 swept bounds"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("G2 swept bounds"),
        layout: None,
        module: &shader,
        entry_point: Some("swept"),
        compilation_options: Default::default(),
        cache: None,
    });
    let args = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: source.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: target.as_entire_binding(),
            },
        ],
    });
    let dispatch = |download: bool| {
        let mut commands = device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &args, &[]);
            pass.dispatch_workgroups((pairs.len() as u32).div_ceil(128), 1, 1);
        }
        if download {
            commands.copy_buffer_to_buffer(&target, 0, &readback, 0, bytes);
        }
        queue.submit([commands.finish()]);
    };
    let ms = |start: Instant| start.elapsed().as_secs_f64() * 1000.;
    let (mut cpu, mut gpu_resident, mut gpu_exchange) = (Vec::new(), Vec::new(), Vec::new());
    let mut cpu_out = vec![[[0f32; 4]; 2]; pairs.len()];
    for repeat in 0..32 {
        let start = Instant::now();
        for ([a, b], [lo, hi]) in pairs.iter().zip(&mut cpu_out) {
            for axis in 0..4 {
                let pad = 1e-6 + a[axis].abs().max(b[axis].abs()) * 9.536743e-7;
                lo[axis] = a[axis].min(b[axis]) - pad;
                hi[axis] = a[axis].max(b[axis]) + pad;
            }
        }
        std::hint::black_box(&cpu_out);
        let cpu_time = ms(start);
        let start = Instant::now();
        dispatch(false);
        device.poll(wgpu::Maintain::Wait);
        let resident = ms(start);
        let start = Instant::now();
        queue.write_buffer(&source, 0, bytemuck::cast_slice(pairs));
        dispatch(true);
        let slice = readback.slice(..);
        let (done, result) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = done.send(status);
        });
        device.poll(wgpu::Maintain::Wait);
        result.recv()??;
        let mapped = slice.get_mapped_range();
        let bounds: &[[[f32; 4]; 2]] = bytemuck::cast_slice(&mapped);
        let transfer = ms(start);
        for ([a, b], [lo, hi]) in pairs.iter().zip(bounds) {
            for axis in 0..3 {
                if !(lo[axis] <= a[axis].min(b[axis]) && hi[axis] >= a[axis].max(b[axis])) {
                    return Err("WGPU returned a non-conservative vertex bound".into());
                }
            }
        }
        drop(mapped);
        readback.unmap();
        if repeat >= 2 {
            cpu.push(cpu_time);
            gpu_resident.push(resident);
            gpu_exchange.push(transfer);
        }
    }
    Ok(json!({
        "adapter": description.name, "backend": format!("{:?}", description.backend),
        "poses": [128, 129], "vertices": pairs.len(), "transfer_bytes_each_way": bytes,
        "cpu_ms": cpu, "gpu_resident_with_fence_ms": gpu_resident,
        "gpu_upload_dispatch_readback_ms": gpu_exchange, "all_bounds_conservative": true,
    }))
}
