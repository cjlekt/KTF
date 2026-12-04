use eframe::egui::{self, Color32, Painter, Pos2, Rect, Response, Stroke, Vec2};
use glam::Vec3;

use super::{skeleton_display, BoneId, Editor, Model, SceneTool, SurfacePoint, TouchTool};
use crate::{camera::Camera, render::TopologyDisplay, surface_snap::Index};

pub(super) fn active_axes(model: &Model, tool: SceneTool, bone: BoneId) -> [Vec3; 4] {
    if tool == SceneTool::Translate {
        model.rig.anatomy_parent_axes(bone)
    } else {
        model.rig.joint_axes(bone)
    }
}

fn docks(rect: Rect, surface_points: bool) -> [Rect; 2] {
    let shading = egui::vec2(98., 34.);
    let tools_width = if surface_points { 225. } else { 128. };
    [
        Rect::from_min_size(
            rect.left_top() + Vec2::splat(11.),
            egui::vec2(tools_width, 34.),
        ),
        Rect::from_min_size(rect.right_bottom() - Vec2::splat(11.) - shading, shading),
    ]
}

pub(super) fn over_dock(rect: Rect, pointer: Pos2, surface_points: bool) -> bool {
    docks(rect, surface_points).iter().any(|dock| dock.contains(pointer))
}

fn button(
    ui: &egui::Ui,
    dock: Rect,
    kind: usize,
    index: usize,
    active: bool,
    label: &str,
    draw: impl FnOnce(&Painter, Pos2, Stroke),
) -> bool {
    let rect = Rect::from_min_size(
        dock.min + egui::vec2(4. + index as f32 * 30., 4.),
        egui::vec2(28., 26.),
    );
    let response = ui
        .interact(
            rect,
            ui.id().with(("scene_dock", kind, index)),
            egui::Sense::click(),
        )
        .on_hover_text(label);
    if active || response.hovered() {
        let fill = if active {
            Color32::from_rgb(58, 82, 134)
        } else {
            Color32::from_gray(62)
        };
        ui.painter().rect_filled(rect, 4., fill);
    }
    draw(
        ui.painter(),
        rect.center(),
        Stroke::new(1.3_f32, Color32::from_gray(227)),
    );
    response.clicked()
}

pub(super) fn hud(
    ui: &mut egui::Ui,
    rect: Rect,
    camera: &Camera,
    editor: &mut Editor,
    model: &Model,
    touch: &mut TouchTool,
) {
    let active = editor.doc.selected.last().copied();
    let tool = editor.scene_tool;
    if let Some(id) = active {
        draw_gizmo(ui.painter(), editor, model, camera, rect, id);
    }
    let [tools, shading] = docks(rect, editor.surface_points_active());
    for dock in [tools, shading] {
        ui.painter().rect(
            dock,
            6.,
            Color32::from_rgb(31, 35, 44),
            Stroke::new(1.0_f32, Color32::from_rgb(66, 73, 87)),
            egui::StrokeKind::Inside,
        );
    }
    for (i, (tool, label)) in [
        (
            SceneTool::Select,
            "Выбор кости мышью. Shift добавляет к выделению.",
        ),
        (
            SceneTool::Translate,
            "Перемещение. Потяните за цветную ось кости.",
        ),
        (
            SceneTool::Rotate,
            "Вращение. Потяните за цветное кольцо кости.",
        ),
        (
            SceneTool::SurfacePoints,
            "Опорные точки. Щёлкните по поверхности или потяните за ромбик.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        if button(
            ui,
            tools,
            0,
            i,
            editor.scene_tool == tool && *touch == TouchTool::Camera,
            label,
            |painter, c, stroke| {
                let path = |points: &[[f32; 2]]| {
                    painter.add(egui::Shape::line(
                        points.iter().map(|&[x, y]| c + egui::vec2(x, y)).collect(),
                        stroke,
                    ));
                };
                match tool {
                    SceneTool::Select => {
                        path(&[[-5., 8.], [-5., -8.], [7., 3.], [1., 3.], [-2., 8.]])
                    }
                    SceneTool::Translate => {
                        path(&[[-8., 0.], [8., 0.]]);
                        path(&[[0., -8.], [0., 8.]]);
                        for [x, y] in [[1., 0.], [-1., 0.], [0., 1.], [0., -1.]] {
                            path(&[
                                [5. * x - 2. * y, 5. * y + 2. * x],
                                [8. * x, 8. * y],
                                [5. * x + 2. * y, 5. * y - 2. * x],
                            ]);
                        }
                    }
                    SceneTool::Rotate => {
                        painter.circle_stroke(c, 6.3, stroke);
                        painter.line_segment(
                            [c + egui::vec2(5., -6.), c + egui::vec2(8., -3.)],
                            stroke,
                        );
                        painter.line_segment(
                            [c + egui::vec2(8., -3.), c + egui::vec2(8., -8.)],
                            stroke,
                        );
                    }
                    SceneTool::SurfacePoints => {
                        painter.add(egui::Shape::closed_line(diamond(c, 7.), stroke));
                    }
                }
            },
        ) {
            editor.scene_tool = tool;
            editor.dragging_surface_point = false;
            *touch = TouchTool::Camera;
            ui.ctx().request_repaint();
        }
    }
    if tool == SceneTool::SurfacePoints {
        let bounds = Rect::from_min_size(tools.min + egui::vec2(126., 4.), egui::vec2(95., 26.));
        let response = ui
            .put(
                bounds,
                egui::Button::new("Симметрия").selected(editor.surface_point_symmetry),
            )
            .on_hover_text(
                "Ставит и перемещает пары относительно средней плоскости модели в исходной позе.",
            );
        if response.clicked() {
            editor.toggle_surface_point_symmetry();
            ui.ctx().request_repaint();
        }
    }
    for (i, (mode, label)) in [
        (TopologyDisplay::Surface, "Поверхность"),
        (TopologyDisplay::Edges, "Поверхность с рёбрами топологии"),
        (TopologyDisplay::Wire, "Каркасная сетка"),
    ]
    .into_iter()
    .enumerate()
    {
        if button(
            ui,
            shading,
            1,
            i,
            editor.topology == mode,
            label,
            |painter, c, stroke| {
                let tile = Rect::from_center_size(c, Vec2::splat(14.));
                if mode != TopologyDisplay::Wire {
                    painter.rect_filled(tile, 2., Color32::from_rgb(118, 135, 161));
                }
                painter.rect_stroke(tile, 2., stroke, egui::StrokeKind::Inside);
                if mode != TopologyDisplay::Surface {
                    painter.line_segment([tile.left_center(), tile.right_center()], stroke);
                    painter.line_segment([tile.center_top(), tile.center_bottom()], stroke);
                }
            },
        ) && editor.topology != mode
        {
            editor.topology = mode;
            editor.topology_changed = true;
            ui.ctx().request_repaint();
        }
    }
    if rect.width() < 160. {
        return;
    }
    let (frame, label) = match active {
        Some(id) if tool == SceneTool::Translate => (active_axes(model, tool, id), "Оси родителя"),
        Some(id) => (active_axes(model, tool, id), "Оси кости"),
        None => ([camera.target, Vec3::X, Vec3::Y, Vec3::Z], "Мировые оси"),
    };
    compass(ui.painter(), camera, rect, frame, label);
}

fn diamond(center: Pos2, radius: f32) -> Vec<Pos2> {
    [
        egui::vec2(0., -radius),
        egui::vec2(radius, 0.),
        egui::vec2(0., radius),
        egui::vec2(-radius, 0.),
    ]
    .map(|offset| center + offset)
    .to_vec()
}

fn surface_point_at(
    depth: &Index,
    camera: &Camera,
    rect: Rect,
    cursor: Pos2,
) -> Option<SurfacePoint> {
    let uv = (cursor - rect.min) / rect.size();
    let (origin, ray) = camera.picking_ray(glam::Vec2::new(uv.x, uv.y), rect.aspect_ratio());
    let hit = depth.ray(origin, ray, 50.0, None)?;
    let [a, b, c] = depth.triangle(hit.face)?;
    let (_, weights) = crate::physics::ray_triangle(origin - ray * 1e-6, ray, a, b, c)?;
    Some(SurfacePoint {
        triangle: hit.face,
        barycentric: weights.to_array(),
    })
}

pub(super) fn surface_points(
    ui: &egui::Ui,
    response: &Response,
    editor: &mut Editor,
    model: &Model,
    camera: &Camera,
    depth: &Index,
) {
    let rect = response.rect;
    let view = skeleton_display::Overlay::new(ui, rect, camera, Some(depth));
    let project = |point: SurfacePoint| {
        // KTF-DESIGN: the same render triangle is sampled after each mesh update.
        // The stored weights never depend on the pose or the camera.
        let triangle = depth.triangle(point.triangle)?;
        view.pick_point(point.position(triangle))
            .filter(|&p| rect.contains(p))
    };
    if editor.surface_points_active() {
        let primary = egui::PointerButton::Primary;
        let in_scene = |p| rect.contains(p) && !over_dock(rect, p, true);
        let cursor = response.interact_pointer_pos().filter(|&p| in_scene(p));
        let nearest = |p: Pos2| {
            editor
                .doc
                .surface_points
                .iter()
                .enumerate()
                .filter_map(|(i, point)| Some((i, project(point.attachment)?.distance_sq(p))))
                .filter(|&(_, distance)| distance <= 64.0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        if response.drag_started_by(primary) {
            editor.selected_surface_point = ui
                .input(|i| i.pointer.press_origin())
                .filter(|&p| in_scene(p))
                .and_then(nearest);
            editor.dragging_surface_point = editor.selected_surface_point.is_some();
        } else if response.clicked_by(primary) {
            if let Some(cursor) = cursor {
                editor.selected_surface_point = nearest(cursor);
                if editor.selected_surface_point.is_none() {
                    if let Some(point) = surface_point_at(depth, camera, rect, cursor) {
                        editor.insert_surface_point(model, point);
                    }
                }
                ui.ctx().request_repaint();
            }
        }
        if editor.dragging_surface_point
            && (response.dragged_by(primary) || response.drag_stopped_by(primary))
        {
            if let Some((index, point)) = editor.selected_surface_point.zip(
                cursor.and_then(|p| surface_point_at(depth, camera, rect, p)),
            ) {
                editor.move_surface_point(model, index, point);
                ui.ctx().request_repaint();
            }
        }
        if !ui.input(|i| i.pointer.primary_down() && i.focused) {
            editor.dragging_surface_point = false;
        }
        if response.hovered()
            && !ui.ctx().wants_keyboard_input()
            && ui.input(|i| i.key_pressed(egui::Key::Delete))
        {
            editor.delete_surface_point();
            ui.ctx().request_repaint();
        }
    }

    let painter = ui.painter().with_clip_rect(rect);
    let selected = editor.selected_surface_point.filter(|_| editor.surface_points_active());
    let partner = selected.and_then(|id| editor.doc.surface_point_partner(id));
    for (index, marked) in editor.doc.surface_points.iter().enumerate() {
        let point = marked.attachment;
        if partner == Some(index)
            && selected.is_some_and(|id| editor.doc.surface_points[id].attachment == point)
        {
            continue;
        }
        if let Some(center) = project(point) {
            let (radius, color) = if selected == Some(index) {
                (7., Color32::from_rgb(255, 202, 105))
            } else if partner == Some(index) {
                (6., Color32::from_rgb(255, 224, 174))
            } else {
                (5., Color32::from_rgb(105, 212, 236))
            };
            painter.add(egui::Shape::convex_polygon(
                diamond(center, radius),
                color,
                Stroke::new(1.2_f32, Color32::from_rgb(23, 28, 35)),
            ));
        }
    }
}

fn axis_offsets(
    camera: &Camera,
    rect: Rect,
    [pivot, x, y, z]: [Vec3; 4],
    length: f32,
) -> Option<[Vec2; 3]> {
    let matrix = camera.view_projection(rect.aspect_ratio());
    let project = |p| skeleton_display::screen(matrix, rect, p);
    let origin = project(pivot)?;
    Some(
        [x, y, z].map(|axis| project(pivot + axis * length).map_or(Vec2::ZERO, |tip| tip - origin)),
    )
}

fn compass(
    painter: &Painter,
    camera: &Camera,
    rect: Rect,
    mut frame: [Vec3; 4],
    description: &str,
) {
    let projected = axis_offsets(camera, rect, frame, 0.24).unwrap_or_else(|| {
        frame[0] = camera.target;
        axis_offsets(camera, rect, frame, 0.24).unwrap_or_default()
    });
    let largest = projected
        .iter()
        .map(|p| p.length())
        .fold(0.001_f32, f32::max);
    let center = rect.right_top() + egui::vec2(-43., 39.);
    painter.circle_filled(center, 26., Color32::from_rgb(29, 33, 41));
    for (i, ((label, color), offset)) in skeleton_display::AXIS_STYLES
        .into_iter()
        .zip(projected)
        .enumerate()
    {
        let line = offset * (18. / largest);
        let tip = center + line;
        if line.length() > 2.5 {
            painter.line_segment([center, tip], Stroke::new(1.5_f32, color));
            painter.circle_filled(tip, 2.5, color);
        }
        let label_pos = if line.length() > 2.5 {
            tip + line.normalized() * 7.
        } else {
            center + [egui::vec2(8., 7.), egui::vec2(-8., 7.), egui::vec2(8., -7.)][i]
        };
        painter.text(
            label_pos,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(11.),
            color,
        );
    }
    painter.circle_filled(center, 2.1, Color32::from_gray(220));
    painter.text(
        center + egui::vec2(0., 29.),
        egui::Align2::CENTER_TOP,
        description,
        egui::FontId::proportional(10.),
        Color32::from_gray(165),
    );
}

fn marks(
    editor: &Editor,
    model: &Model,
    camera: &Camera,
    rect: Rect,
    id: BoneId,
) -> Vec<(usize, Vec<Pos2>)> {
    if matches!(editor.scene_tool, SceneTool::Select | SceneTool::SurfacePoints) {
        return Vec::new();
    }
    let axes = active_axes(model, editor.scene_tool, id);
    let matrix = camera.view_projection(rect.aspect_ratio());
    let project = |p| skeleton_display::screen(matrix, rect, p);
    let pivot = axes[0];
    let backward = (camera.position() - camera.target).normalize_or_zero();
    let right = Vec3::Y.cross(backward).normalize_or(Vec3::X);
    let Some((origin, reference)) = project(pivot).zip(project(pivot + right * 0.10)) else {
        return Vec::new();
    };
    let radius = (4.0 / origin.distance(reference).max(0.01)).clamp(0.015, 2.0);
    axes[1..]
        .iter()
        .enumerate()
        .filter_map(|(i, &axis)| {
            let axis = axis.try_normalize()?;
            let points = if editor.scene_tool == SceneTool::Rotate {
                let u = axis.any_orthonormal_vector();
                let v = axis.cross(u);
                (0..=48)
                    .map(|step| {
                        let angle = std::f32::consts::TAU * step as f32 / 48.;
                        pivot + radius * (u * angle.cos() + v * angle.sin())
                    })
                    .map(project)
                    .collect::<Option<Vec<_>>>()?
            } else {
                vec![origin, project(pivot + axis * radius)?]
            };
            Some((i, points))
        })
        .collect()
}

pub(super) fn pick_gizmo(
    editor: &Editor,
    model: &Model,
    camera: &Camera,
    rect: Rect,
    id: BoneId,
    pointer: Pos2,
) -> Option<(usize, Vec2)> {
    if over_dock(rect, pointer, editor.surface_points_active()) {
        return None;
    }
    marks(editor, model, camera, rect, id)
        .iter()
        .flat_map(|(axis, points)| {
            points.windows(2).filter_map(move |edge| {
                let v = edge[1] - edge[0];
                if v.length_sq() < 0.3 {
                    return None;
                }
                let t = ((pointer - edge[0]).dot(v) / v.length_sq()).clamp(0., 1.);
                let distance = pointer.distance(edge[0] + v * t);
                (distance < 9.).then_some((distance, *axis, v.normalized()))
            })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, axis, direction)| (axis, direction))
}

fn draw_gizmo(
    painter: &Painter,
    editor: &Editor,
    model: &Model,
    camera: &Camera,
    rect: Rect,
    id: BoneId,
) {
    for (i, points) in marks(editor, model, camera, rect, id) {
        let (axis, color) = skeleton_display::AXIS_STYLES[i];
        let tip = *points.last().unwrap();
        let wide = editor.drag.is_some_and(|(_, active, _)| active == i);
        painter.add(egui::Shape::line(
            points,
            Stroke::new(if wide { 3_f32 } else { 1.6 }, color),
        ));
        if editor.scene_tool == SceneTool::Translate {
            painter.circle_filled(tip, 3.6, color);
            painter.text(
                tip + egui::vec2(7., -7.),
                egui::Align2::CENTER_CENTER,
                axis,
                egui::FontId::proportional(12.),
                color,
            );
        }
    }
}
