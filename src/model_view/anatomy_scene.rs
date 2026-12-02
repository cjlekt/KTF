use eframe::egui::{self, Color32, Painter, Pos2, Rect, Stroke, Vec2};
use glam::Vec3;

use super::{skeleton_display, BoneId, Editor, Model, SceneTool, TouchTool};
use crate::{camera::Camera, render::TopologyDisplay};

const AXES: [(&str, Color32); 3] = [
    ("X", Color32::from_rgb(240, 98, 103)),
    ("Y", Color32::from_rgb(109, 210, 115)),
    ("Z", Color32::from_rgb(99, 155, 255)),
];

fn docks(rect: Rect) -> [Rect; 2] {
    let size = egui::vec2(98., 34.);
    [
        Rect::from_min_size(rect.left_top() + Vec2::splat(11.), size),
        Rect::from_min_size(rect.right_bottom() - Vec2::splat(11.) - size, size),
    ]
}

pub(super) fn over_dock(rect: Rect, pointer: Pos2) -> bool {
    docks(rect).iter().any(|dock| dock.contains(pointer))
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
    if let Some(&id) = editor.doc.selected.last() {
        draw_gizmo(ui.painter(), editor, model, camera, rect, id);
    }
    let [tools, shading] = docks(rect);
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
                }
            },
        ) {
            editor.scene_tool = tool;
            *touch = TouchTool::Camera;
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
    if rect.width() >= 160. {
        let c = rect.right_top() + egui::vec2(-40., 42.);
        let matrix = camera.view_projection(rect.aspect_ratio());
        let project_direction = |axis: Vec3| {
            let direction = matrix * axis.extend(0.);
            egui::vec2(direction.x * rect.aspect_ratio(), -direction.y)
                * (21. / matrix.y_axis.truncate().length().max(0.001))
        };
        let projected = [Vec3::X, Vec3::Y, Vec3::Z].map(project_direction);
        let largest = projected.iter().map(|p| p.length()).fold(1_f32, f32::max);
        ui.painter()
            .circle_filled(c, 26., Color32::from_rgb(29, 33, 41));
        for ((label, color), offset) in AXES.into_iter().zip(projected) {
            let tip = c + offset * (18. / largest);
            ui.painter()
                .line_segment([c, tip], Stroke::new(1.5_f32, color));
            ui.painter().circle_filled(tip, 2.5, color);
            ui.painter().text(
                tip + (tip - c).normalized() * 7.,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(11.),
                color,
            );
        }
        ui.painter().circle_filled(c, 2.1, Color32::from_gray(220));
    }
}

fn marks(
    editor: &Editor,
    model: &Model,
    camera: &Camera,
    rect: Rect,
    id: BoneId,
) -> Vec<(usize, Vec<Pos2>)> {
    if editor.scene_tool == SceneTool::Select {
        return Vec::new();
    }
    let axes = if editor.scene_tool == SceneTool::Translate {
        model.rig.anatomy_parent_axes(id)
    } else {
        model.rig.joint_axes(id)
    };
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
    if over_dock(rect, pointer) {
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
        let (axis, color) = AXES[i];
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
