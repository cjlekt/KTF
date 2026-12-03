use eframe::egui::{self, Color32, Painter, Pos2, Rect, Stroke};
use glam::{Mat4, Vec3};

use crate::{camera::Camera, surface_snap::Index};

#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub(super) struct Settings {
    pub ordinary: bool,
    pub polygonal: bool,
    pub in_front: bool,
    pub opacity: f32,
    pub pivots: bool,
    pub axes: bool,
    pub names: bool,
    pub edges: bool,
    pub vertices: bool,
    pub faces: bool,
    pub isolate: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ordinary: true,
            polygonal: true,
            in_front: true,
            opacity: 1.0,
            pivots: true,
            axes: false,
            names: false,
            edges: true,
            vertices: true,
            faces: false,
            isolate: false,
        }
    }
}

impl Settings {
    pub(super) fn panel(&mut self, ui: &mut egui::Ui, open: &mut bool) {
        super::workspace::section(ui, open, "Отображение скелета", |ui| {
            ui.checkbox(&mut self.ordinary, "Обычные кости");
            ui.checkbox(&mut self.polygonal, "Полигональные кости");
            ui.checkbox(&mut self.in_front, "X-Ray / In Front");
            ui.add(egui::Slider::new(&mut self.opacity, 0.0..=1.0).text("Непрозрачность тела"));
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.pivots, "Суставы");
                ui.checkbox(&mut self.axes, "Оси XYZ");
                ui.checkbox(&mut self.names, "Названия");
                ui.checkbox(&mut self.edges, "Рёбра");
                ui.checkbox(&mut self.vertices, "Вершины");
                ui.checkbox(&mut self.faces, "Грани");
            });
            ui.checkbox(&mut self.isolate, "Изолировать выделенную");
        });
    }
}

pub(super) const ACTIVE: Color32 = Color32::from_rgb(89, 245, 204);
pub(super) const JOINT: Color32 = Color32::from_rgb(137, 191, 251);
pub(super) const AXIS_STYLES: [(&str, Color32); 3] = [
    ("X", Color32::from_rgb(240, 98, 103)),
    ("Y", Color32::from_rgb(109, 210, 115)),
    ("Z", Color32::from_rgb(99, 155, 255)),
];

pub(super) fn visible(eye: Vec3, point: Vec3, depth: Option<&Index>) -> bool {
    let displacement = point - eye;
    let distance = displacement.length();
    depth.is_none_or(|index| {
        distance <= 0.002
            || index
                .ray(eye, displacement / distance, distance - 0.002, None)
                .is_none()
    })
}

pub(super) fn screen(matrix: Mat4, rect: Rect, point: Vec3) -> Option<Pos2> {
    let q = matrix * point.extend(1.0);
    (q.is_finite() && q.w > 0.0 && q.z >= 0.0 && q.z <= q.w).then(|| {
        rect.center() + egui::vec2(rect.width() * q.x / q.w, -rect.height() * q.y / q.w) * 0.5
    })
}

pub(super) struct Overlay<'a> {
    painter: Painter,
    rect: Rect,
    matrix: Mat4,
    camera: &'a Camera,
    depth: Option<&'a Index>,
}

impl<'a> Overlay<'a> {
    pub(super) fn new(
        ui: &egui::Ui,
        rect: Rect,
        camera: &'a Camera,
        depth: Option<&'a Index>,
    ) -> Self {
        Self {
            painter: ui.painter().with_clip_rect(rect),
            rect,
            matrix: camera.view_projection(rect.aspect_ratio()),
            camera,
            depth,
        }
    }

    pub(super) fn pick_point(&self, point: Vec3) -> Option<Pos2> {
        screen(self.matrix, self.rect, point)
            .filter(|_| visible(self.camera.visibility_eye(point), point, self.depth))
    }

    pub(super) fn hit_segment(&self, a: Vec3, b: Vec3, cursor: Pos2, radius: f32) -> Option<(f32, f32)> {
        let start = screen(self.matrix, self.rect, a)?;
        let end = screen(self.matrix, self.rect, b)?;
        let delta = end - start;
        let t = ((cursor - start).dot(delta) / delta.length_sq().max(0.001)).clamp(0., 1.);
        let distance = cursor.distance(start + delta * t);
        let point = a.lerp(b, t);
        let eye = self.camera.visibility_eye(point);
        (distance <= radius && visible(eye, point, self.depth)).then_some((distance, eye.distance(point)))
    }

    pub(super) fn line(&self, a: Vec3, b: Vec3, width: f32, color: Color32) {
        let project = |p| screen(self.matrix, self.rect, p);
        let Some((start, end)) = project(a).zip(project(b)) else {
            return;
        };
        let stroke = Stroke::new(width, color);
        if self.depth.is_none() {
            self.painter.line_segment([start, end], stroke);
            return;
        }
        let count = (start.distance(end) / 5.0).ceil().clamp(1.0, 40.0) as usize;
        for i in 0..count {
            let from = i as f32 / count as f32;
            let to = (i + 1) as f32 / count as f32;
            let point = a.lerp(b, (from + to) * 0.5);
            if visible(self.camera.visibility_eye(point), point, self.depth) {
                if let Some((p, q)) = project(a.lerp(b, from)).zip(project(a.lerp(b, to))) {
                    self.painter.line_segment([p, q], stroke);
                }
            }
        }
    }

    pub(super) fn face(&self, points: [Vec3; 3], fill: Color32) {
        let center = points.iter().sum::<Vec3>() / 3.0;
        if !visible(self.camera.visibility_eye(center), center, self.depth) {
            return;
        }
        let screened: Option<Vec<_>> = points
            .into_iter()
            .map(|point| screen(self.matrix, self.rect, point))
            .collect();
        if let Some(points) = screened {
            self.painter
                .add(egui::Shape::convex_polygon(points, fill, Stroke::NONE));
        }
    }

    pub(super) fn point(&self, point: Vec3, radius: f32, color: Color32) {
        if let Some(p) = self.pick_point(point) {
            self.painter.circle_filled(p, radius, color);
        }
    }

    pub(super) fn label(&self, origin: Vec3, name: &str, color: Color32) {
        if let Some(p) = self.pick_point(origin) {
            self.painter.text(
                p + egui::vec2(4., -4.),
                egui::Align2::LEFT_BOTTOM,
                name,
                egui::FontId::proportional(11.),
                color,
            );
        }
    }

    pub(super) fn axes(&self, [point, x, y, z]: [Vec3; 4], length: f32) {
        for (dir, (axis, color)) in [x, y, z].into_iter().zip(AXIS_STYLES) {
            let end = point + dir * length;
            self.line(point, end, 1.4, color);
            self.label(end, axis, color);
        }
    }
}
