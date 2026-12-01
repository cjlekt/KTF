use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Handle {
    Axis(Axis),
    Plane(Axis),
    Uniform,
}

struct Mark {
    handle: Handle,
    points: Vec<Pos2>,
    color: Color32,
}

impl Editor {
    fn marks(&self, rect: Rect) -> Vec<Mark> {
        let Some(pivot) = self.transform_pivot().filter(|_| self.show_gizmo) else {
            return Vec::new();
        };
        let view = (self.camera.position() - self.camera.target).normalize();
        let tuple = |p| screen(&self.camera, rect, p);
        let right = view.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
        let Some((a, b)) = tuple(pivot).zip(tuple(pivot + right * 0.10)) else {
            return Vec::new();
        };
        let size = (7.4 / a.distance(b).max(0.01)).clamp(0.015, 1.5);
        let mut marks = Vec::new();
        for (i, (axis, color)) in Axis::ALL
            .into_iter()
            .zip([
                Color32::LIGHT_RED,
                Color32::LIGHT_GREEN,
                Color32::LIGHT_BLUE,
            ])
            .enumerate()
        {
            let direction = self.direction(axis);
            let u = self.direction(Axis::ALL[(i + 1) % 3]);
            let v = self.direction(Axis::ALL[(i + 2) % 3]);
            let points = if self.tool == Transform::Rotate {
                (0..=48)
                    .map(|k| {
                        let t = std::f32::consts::TAU * k as f32 / 48.0;
                        pivot + (u * t.cos() + v * t.sin()) * size
                    })
                    .collect()
            } else {
                vec![pivot + direction * (0.25 * size), pivot + direction * size]
            };
            if let Some(points) = points.into_iter().map(tuple).collect() {
                marks.push(Mark {
                    handle: Handle::Axis(axis),
                    points,
                    color,
                });
            }
            if self.tool == Transform::Move {
                let points = [
                    (0.29, 0.29),
                    (0.49, 0.29),
                    (0.49, 0.49),
                    (0.29, 0.49),
                    (0.29, 0.29),
                ]
                .into_iter()
                .map(|(a, b)| tuple(pivot + (u * a + v * b) * size))
                .collect();
                if let Some(points) = points {
                    marks.push(Mark {
                        handle: Handle::Plane(axis),
                        points,
                        color,
                    });
                }
            }
        }
        if self.tool == Transform::Scale {
            marks.push(Mark {
                handle: Handle::Uniform,
                points: vec![a],
                color: Color32::WHITE,
            });
        }
        marks
    }

    pub(super) fn pick_gizmo(&self, rect: Rect, pointer: Pos2) -> Option<Handle> {
        self.marks(rect)
            .into_iter()
            .filter_map(|mark| {
                let mut distance = mark
                    .points
                    .windows(2)
                    .map(|edge| {
                        let direction = edge[1] - edge[0];
                        let t = ((pointer - edge[0]).dot(direction)
                            / direction.length_sq().max(0.001))
                        .clamp(0.0, 1.0);
                        pointer.distance(edge[0] + t * direction)
                    })
                    .fold(f32::INFINITY, f32::min);
                if mark.handle == Handle::Uniform {
                    distance = pointer.distance(mark.points[0]);
                }
                if matches!(mark.handle, Handle::Plane(_)) {
                    let mut min: f32 = 0.0;
                    let mut max: f32 = 0.0;
                    for edge in mark.points.windows(2) {
                        let d = edge[1] - edge[0];
                        let p = pointer - edge[0];
                        let cross = d.x * p.y - d.y * p.x;
                        min = min.min(cross);
                        max = max.max(cross);
                    }
                    if (min == 0.0 || max == 0.0) && min.abs().max(max.abs()) > 1.0 {
                        distance = 0.0;
                    }
                }
                (distance <= 6.0).then_some((distance, mark.handle))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, handle)| handle)
    }

    pub(super) fn draw_gizmo(&self, painter: &egui::Painter, rect: Rect) {
        if let Some(origin) = self
            .transform_pivot()
            .and_then(|p| screen(&self.camera, rect, p))
        {
            painter.circle_stroke(origin, 3.5, Stroke::new(1.2_f32, Color32::WHITE));
        }
        for mark in self.marks(rect) {
            let last = *mark.points.last().unwrap();
            if mark.points.len() > 1 {
                painter.add(egui::Shape::line(
                    mark.points,
                    Stroke::new(1.7_f32, mark.color),
                ));
            }
            match mark.handle {
                Handle::Uniform => {
                    painter.rect_filled(
                        Rect::from_center_size(last, egui::vec2(11., 11.)),
                        2.,
                        mark.color,
                    );
                }
                Handle::Axis(axis) if self.tool != Transform::Rotate => {
                    if self.tool == Transform::Scale {
                        painter.rect_filled(
                            Rect::from_center_size(last, egui::vec2(7., 7.)),
                            0.,
                            mark.color,
                        );
                    } else {
                        painter.circle_filled(last, 4., mark.color);
                    }
                    painter.text(
                        last + egui::vec2(8., -8.),
                        egui::Align2::CENTER_CENTER,
                        axis.label(),
                        egui::FontId::monospace(11.0),
                        mark.color,
                    );
                }
                _ => {}
            }
        }
    }
}
