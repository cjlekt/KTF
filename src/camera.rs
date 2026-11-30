use glam::{Mat4, Vec2, Vec3};

pub struct Camera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    pub target: Vec3,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.30,
            pitch: 0.22,
            distance: 6.6,
            target: Vec3::ZERO,
        }
    }
}

impl Camera {
    pub fn position(&self) -> Vec3 {
        self.target
            + self.distance
                * Vec3::new(
                    self.yaw.sin() * self.pitch.cos(),
                    self.pitch.sin(),
                    self.yaw.cos() * self.pitch.cos(),
                )
    }

    pub fn for_body() -> Self {
        Self {
            distance: 7.0,
            pitch: 0.05,
            yaw: 0.12,
            ..Self::default()
        }
    }

    pub fn pan(&mut self, delta: Vec2, viewport_height: f32) {
        let backward = (self.position() - self.target).normalize();
        let right = Vec3::Y.cross(backward).normalize();
        let up = backward.cross(right);
        let per_pixel = 2.0 * self.distance * (41_f32.to_radians() * 0.5).tan() / viewport_height;
        self.target += (up * delta.y - right * delta.x) * per_pixel;
    }

    pub(crate) fn orient(&mut self, yaw: f32, pitch: f32) {
        self.yaw = yaw;
        self.pitch = pitch;
    }

    pub fn orbit(&mut self, delta: Vec2) {
        self.yaw = (self.yaw - 0.009 * delta.x).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + 0.009 * delta.y).clamp(-1.45, 1.45);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (-delta * 0.0018).exp()).clamp(0.3, 24.0);
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(41_f32.to_radians(), aspect, 0.05, 50.0)
            * Mat4::look_at_rh(self.position(), self.target, Vec3::Y)
    }

    pub fn ray(&self, uv: Vec2, aspect: f32) -> Vec3 {
        let clip = Vec3::new(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 1.0);
        let far = self.view_projection(aspect).inverse().project_point3(clip);
        (far - self.position()).normalize()
    }
}

pub fn plane_intersection(origin: Vec3, ray: Vec3, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let denominator = normal.dot(ray);
    if denominator.abs() < 1e-5 {
        return None;
    }
    let t = normal.dot(point - origin) / denominator;
    (t > 0.0).then_some(origin + ray * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_ray_points_toward_orbit_center() {
        let camera = Camera::default();
        let direction = camera.ray(Vec2::splat(0.5), 1.7);
        let point = plane_intersection(camera.position(), direction, Vec3::ZERO, Vec3::Z).unwrap();
        assert!(point.length() < 0.0001);
        assert!(plane_intersection(Vec3::Z, Vec3::X, Vec3::ZERO, Vec3::Z).is_none());
    }
}
