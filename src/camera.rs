use glam::{Mat4, Vec2, Vec3};

pub struct Camera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    pub(crate) orthographic: bool,
    pub target: Vec3,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.30,
            pitch: 0.22,
            distance: 6.6,
            orthographic: false,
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
        let right = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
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

    pub(crate) fn frame(&mut self, center: Vec3, radius: f32) {
        self.target = center;
        self.distance = (radius.max(0.055) * 3.6).clamp(0.3, 24.0);
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        let half_height = self.distance * (41_f32.to_radians() * 0.5).tan();
        let projection = if self.orthographic {
            Mat4::orthographic_rh(
                -half_height * aspect,
                half_height * aspect,
                -half_height,
                half_height,
                0.05,
                50.0,
            )
        } else {
            Mat4::perspective_rh(41_f32.to_radians(), aspect, 0.05, 50.0)
        };
        let up = if self.pitch.abs() > 1.56 {
            Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos()).normalize()
        } else {
            Vec3::Y
        };
        projection * Mat4::look_at_rh(self.position(), self.target, up)
    }

    pub(crate) fn picking_ray(&self, uv: Vec2, aspect: f32) -> (Vec3, Vec3) {
        if !self.orthographic {
            return (self.position(), self.ray(uv, aspect));
        }
        let inverse = self.view_projection(aspect).inverse();
        let clip = Vec3::new(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 0.0);
        let near = inverse.project_point3(clip);
        (near, (self.target - self.position()).normalize())
    }

    pub(crate) fn visibility_eye(&self, point: Vec3) -> Vec3 {
        if !self.orthographic {
            return self.position();
        }
        let backward = (self.position() - self.target).normalize();
        point + backward * ((self.position() - point).dot(backward) - 0.05)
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
    fn top_orthographic_rays_are_parallel_with_distinct_origins() {
        let mut camera = Camera::for_body();
        camera.orient(0.0, std::f32::consts::FRAC_PI_2);
        camera.orthographic = true;
        let (a, da) = camera.picking_ray(Vec2::splat(0.5), 1.7);
        let (b, db) = camera.picking_ray(Vec2::splat(0.8), 1.7);
        assert!(a.distance(b) > 0.1);
        assert_eq!(da, db);
        let point = plane_intersection(a, da, Vec3::ZERO, Vec3::Y).unwrap();
        assert!(point.length() < 1e-4);
    }

    #[test]
    fn center_ray_points_toward_orbit_center() {
        let camera = Camera::default();
        let direction = camera.ray(Vec2::splat(0.5), 1.7);
        let point = plane_intersection(camera.position(), direction, Vec3::ZERO, Vec3::Z).unwrap();
        assert!(point.length() < 0.0001);
        assert!(plane_intersection(Vec3::Z, Vec3::X, Vec3::ZERO, Vec3::Z).is_none());
    }
}
