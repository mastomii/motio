//! Display transforms shared by the presenter, preview images and screenshots.

use ffmpeg_next as ff;
mod bars;
pub use bars::Bars;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    // Before rotation, in square pixels.
    source: (u32, u32),
    pub turns: u8,
    pub crop: Option<(u32, u32)>,
    /// Detected margins per side, in pre-rotation square pixels. None disables detection.
    pub auto_trim: Option<(u32, u32)>,
    pub zoom: u16,
}

impl Geometry {
    pub fn from_stream(st: &ff::format::stream::Stream) -> Self {
        let (w, h, sar) = unsafe {
            let par = &*st.parameters().as_ptr();
            let sar = (*st.as_ptr()).sample_aspect_ratio;
            (par.width.max(1), par.height.max(1), if sar.num > 0 && sar.den > 0 { sar } else { par.sample_aspect_ratio })
        };
        let side = st.side_data().find(|s| s.kind() == ff::packet::side_data::Type::DisplayMatrix);
        // FFmpeg reports counterclockwise angles. The UI uses clockwise turns.
        let angle = side
            .filter(|s| s.data().len() >= std::mem::size_of::<[i32; 9]>())
            .map(|s| unsafe { -ff::ffi::av_display_rotation_get(s.data().as_ptr().cast()) })
            .or_else(|| st.metadata().get("rotate")?.parse().ok())
            .unwrap_or(0.0);
        Self::new(w as u32, h as u32, sar.num, sar.den, angle)
    }

    fn new(w: u32, h: u32, num: i32, den: i32, angle: f64) -> Self {
        let width = if num > 0 && den > 0 { (w as f64 * num as f64 / den as f64).round() as u32 } else { w };
        let turns = ((angle / 90.0).round() as i32).rem_euclid(4) as u8;
        Self { source: (width.max(1), h), turns, crop: None, auto_trim: None, zoom: 100 }
    }

    pub fn orient(self, (w, h): (u32, u32)) -> (u32, u32) {
        if self.turns % 2 == 1 { (h, w) } else { (w, h) }
    }

    pub fn size(self) -> (u32, u32) {
        let (x, y) = self.auto_trim.unwrap_or_default();
        let full = self.orient((self.source.0 - 2 * x, self.source.1 - 2 * y));
        self.crop.map_or(full, |ratio| crate::render::fit(full, ratio))
    }

    // Keep the scaling graph within the window budget even for large zooms.
    pub fn output_size(self, window: (u32, u32)) -> (u32, u32) {
        self.orient(crate::render::fit(window, self.orient(self.source)))
    }

    /// Inverse transform around the centre, from display UVs to texture UVs.
    pub fn matrix(self) -> [f32; 4] {
        let (fw, fh) = self.orient(self.source);
        let (w, h) = self.size();
        let scale = 100.0 / self.zoom as f32;
        let (x, y) = (scale * w as f32 / fw as f32, scale * h as f32 / fh as f32);
        match self.turns {
            1 => [0.0, y, -x, 0.0],
            2 => [-x, 0.0, 0.0, -y],
            3 => [0.0, -y, x, 0.0],
            _ => [x, 0.0, 0.0, y],
        }
    }

    pub fn sampler(self, (w, h): (u32, u32), (ow, oh): (u32, u32)) -> impl Fn(u32, u32) -> (usize, usize) {
        let [a, b, c, d] = self.matrix();
        move |x, y| {
            let u = (x as f32 + 0.5) / ow as f32 - 0.5;
            let v = (y as f32 + 0.5) / oh as f32 - 0.5;
            let ix = ((a * u + b * v + 0.5) * w as f32) as u32;
            let iy = ((c * u + d * v + 0.5) * h as f32) as u32;
            (ix.min(w - 1) as usize, iy.min(h - 1) as usize)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anamorphic_and_rotated_sources_fit_in_display_space() {
        let pal = Geometry::new(720, 576, 16, 15, 0.0);
        assert_eq!(pal.size(), (768, 576));
        assert_eq!(pal.output_size((1920, 1080)), (1440, 1080));
        let phone = Geometry::new(1920, 1080, 0, 0, 90.0);
        assert_eq!(phone.size(), (1080, 1920));
        assert_eq!(phone.output_size((720, 1280)), (1280, 720));
        let sample = phone.sampler((3, 2), (2, 3));
        assert_eq!(sample(0, 0), (0, 1));
        assert_eq!(sample(1, 2), (2, 0));
    }

    #[test]
    fn cropping_and_zoom_are_centered() {
        let mut g = Geometry::new(1920, 1080, 1, 1, 0.0);
        g.crop = Some((4, 3));
        assert_eq!(g.size(), (1440, 1080));
        g.zoom = 200;
        let sample = g.sampler((1920, 1080), (1440, 1080));
        assert_eq!(sample(0, 0), (600, 270));
        assert_eq!(sample(1439, 1079), (1319, 809));
    }
}
