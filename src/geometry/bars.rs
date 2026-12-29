//! Sample the displayed NV12 luma plane without copying or reading back from the GPU.
use super::Geometry;
use crate::media::VideoFrame;

#[derive(Default)]
pub struct Bars {
    last: Option<(u64, f64)>,
    candidate: (u32, u32),
    votes: u8,
}

impl Bars {
    pub fn update(&mut self, frame: &VideoFrame, mut g: Geometry) -> Option<Geometry> {
        let current = g.auto_trim?;
        if let Some((epoch, pts)) = self.last {
            if epoch != frame.epoch || frame.pts < pts || frame.pts - pts > 1.0 {
                self.votes = 0;
            } else if frame.pts - pts < 0.25 {
                return None;
            }
        }
        self.last = Some((frame.epoch, frame.pts));
        let Some((x, y)) = detect(frame) else {
            self.votes = 0;
            return None;
        };
        // Plane dimensions may change after resizing. Keep votes and the final
        // transform in display pixels, before applying the user's rotation.
        let scale = |n: usize, src: u32, plane: u32| ((n as f64 * src as f64 / plane as f64).round() as u32).min((src - 1) / 2);
        let trim = (scale(x, g.source.0, frame.width), scale(y, g.source.1, frame.height));
        let close = |(a, b): (u32, u32)| {
            trim.0.abs_diff(a) <= (g.source.0 / 300).max(1) && trim.1.abs_diff(b) <= (g.source.1 / 300).max(1)
        };
        if close(current) {
            self.votes = 0;
            return None;
        }
        if self.votes == 0 || !close(self.candidate) {
            self.candidate = trim;
            self.votes = 0;
        }
        self.votes += 1;
        // Restore visible content sooner than we cut it away.
        let required = if trim == (0, 0) { 2 } else { 4 };
        if self.votes < required {
            return None;
        }
        self.votes = 0;
        g.auto_trim = Some(self.candidate);
        Some(g)
    }
}

/// None means insufficient evidence, including fades, credits on black and
/// asymmetrical edges. Only a positively identified full picture undoes a crop.
fn detect(frame: &VideoFrame) -> Option<(usize, usize)> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w < 64 || h < 64 {
        return None;
    }
    let black = if frame.full_range { 8 } else { 24 };
    let y = &frame.y;
    let mut lit = 0;
    for row in 4..12 {
        for col in 4..12 {
            lit += usize::from(y[(row * h / 16) * w + col * w / 16] > black + 16);
        }
    }
    if lit < 8 {
        return None;
    }

    let margins = |depth: usize, span: usize, step: usize, across: usize| {
        let edge = |reverse: bool| {
            let line = |i: usize| {
                let base = (if reverse { depth - i - 1 } else { i }) * step;
                (0..32).map(move |j| y[base + ((j + 4) * span / 40) * across])
            };
            let first = (0..depth * 2 / 5).find(|&i| line(i).filter(|&v| v > black).nth(2).is_some())?;
            // The line just inside the border should be clearly picture, not
            // compression noise or a dim gradient.
            let inside = first + (depth / 100).max(1);
            (line(inside).filter(|&v| v > black + 8).count() >= 6).then_some(first)
        };
        let (a, b) = (edge(false)?, edge(true)?);
        let tolerance = (depth / 100).max(2);
        if a.abs_diff(b) > tolerance {
            return None;
        }
        Some(if a.min(b) <= tolerance { 0 } else { a.min(b) })
    };
    Some((margins(w, h, 1, w)?, margins(h, w, w, 1)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(x: usize, y: usize, value: u8) -> VideoFrame {
        let mut plane = vec![16; 180 * 144];
        for row in plane.chunks_exact_mut(180).skip(y).take(144 - 2 * y) {
            row[x..180 - x].fill(value);
        }
        VideoFrame {
            width: 180, height: 144, y: plane.into(), uv: Vec::new().into(),
            full_range: false, bt709: false, synthetic: false, warp: None, epoch: 0, pts: 0.0,
        }
    }

    #[test]
    fn ignores_dark_and_unbalanced_frames() {
        assert_eq!(detect(&picture(0, 0, 20)), None);
        assert_eq!(detect(&picture(24, 0, 120)), Some((24, 0)));
        let mut frame = picture(0, 12, 120);
        std::sync::Arc::make_mut(&mut frame.y)[..180 * 12].fill(120);
        std::sync::Arc::make_mut(&mut frame.y)[180 * 132..].fill(18);
        assert_eq!(detect(&frame), None);
        frame.full_range = true;
        assert_eq!(detect(&frame), Some((0, 0)));
    }

    #[test]
    fn stable_crop_preserves_rotation_and_sample_aspect() {
        let mut g = Geometry::new(720, 576, 16, 15, 90.0);
        let mut bars = Bars::default();
        let mut frame = picture(15, 12, 100);
        assert!(bars.update(&frame, g).is_none());
        g.auto_trim = Some((0, 0));
        for i in 0..3 {
            frame.pts = i as f64 * 0.25;
            assert!(bars.update(&frame, g).is_none());
            assert!(bars.update(&frame, g).is_none());
        }
        frame.pts = 0.75;
        g = bars.update(&frame, g).unwrap();
        assert_eq!(g.size(), (480, 640));
        assert_eq!(g.sampler((720, 576), (480, 640))(0, 0), (60, 527));
        let mut black = picture(0, 0, 16);
        black.pts = 1.0;
        assert!(bars.update(&black, g).is_none());
        let mut full = picture(0, 0, 100);
        full.pts = 1.25;
        assert!(bars.update(&full, g).is_none());
        full.pts = 1.5;
        assert_eq!(bars.update(&full, g).unwrap().size(), (576, 768));
    }
}
