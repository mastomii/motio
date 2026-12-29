//! Screenshots: the frame on screen, saved as PNG to Pictures\Motio.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use ffmpeg_next as ff;

/// A copy of a presented frame (NV12, tightly packed).
pub struct Still {
    pub geometry: crate::geometry::Geometry,
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub uv: Vec<u8>,
    pub full_range: bool,
    pub bt709: bool,
}

impl Still {
    pub fn size(&self) -> (u32, u32) {
        crate::render::fit(self.geometry.orient((self.width, self.height)), self.geometry.size())
    }
}

pub fn folder() -> PathBuf {
    let base = std::env::var_os("USERPROFILE").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    base.join("Pictures").join("Motio")
}

fn to_rgb(s: &Still) -> Vec<u8> {
    let (w, h) = s.size();
    let sample = s.geometry.sampler((s.width, s.height), (w, h));
    let (w, h) = (w as usize, h as usize);
    let cw = s.width.div_ceil(2) as usize;
    let (kr, kb) = if s.bt709 { (0.2126f32, 0.0722f32) } else { (0.299, 0.114) };
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_scale) = if s.full_range { (0.0, 1.0 / 255.0, 1.0 / 255.0) } else { (16.0, 1.0 / 219.0, 1.0 / 224.0) };
    let mut out = vec![0u8; w * h * 3];
    for row in 0..h {
        for col in 0..w {
            let (x, y) = sample(col as u32, row as u32);
            let yv = (s.y[y * s.width as usize + x] as f32 - y_off) * y_scale;
            let ci = (y / 2) * cw * 2 + (x / 2) * 2;
            let cb = (s.uv[ci] as f32 - 128.0) * c_scale;
            let cr = (s.uv[ci + 1] as f32 - 128.0) * c_scale;
            let r = yv + 2.0 * (1.0 - kr) * cr;
            let b = yv + 2.0 * (1.0 - kb) * cb;
            let g = (yv - kr * r - kb * b) / kg;
            let o = (row * w + col) * 3;
            out[o] = (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out[o + 1] = (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out[o + 2] = (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    out
}

pub fn save_png(s: &Still, path: &Path) -> Result<()> {
    let (w, h) = s.size();
    let rgb = to_rgb(s);
    let codec = ff::encoder::find(ff::codec::Id::PNG).ok_or_else(|| anyhow!("no PNG encoder"))?;
    let mut enc = ff::codec::context::Context::new_with_codec(codec).encoder().video()?;
    enc.set_width(w);
    enc.set_height(h);
    enc.set_format(ff::format::Pixel::RGB24);
    enc.set_time_base((1, 25));
    let mut enc = enc.open_as(codec)?;
    let mut frame = ff::frame::Video::new(ff::format::Pixel::RGB24, w, h);
    let stride = frame.stride(0);
    let row = w as usize * 3;
    let data = frame.data_mut(0);
    for y in 0..h as usize {
        data[y * stride..y * stride + row].copy_from_slice(&rgb[y * row..(y + 1) * row]);
    }
    frame.set_pts(Some(0));
    enc.send_frame(&frame)?;
    enc.send_eof()?;
    let mut pkt = ff::Packet::empty();
    enc.receive_packet(&mut pkt)?;
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(path, pkt.data().ok_or_else(|| anyhow!("empty PNG"))?)?;
    Ok(())
}
