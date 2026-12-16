//! Frame interpolation with RIFE (a neural network), run through ONNX Runtime
//! on DirectML.
//!
//! At 4K the network is far too slow to make whole pictures 60 times a second,
//! so it only works out the *motion*: it sees the two source pictures at up to
//! [`NET_W`] px wide and returns, for the moment asked for, where every pixel
//! of the in-between comes from in each of them plus how to mix the two. The
//! renderer then builds the in-between at full size from the full-size source
//! pictures ([`Warp`]), so it is as sharp as they are.
//!
//! The stage sits behind the output graph and works on its NV12 pictures:
//! every source picture goes in, and frames at the target rate come out —
//! source pictures where one is due (or across a cut), [`Warp`]s in between.
//!
//! Needs `onnxruntime.dll`, `DirectML.dll` and the model next to the
//! executable (`vendor/rife`); without them, or on any error, the caller falls
//! back to the optical-flow interpolator.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{anyhow, Context as _, Result};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;

use super::guard::Cuts;
use super::VideoFrame;

/// The widest picture the network is given.
///
/// Measured on an RTX 3090 (DirectML, fixed input size; 16-bit floats are no
/// faster): 960 px wide takes 10 ms a run, 832 px 8 ms, 704 px 6 ms, 1920 px
/// over 30 ms. Sixty in-betweens a second leave 16 ms each, and the GPU also
/// scales and presents the video: at 960 px the player showed 25 frames a
/// second and dropped the rest, at 832 px all 60 with a sixth of the time to
/// spare. A slower GPU steps down by itself ([`BUSY`]).
const NET_W: usize = 832;
/// Share of real time the stage may use before it takes a smaller network.
const BUSY: f64 = 0.80;
/// The narrowest network worth running.
const MIN_W: usize = 320;
/// The network wants sizes that are multiples of this.
const PAD: usize = 64;
const MODEL: &str = "rife_v4.26_flow.onnx";
/// Width of the luma thumbnails cuts are found on (the guard's own size).
const THUMB_W: usize = 384;
/// An output this close to a source picture (as a share of the interval) is
/// that picture.
const ALIGNED: f64 = 0.02;
/// Threads for the per-pixel work around the network.
const THREADS: usize = 4;

/// How to build an in-between from the picture it travels with (`a`, the
/// frame's own planes) and the next one.
pub struct Warp {
    pub b_y: Arc<Vec<u8>>,
    pub b_uv: Arc<Vec<u8>>,
    /// Where between the two it lies, 0..1.
    pub phase: f32,
    /// Size of `flow` and `mask`.
    pub w: u32,
    pub h: u32,
    /// Per pixel, as 16-bit floats: the offset (in picture widths and heights)
    /// from this place to where it comes from in `a` (x, y) and in `b` (x, y).
    pub flow: Vec<u16>,
    /// Per pixel: the share of `a` in the mix, 0..255.
    pub mask: Vec<u8>,
}

fn dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_default()
}

/// ONNX Runtime, loaded once for the process.
fn environment() -> Result<&'static Environment> {
    static ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let dll = dir().join("onnxruntime.dll");
        if !dll.exists() {
            return Err(format!("{} not found", dll.display()));
        }
        ort::init_from(&dll).map_err(|e| e.to_string())?.with_name("motio").build().map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| anyhow!("ONNX Runtime unavailable: {e}"))
}

/// The network, set up for one picture size.
struct Net {
    session: Session,
    /// Picture size the network sees, and that size padded.
    w: usize,
    h: usize,
    wp: usize,
    hp: usize,
    input: Vec<f32>,
}

impl Net {
    fn new(w: usize, h: usize) -> Result<Self> {
        let (wp, hp) = (w.div_ceil(PAD) * PAD, h.div_ceil(PAD) * PAD);
        let model = dir().join(MODEL);
        let e = |e: ort::Error| anyhow!("{e}");
        // DirectML wants the sizes known up front (3× faster here), no memory
        // pattern and one run at a time.
        let session = Session::builder(environment()?)
            .map_err(e)?
            .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
            .map_err(|e| anyhow!("{e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("{e}"))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("{e}"))?
            .with_dimension_override("batch", 1)
            .map_err(|e| anyhow!("{e}"))?
            .with_dimension_override("two", 2)
            .map_err(|e| anyhow!("{e}"))?
            .with_dimension_override("height", hp as i64)
            .map_err(|e| anyhow!("{e}"))?
            .with_dimension_override("width", wp as i64)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&model)
            .map_err(e)
            .with_context(|| format!("loading {}", model.display()))?;
        Ok(Self { session, w, h, wp, hp, input: vec![0.0; 7 * wp * hp] })
    }

    /// Sets the two pictures the next runs are about.
    fn load(&mut self, a: &[f32], b: &[f32]) {
        let n = self.wp * self.hp;
        self.input[..3 * n].copy_from_slice(a);
        self.input[3 * n..6 * n].copy_from_slice(b);
    }

    /// The motion for the moment `t` (0..1) between the loaded pictures, and
    /// the milliseconds the network itself took.
    fn run(&mut self, t: f32) -> Result<(Vec<u16>, Vec<u8>, f64)> {
        let n = self.wp * self.hp;
        self.input[6 * n..].fill(t);
        let t0 = Instant::now();
        let (w, h, wp, hp) = (self.w, self.h, self.wp, self.hp);
        let input = TensorRef::from_array_view(([1usize, 7, hp, wp], &self.input[..])).map_err(|e| anyhow!("{e}"))?;
        let out = self.session.run(ort::inputs!["input" => input]).map_err(|e| anyhow!("{e}"))?;
        let net_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (_, grid) = out["grid"].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        let (_, mask) = out["mask"].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        if grid.len() != 4 * n || mask.len() != n {
            return Err(anyhow!("unexpected network output: {} and {} values for {wp}x{hp}", grid.len(), mask.len()));
        }
        // The grid holds, per picture and pixel, the place to sample as
        // −1..1 across the *padded* picture, pixel centres at the ends. Turn it
        // into an offset in shares of the real picture, which holds at any size.
        let (sx, sy) = ((wp - 1) as f32 / 2.0, (hp - 1) as f32 / 2.0);
        let (iw, ih) = (1.0 / w as f32, 1.0 / h as f32);
        let mut flow = vec![0u16; 4 * w * h];
        let mut share = vec![0u8; w * h];
        let rows = h.div_ceil(THREADS);
        std::thread::scope(|s| {
            for (k, (fl, sh)) in flow.chunks_mut(rows * 4 * w).zip(share.chunks_mut(rows * w)).enumerate() {
                s.spawn(move || {
                    for (j, (fl, sh)) in fl.chunks_mut(4 * w).zip(sh.chunks_mut(w)).enumerate() {
                        let y = k * rows + j;
                        let v = (y as f32 + 0.5) * ih;
                        let (g0, g1) = (&grid[2 * (y * wp)..][..2 * w], &grid[2 * (n + y * wp)..][..2 * w]);
                        let m = &mask[y * wp..][..w];
                        for x in 0..w {
                            let u = (x as f32 + 0.5) * iw;
                            let o = &mut fl[4 * x..][..4];
                            o[0] = f16(((g0[2 * x] + 1.0) * sx + 0.5) * iw - u);
                            o[1] = f16(((g0[2 * x + 1] + 1.0) * sy + 0.5) * ih - v);
                            o[2] = f16(((g1[2 * x] + 1.0) * sx + 0.5) * iw - u);
                            o[3] = f16(((g1[2 * x + 1] + 1.0) * sy + 0.5) * ih - v);
                            sh[x] = (m[x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        }
                    }
                });
            }
        });
        Ok((flow, share, net_ms))
    }
}

/// `x` as a 16-bit float (round to nearest; tiny values become zero, huge ones
/// the largest finite value).
fn f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        return sign; // under 2⁻¹⁴ of the picture: a quarter pixel at 4K
    }
    if e >= 31 {
        return sign | 0x7bff;
    }
    // a carry out of the mantissa rightly bumps the exponent
    let v = ((e as u32) << 10) + (((b & 0x7f_ffff) + 0x1000) >> 13);
    sign | v.min(0x7bff) as u16
}

/// A source picture and what was made of it.
struct Src {
    frame: VideoFrame,
    /// Planar RGB 0..1 at the network's padded size.
    rgb: Vec<f32>,
    /// Luma thumbnail for the cut detector.
    thumb: Vec<u8>,
}

#[derive(Default)]
struct Stats {
    made: u32,
    real: u32,
    held: u32,
    net_ms: f64,
    all_ms: f64,
    pictures: u32,
    prep_ms: f64,
    since: Option<Instant>,
}

pub(super) struct Rife {
    net: Net,
    /// Size of the pictures coming in.
    size: (usize, usize),
    /// Output rate, frames per second of media time.
    fps: f64,
    prev: Option<Src>,
    /// Time of the next frame to put out.
    next: f64,
    cuts: Cuts,
    thumb_h: usize,
    failed: bool,
    stats: Stats,
}

impl Rife {
    /// For pictures of `width`×`height`, to be shown at `fps`.
    pub(super) fn new(width: u32, height: u32, fps: f64) -> Result<Self> {
        let (width, height) = (width as usize, height as usize);
        // MOTIO_RIFE_W: try another network width (a tuning aid)
        let net_w = std::env::var("MOTIO_RIFE_W").ok().and_then(|v| v.parse().ok()).unwrap_or(NET_W);
        let net = Self::net(width, height, net_w, fps)?;
        let thumb_h = (height * THUMB_W / width.max(1)).max(8) / 8 * 8;
        Ok(Self { net, size: (width, height), fps, prev: None, next: 0.0, cuts: Cuts::default(), thumb_h, failed: false, stats: Stats::default() })
    }

    /// A network at most `net_w` wide for pictures of `width`×`height`.
    fn net(width: usize, height: usize, net_w: usize, fps: f64) -> Result<Net> {
        let w = width.min(net_w).max(PAD);
        let h = ((height * w + width / 2) / width).max(PAD);
        let t0 = Instant::now();
        let net = Net::new(w, h)?;
        log::info!(
            "RIFE: {MODEL} at {w}x{h} (padded {}x{}) for {width}x{height}, {fps:.3} fps; ready in {:.0} ms",
            net.wp,
            net.hp,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(net)
    }

    /// Takes the next source picture; returns the frames now due, in order.
    pub(super) fn push(&mut self, frame: VideoFrame) -> Vec<VideoFrame> {
        let t0 = Instant::now();
        let rgb = prepare(&frame, &self.net);
        let thumb = thumbnail(&frame, THUMB_W, self.thumb_h);
        self.stats.prep_ms += t0.elapsed().as_secs_f64() * 1e3;
        self.stats.pictures += 1;
        let cur = Src { frame, rgb, thumb };
        let mut out = Vec::new();
        let Some(prev) = self.prev.take() else {
            self.next = cur.frame.pts;
            self.prev = Some(cur);
            return out;
        };
        let (ta, tb) = (prev.frame.pts, cur.frame.pts);
        let span = tb - ta;
        // a jump in time (or pictures of another size after a rebuild): start over
        let broken = !(span > 1e-4 && span < 0.5) || prev.frame.width != cur.frame.width || prev.frame.height != cur.frame.height;
        let cut = broken || self.cuts.is_cut(&cur.thumb, &prev.thumb, THUMB_W, self.thumb_h);
        if broken {
            out.push(real(&prev.frame, self.next.min(ta).max(ta - 1.0)));
            self.next = tb;
            self.prev = Some(cur);
            return out;
        }
        if self.next < ta - 1e-4 {
            self.next = ta;
        }
        if !cut && !self.failed {
            self.net.load(&prev.rgb, &cur.rgb);
        }
        while self.next < tb - 1e-4 {
            let phase = ((self.next - ta) / span).clamp(0.0, 1.0);
            let nearest = if phase < 0.5 { &prev.frame } else { &cur.frame };
            let f = if phase < ALIGNED || phase > 1.0 - ALIGNED {
                self.stats.real += 1;
                real(nearest, self.next)
            } else if cut || self.failed {
                self.stats.held += 1;
                real(nearest, self.next)
            } else {
                let t0 = Instant::now();
                match self.net.run(phase as f32) {
                    Ok((flow, mask, net_ms)) => {
                        self.stats.all_ms += t0.elapsed().as_secs_f64() * 1e3;
                        self.stats.net_ms += net_ms;
                        self.stats.made += 1;
                        let mut f = real(&prev.frame, self.next);
                        f.synthetic = true;
                        f.warp = Some(Arc::new(Warp {
                            b_y: cur.frame.y.clone(),
                            b_uv: cur.frame.uv.clone(),
                            phase: phase as f32,
                            w: self.net.w as u32,
                            h: self.net.h as u32,
                            flow,
                            mask,
                        }));
                        f
                    }
                    Err(e) => {
                        log::warn!("RIFE failed ({e:#}); showing source pictures only");
                        self.failed = true;
                        real(nearest, self.next)
                    }
                }
            };
            out.push(f);
            self.next += 1.0 / self.fps;
        }
        if self.report() && self.net.w > MIN_W {
            // too slow for this GPU: a smaller network, starting with the next picture
            let w = (self.net.w * 4 / 5).max(MIN_W);
            log::warn!("RIFE can't keep up at {} px; trying {w} px", self.net.w);
            match Self::net(self.size.0, self.size.1, w, self.fps) {
                Ok(net) => self.net = net,
                Err(e) => {
                    log::warn!("RIFE failed ({e:#}); showing source pictures only");
                    self.failed = true;
                }
            }
            return out; // `cur` was prepared for the old network
        }
        self.prev = Some(cur);
        out
    }

    /// The frames still owed at the end of the stream.
    pub(super) fn flush(&mut self) -> Vec<VideoFrame> {
        let mut out = Vec::new();
        if let Some(prev) = self.prev.take() {
            if self.next <= prev.frame.pts + 1e-4 {
                out.push(real(&prev.frame, prev.frame.pts.max(self.next)));
            }
        }
        out
    }

    /// Logs the stage's work every couple of seconds; true = it took more
    /// than [`BUSY`] of the time its frames are shown for.
    fn report(&mut self) -> bool {
        let since = *self.stats.since.get_or_insert_with(Instant::now);
        let elapsed = since.elapsed().as_secs_f64();
        if elapsed < 2.0 {
            return false;
        }
        let s = std::mem::take(&mut self.stats);
        // against the time the frames put out stand for, not the clock: while
        // the queue fills after a seek the stage runs flat out, and should
        let frames = f64::from(s.made + s.real + s.held);
        let load = (s.all_ms + s.prep_ms) * self.fps / (frames.max(1.0) * 1e3);
        log::debug!(
            target: "motio::rife",
            "{} in-betweens ({:.1} ms each, {:.1} ms in the network), {} source pictures, {} held at cuts; preparing {:.1} ms per picture; busy {:.0}%",
            s.made,
            s.all_ms / f64::from(s.made.max(1)),
            s.net_ms / f64::from(s.made.max(1)),
            s.real,
            s.held,
            s.prep_ms / f64::from(s.pictures.max(1)),
            load * 100.0,
        );
        // only a stretch that was mostly in-betweens says anything
        load > BUSY && f64::from(s.made) > frames * 0.5
    }
}

/// `src`'s picture as a frame for the time `pts`.
fn real(src: &VideoFrame, pts: f64) -> VideoFrame {
    VideoFrame {
        epoch: src.epoch,
        pts,
        width: src.width,
        height: src.height,
        y: src.y.clone(),
        uv: src.uv.clone(),
        full_range: src.full_range,
        bt709: src.bt709,
        synthetic: false,
        warp: None,
    }
}

/// Column or row spans that shrink `from` samples to `to` by averaging.
fn spans(from: usize, to: usize) -> Vec<(usize, usize)> {
    (0..to).map(|i| (i * from / to, ((i + 1) * from / to).max(i * from / to + 1).min(from))).collect()
}

/// Shrinks one plane (`step` bytes per sample, taking byte `at`) to `w`×`h` by
/// averaging.
fn shrink(data: &[u8], sw: usize, sh: usize, step: usize, at: usize, w: usize, h: usize) -> Vec<u8> {
    let (cols, rows) = (spans(sw, w), spans(sh, h));
    let mut out = vec![0u8; w * h];
    let threads = THREADS.min(h.max(1));
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(h.div_ceil(threads) * w).enumerate() {
            let (cols, rows) = (&cols, &rows);
            s.spawn(move || {
                let y0 = k * h.div_ceil(threads);
                let mut acc = vec![0u32; w];
                for (j, line) in part.chunks_mut(w).enumerate() {
                    let (r0, r1) = rows[y0 + j];
                    acc.fill(0);
                    for r in r0..r1 {
                        let row = &data[r * sw * step..][..sw * step];
                        for (a, &(c0, c1)) in acc.iter_mut().zip(cols) {
                            *a += row[c0 * step + at..c1 * step].iter().step_by(step).map(|&v| u32::from(v)).sum::<u32>();
                        }
                    }
                    for ((o, a), &(c0, c1)) in line.iter_mut().zip(&acc).zip(cols) {
                        let n = ((c1 - c0) * (r1 - r0)) as u32;
                        *o = ((a + n / 2) / n) as u8;
                    }
                }
            });
        }
    });
    out
}

fn thumbnail(f: &VideoFrame, w: usize, h: usize) -> Vec<u8> {
    shrink(&f.y, f.width as usize, f.height as usize, 1, 0, w, h)
}

/// The picture as the network wants it: planar RGB 0..1 at the network's
/// size, the padding filled with the edge.
fn prepare(f: &VideoFrame, net: &Net) -> Vec<f32> {
    let (w, h, wp, hp) = (net.w, net.h, net.wp, net.hp);
    let (fw, fh) = (f.width as usize, f.height as usize);
    let (cw, ch) = (fw.div_ceil(2), fh.div_ceil(2));
    let y = shrink(&f.y, fw, fh, 1, 0, w, h);
    let cb = shrink(&f.uv, cw, ch, 2, 0, w, h);
    let cr = shrink(&f.uv, cw, ch, 2, 1, w, h);
    let (kr, kb) = if f.bt709 { (0.2126f32, 0.0722f32) } else { (0.299, 0.114) };
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_scale) = if f.full_range { (0.0, 1.0 / 255.0, 1.0 / 255.0) } else { (16.0, 1.0 / 219.0, 1.0 / 224.0) };
    let n = wp * hp;
    let mut out = vec![0f32; 3 * n];
    let (r, rest) = out.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    for j in 0..hp {
        let sj = j.min(h - 1);
        for i in 0..wp {
            let s = sj * w + i.min(w - 1);
            let yy = (f32::from(y[s]) - y_off) * y_scale;
            let pb = (f32::from(cb[s]) - 128.0) * c_scale;
            let pr = (f32::from(cr[s]) - 128.0) * c_scale;
            let rr = yy + 2.0 * (1.0 - kr) * pr;
            let bb = yy + 2.0 * (1.0 - kb) * pb;
            let gg = (yy - kr * rr - kb * bb) / kg;
            let o = j * wp + i;
            r[o] = rr.clamp(0.0, 1.0);
            g[o] = gg.clamp(0.0, 1.0);
            b[o] = bb.clamp(0.0, 1.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_round_trip() {
        let back = |h: u16| {
            let (s, e, m) = (h >> 15, i32::from((h >> 10) & 31), f32::from(h & 1023));
            let v = if e == 0 { 0.0 } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
            if s == 1 { -v } else { v }
        };
        for x in [0.0f32, 0.25, -0.25, 0.001, -0.0371, 0.9999, 1.0, 0.000_123] {
            let y = back(f16(x));
            assert!((x - y).abs() <= x.abs() / 1024.0 + 1e-7, "{x} came back as {y}");
        }
        assert_eq!(f16(1e-6), 0);
        assert_eq!(f16(1e9), 0x7bff);
    }

    #[test]
    fn shrinking_averages_whole_spans() {
        // 4×2 → 2×1: each output is the mean of a 2×2 block
        assert_eq!(shrink(&[10, 20, 100, 104, 30, 40, 96, 100], 4, 2, 1, 0, 2, 1), vec![25, 100]);
        // interleaved samples: take the second of each pair
        assert_eq!(shrink(&[0, 8, 0, 16, 0, 24, 0, 32], 4, 1, 2, 1, 2, 1), vec![12, 28]);
        // nothing to shrink
        assert_eq!(shrink(&[1, 2, 3, 4], 2, 2, 1, 0, 2, 2), vec![1, 2, 3, 4]);
    }

    #[test]
    fn spans_cover_everything_once() {
        for (from, to) in [(3840, 960), (3264, 960), (1366, 402), (7, 7), (1608, 160)] {
            let s = spans(from, to);
            assert_eq!(s[0].0, 0);
            assert_eq!(s[to - 1].1, from);
            assert!(s.windows(2).all(|p| p[0].1 == p[1].0 && p[0].0 < p[0].1));
        }
    }
}
