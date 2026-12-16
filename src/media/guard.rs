//! Frame interpolation with a safety net.
//!
//! `fruc_vulkan` (NVIDIA Optical Flow) cannot tell when its flow is wrong: across
//! a scene cut, or where things move too fast, blur or deform (a fight, hands
//! grabbing, flares), the in-between frames it synthesises melt — smeared,
//! doubled or torn objects. The filter exposes no confidence, so Motio judges
//! every interval between two source pictures itself and, where the interval
//! cannot be interpolated, shows the nearest source picture instead.
//!
//! How an interval is judged ([`analyse`], [`Policy`]):
//!
//! * each source picture is shrunk on the GPU to a 384-pixel-wide luma
//!   thumbnail (libplacebo, tone-mapped like the picture on screen);
//! * every 8×8 block of the newer thumbnail is searched in the older one
//!   (±18 px ≈ ±5 % of the picture width per source frame). A block that
//!   matches nowhere is *unexplained*: something appeared, vanished, blurred
//!   or deformed there, and no interpolator can know what belongs in between;
//! * what counts is unexplained *area*: blocks whose neighbourhood is
//!   unexplained too. Thin unexplained seams follow every moving edge and
//!   interpolate fine; a solid patch is where the melting is;
//! * one exception: when a large part of the picture is unexplained, steadily
//!   so, and nothing moves coherently, the picture is a dynamic texture
//!   (glittering water, rain). Its in-betweens are as valid as the pictures
//!   themselves and it stays interpolated;
//! * an interval with enough unexplained area is *hot*. Hot intervals come in
//!   bursts with borderline ones in between, so the two intervals before and
//!   the three after a hot one are held as well (this is why pictures are
//!   passed on two pictures late). A cut is held on its own.
//!
//! Measured and rejected: judging the in-between itself. A melted in-between
//! is still made of displaced pieces of its two sources (that is how it is
//! built), so searching its blocks in the sources finds them — at 384 px and
//! at 960 px alike — while glittering water, which is fine, matches nowhere.
//!
//! A held picture judders for one source interval; a warped one is far more
//! visible. Timestamps stay on the target-rate grid, and substitutes are
//! references to pictures already on the GPU, so the fallback costs no GPU work.
//! An output that falls on a source picture's own time is that picture.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::Result;
use ffmpeg_next as ff;
use ff::ffi;

use super::{build_fruc, finish_graph, new_graph, HwDevice, InParams, VideoSettings, PL_OUT};

/// Thumbnail width (the height follows the aspect ratio).
const THUMB_W: usize = 384;
/// Block size and search radius of the motion search, in thumbnail pixels.
const BLOCK: usize = 8;
const SEARCH: usize = 18;
const BLOCK_PX: u32 = (BLOCK * BLOCK) as u32;
/// Sum of absolute differences above which a block is unexplained (6 levels
/// per pixel), and at or below which it has plainly not moved (no search).
const UNEXPLAINED: u32 = 6 * BLOCK_PX;
const SETTLED: u32 = 2 * BLOCK_PX;
/// A block is unexplained *area* if at least this many of the 3×3 blocks
/// around it (itself included) are unexplained.
const SOLID: u32 = 6;
/// Share of the picture that must be unexplained area for a hot interval.
///
/// Labelled by eye on RTX 3090 output (LotR: RotK 4K HDR): melted in-betweens
/// from 1.1 % (hands grabbing the Ring) and at 2.3–3.9 % and up (the fight, the
/// palantír, the boat); clean ones up to 1.0 % (palantír held still) and one
/// soft but acceptable face at 2.4 %. Calm dialogue and pans stay under 1 %.
/// At 1.5 % the dark scenes (the palantír at night, the cave) still showed
/// melted in-betweens on screen, so the line sits right above the clean ones.
const HOT: f32 = 0.010;
/// A cut: mean residual (levels per pixel) or unexplained share of the picture.
const CUT_RESID: f32 = 9.0;
const CUT_AREA: f32 = 0.45;
/// Dynamic texture: this share unexplained, within [`STEADY`] of the interval
/// before, with less than [`MOVING`] of the picture in coherent motion.
/// (Glittering water: 0.47–0.55 unexplained, under 0.01 moving.)
const TEXTURE: f32 = 0.35;
const STEADY: f32 = 0.12;
const MOVING: f32 = 0.02;
/// Intervals held before and after a hot one. The tail is a second of film:
/// trouble comes in bursts, and flipping between held and interpolated motion
/// several times a second reads as a glitch of its own. It ends at a cut.
const LEAD: usize = 2;
const TAIL: u32 = 24;
/// An output this close to a source picture (as a share of the interval) is
/// that picture.
const ALIGNED: f64 = 0.02;
/// Threads sharing the motion search of one picture.
const THREADS: usize = 4;
/// Source pictures kept for substitution (FRUC only ever needs the last pair).
const KEEP: usize = 4;
/// Source pictures kept for [`Fruc::source_near`]: enough to reach back from
/// the newest decoded picture to the one on screen (the frame queues hold
/// about a quarter second).
const RECENT: usize = 16;

/// One frame out of the interpolation stage.
pub(super) struct Out {
    pub frame: ff::frame::Video,
    /// Made up by the interpolator, as opposed to a decoded picture.
    pub synthetic: bool,
}

/// The interpolation stage: source pictures in, target-rate Vulkan frames out.
pub(super) struct Fruc {
    graph: ff::filter::Graph,
    tb: ff::Rational,
    src_tb: ff::Rational,
    guard: Option<Guard>,
    /// The latest source pictures with their times, oldest first.
    recent: VecDeque<(f64, ff::frame::Video)>,
}

impl Fruc {
    pub(super) fn new(
        first: &ff::frame::Video,
        tb: ff::Rational,
        hw: Option<&HwDevice>,
        settings: &VideoSettings,
        speed: f64,
    ) -> Result<Self> {
        let (graph, out_tb) = build_fruc(first, tb, hw, settings, speed)?;
        let guard = Guard::new(first, tb, hw);
        Ok(Self { graph, tb: out_tb, src_tb: tb, guard, recent: VecDeque::new() })
    }

    /// What the interpolator emits, to set up the graph behind it.
    pub(super) fn output(&mut self) -> InParams {
        InParams::of_sink(&mut self.graph)
    }

    /// Time base of the frames from [`Fruc::next`].
    pub(super) fn time_base(&self) -> ff::Rational {
        self.tb
    }

    pub(super) fn push(&mut self, frame: &ff::frame::Video) -> Result<()> {
        if let Some(pts) = frame.pts() {
            self.recent.push_back((pts as f64 * f64::from(self.src_tb), clone_ref(frame)));
            while self.recent.len() > RECENT {
                self.recent.pop_front();
            }
        }
        let Some(g) = self.guard.as_mut() else {
            self.graph.get("in").unwrap().source().add(frame)?;
            return Ok(());
        };
        // Pictures reach the interpolator only once their interval is judged.
        if let Err(e) = g.push(frame) {
            log::warn!("interpolation guard off: {e:#}");
            let held_back = g.take_all();
            self.guard = None;
            for f in held_back.iter().chain([frame]) {
                self.graph.get("in").unwrap().source().add(f)?;
            }
            return Ok(());
        }
        for f in g.ready.drain(..) {
            self.graph.get("in").unwrap().source().add(&f)?;
        }
        Ok(())
    }

    /// End of stream: let everything out.
    pub(super) fn flush(&mut self) -> Result<()> {
        if let Some(g) = self.guard.as_mut() {
            g.flush();
            for f in g.ready.drain(..) {
                self.graph.get("in").unwrap().source().add(&f)?;
            }
        }
        let _ = self.graph.get("in").unwrap().source().flush();
        Ok(())
    }

    /// The next output frame: the interpolated one, or a source picture if
    /// the frame falls on one or its interval is held.
    pub(super) fn next(&mut self) -> Option<Out> {
        let mut out = ff::frame::Video::empty();
        self.graph.get("out").unwrap().sink().frame(&mut out).ok()?;
        if let Some(real) = self.guard.as_mut().and_then(|g| g.check(&out, self.tb)) {
            return Some(Out { frame: real, synthetic: false });
        }
        Some(Out { frame: out, synthetic: true })
    }

    /// The source picture nearest to time `t` (seconds), with its own time.
    pub(super) fn source_near(&self, t: f64) -> Option<(f64, ff::frame::Video)> {
        let (st, f) = self.recent.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()))?;
        ((st - t).abs() < 0.1).then(|| (*st, clone_ref(f)))
    }
}

struct Src {
    t: f64,
    frame: ff::frame::Video,
    /// The interval ending at this picture is held.
    hold: bool,
}

/// A judged picture waiting for the verdicts of the pictures after it.
struct Judged {
    frame: ff::frame::Video,
    t: Option<f64>,
    /// The interval ending at this picture.
    kind: Kind,
}

struct Guard {
    /// Source picture → tone-mapped NV12 thumbnail in system memory.
    graph: ff::filter::Graph,
    src_tb: ff::Rational,
    w: usize,
    h: usize,
    /// Pictures waiting for their thumbnail, oldest first.
    pending: VecDeque<ff::frame::Video>,
    /// Judged pictures held back [`LEAD`] pictures, oldest first.
    waiting: VecDeque<Judged>,
    /// Pictures to pass to the interpolator now.
    ready: Vec<ff::frame::Video>,
    /// Thumbnail of the latest judged picture.
    last: Option<Vec<u8>>,
    policy: Policy,
    src: VecDeque<Src>,
    stats: Stats,
}

impl Guard {
    fn new(first: &ff::frame::Video, tb: ff::Rational, hw: Option<&HwDevice>) -> Option<Self> {
        // MOTIO_FRUC_GUARD=0: interpolate everything (for comparisons).
        if std::env::var("MOTIO_FRUC_GUARD").is_ok_and(|v| v.trim() == "0") {
            log::info!("interpolation guard off (MOTIO_FRUC_GUARD)");
            return None;
        }
        let input = InParams::of_frame(first, tb);
        if !input.is_hw() {
            // Substitutes would need an upload of their own; software decode is
            // the rare path, keep it simple.
            return None;
        }
        let w = THUMB_W;
        let h = ((THUMB_W as f64 * input.h as f64 / input.w.max(1) as f64 / 2.0).round() as usize * 2).clamp(2 * BLOCK, 2 * THUMB_W);
        // triangle = linear filter widened to the downscale factor (a proper
        // area average); peak detection off so brightness doesn't pump between
        // the pictures being compared.
        let spec = format!("libplacebo=w={w}:h={h}:downscaler=triangle:peak_detect=0:deband=0:{PL_OUT},hwdownload,format=nv12");
        let graph = new_graph(&input).and_then(|mut g| finish_graph(&mut g, &spec, hw).map(|_| g));
        match graph {
            Ok(graph) => Some(Self {
                graph,
                src_tb: tb,
                w,
                h,
                pending: VecDeque::new(),
                waiting: VecDeque::new(),
                ready: Vec::new(),
                last: None,
                policy: Policy::default(),
                src: VecDeque::new(),
                stats: Stats::default(),
            }),
            Err(e) => {
                log::warn!("interpolation guard unavailable: {e:#}");
                None
            }
        }
    }

    fn push(&mut self, frame: &ff::frame::Video) -> Result<()> {
        self.graph.get("in").unwrap().source().add(frame)?;
        self.pending.push_back(clone_ref(frame));
        self.collect();
        Ok(())
    }

    fn flush(&mut self) {
        let _ = self.graph.get("in").unwrap().source().flush();
        self.collect();
        // Anything without a thumbnail goes through unjudged.
        while let Some(frame) = self.pending.pop_front() {
            self.waiting.push_back(Judged { frame, t: None, kind: Kind::Calm });
        }
        while !self.waiting.is_empty() {
            self.release();
        }
    }

    /// Every picture not yet passed on, oldest first (when the guard gives up).
    fn take_all(&mut self) -> Vec<ff::frame::Video> {
        self.waiting.drain(..).map(|j| j.frame).chain(self.pending.drain(..)).collect()
    }

    /// Judges every picture whose thumbnail is out (1:1, in order).
    fn collect(&mut self) {
        let mut th = ff::frame::Video::empty();
        while self.graph.get("out").unwrap().sink().frame(&mut th).is_ok() {
            let Some(frame) = self.pending.pop_front() else { continue };
            let (w, h) = (self.w, self.h);
            let (data, stride) = (th.data(0), th.stride(0));
            let mut thumb = vec![0u8; w * h];
            for y in 0..h.min(th.height() as usize) {
                thumb[y * w..][..w].copy_from_slice(&data[y * stride..][..w]);
            }
            let t0 = Instant::now();
            let pair = self.last.as_ref().map(|prev| analyse(&thumb, prev, w, h));
            let search = t0.elapsed();
            self.last = Some(thumb);
            let t = frame.pts().map(|pts| pts as f64 * f64::from(self.src_tb));
            let kind = match (pair, t) {
                (Some(p), Some(t)) => {
                    let (kind, texture) = self.policy.classify(p);
                    log::trace!(
                        target: "motio::fruc",
                        "t={t:.3} area {:.1}% unexplained {:.2} moving {:.2} residual {:.1}: {kind:?}{} ({:.2} ms)",
                        p.area * 100.0,
                        p.unexplained,
                        p.moving,
                        p.resid,
                        if texture { " (texture)" } else { "" },
                        search.as_secs_f64() * 1e3
                    );
                    self.stats.intervals += 1;
                    kind
                }
                _ => Kind::Calm,
            };
            self.waiting.push_back(Judged { frame, t, kind });
            while self.waiting.len() > LEAD {
                self.release();
            }
        }
    }

    /// Passes the oldest waiting picture on, with the verdict on its interval.
    fn release(&mut self) {
        let Some(j) = self.waiting.pop_front() else { return };
        let hold = self.policy.hold(j.kind, self.waiting.iter().take(LEAD).map(|w| w.kind));
        if let Some(t) = j.t {
            if hold {
                self.stats.held_intervals += 1;
                log::debug!(target: "motio::fruc", "t={t:.3} held ({:?})", j.kind);
            }
            self.src.push_back(Src { t, frame: clone_ref(&j.frame), hold });
            while self.src.len() > KEEP {
                self.src.pop_front();
            }
        }
        self.ready.push(j.frame);
    }

    /// A source picture to show instead of `out`: when `out` falls on one, or
    /// lies in a held interval.
    fn check(&mut self, out: &ff::frame::Video, tb: ff::Rational) -> Option<ff::frame::Video> {
        let pts = out.pts()?;
        let t = pts as f64 * f64::from(tb);
        self.stats.frames += 1;
        self.stats.report();
        // the interval [a, b) holding t
        let near = match self.src.iter().position(|s| s.t > t + 1e-4) {
            Some(0) => None,
            Some(j) => {
                let (a, b) = (&self.src[j - 1], &self.src[j]);
                let phase = (t - a.t) / (b.t - a.t);
                if phase < ALIGNED {
                    Some(a)
                } else if phase > 1.0 - ALIGNED {
                    Some(b)
                } else if b.hold {
                    self.stats.held_frames += 1;
                    Some(if phase < 0.5 { a } else { b })
                } else {
                    None
                }
            }
            // on (or just past) the newest picture
            None => self.src.back().filter(|s| t - s.t < 1e-3),
        }?;
        let mut f = clone_ref(&near.frame);
        f.set_pts(Some(pts));
        unsafe {
            (*f.as_mut_ptr()).duration = (*out.as_ptr()).duration;
            (*f.as_mut_ptr()).time_base = (*out.as_ptr()).time_base;
        }
        Some(f)
    }
}

/// A new reference to the same picture (no copy; GPU frames stay on the GPU).
pub(super) fn clone_ref(f: &ff::frame::Video) -> ff::frame::Video {
    unsafe { ff::frame::Video::wrap(ffi::av_frame_clone(f.as_ptr())) }
}

/// How well a picture is explained as the one before it moved around.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pair {
    /// Share of the blocks that are unexplained area (see [`SOLID`]).
    area: f32,
    /// Share of the blocks that are unexplained.
    unexplained: f32,
    /// Share of the blocks that moved ≥ 4 px, confidently: matched far better
    /// than without the move, in step with their neighbours.
    moving: f32,
    /// Mean residual after the best match (8-bit luma levels per pixel).
    resid: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Calm,
    /// A steady dynamic texture (water): interpolated even right after trouble.
    Texture,
    /// Too much unexplained area to interpolate.
    Hot,
    Cut,
}

/// Turns [`Pair`]s into verdicts, interval after interval.
struct Policy {
    /// Unexplained share of the interval before.
    prev: f32,
    /// Intervals passed on since the last hot one.
    since_hot: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Self { prev: 0.0, since_hot: u32::MAX }
    }
}

impl Policy {
    /// The kind of the next interval, and whether it is a dynamic texture.
    fn classify(&mut self, p: Pair) -> (Kind, bool) {
        let texture = p.unexplained >= TEXTURE
            && self.prev >= TEXTURE
            && (p.unexplained - self.prev).abs() <= STEADY
            && p.moving < MOVING;
        self.prev = p.unexplained;
        let kind = if p.resid >= CUT_RESID || (!texture && p.unexplained >= CUT_AREA) {
            Kind::Cut
        } else if texture {
            Kind::Texture
        } else if p.area >= HOT {
            Kind::Hot
        } else {
            Kind::Calm
        };
        (kind, texture)
    }

    /// Whether to hold the next interval passed on, given the kinds of the
    /// intervals after it (nearest first).
    fn hold(&mut self, kind: Kind, ahead: impl Iterator<Item = Kind>) -> bool {
        // trouble ahead in this shot
        let coming = ahead.take_while(|&k| k != Kind::Cut).any(|k| k == Kind::Hot);
        let hold = match kind {
            Kind::Hot | Kind::Cut => true,
            Kind::Texture => coming,
            Kind::Calm => coming || self.since_hot < TAIL,
        };
        self.since_hot = match kind {
            Kind::Hot => 0,
            // a new shot, or water: nothing left to wait out
            Kind::Cut | Kind::Texture => u32::MAX,
            Kind::Calm => self.since_hot.saturating_add(1),
        };
        hold
    }
}

/// Finds the cuts in a run of luma thumbnails, with the guard's own measure.
#[derive(Default)]
pub(super) struct Cuts(Policy);

impl Cuts {
    /// Whether `cur` (`w`×`h`, `h` a multiple of 8) starts a new shot after `prev`.
    pub(super) fn is_cut(&mut self, cur: &[u8], prev: &[u8], w: usize, h: usize) -> bool {
        self.0.classify(analyse(cur, prev, w, h)).0 == Kind::Cut
    }
}

/// Block matching of `cur` against `prev` (both `w`×`h` luma): for each 8×8
/// block of `cur`, the shift of up to ±[`SEARCH`] px into `prev` with the
/// smallest sum of absolute differences. A global brightness change (fades)
/// is taken out first.
fn analyse(cur: &[u8], prev: &[u8], w: usize, h: usize) -> Pair {
    let r = SEARCH;
    let pw = w + 2 * r;
    let (bw, bh) = (w / BLOCK, h / BLOCK);
    let n = bw * bh;
    if n == 0 {
        return Pair::default();
    }
    let mean = |p: &[u8]| p.iter().map(|&v| v as i64).sum::<i64>() / p.len().max(1) as i64;
    let lift = mean(&cur[..w * h]) - mean(&prev[..w * h]);
    let lut: Vec<u8> = (0..256i64).map(|v| (v + lift).clamp(0, 255) as u8).collect();
    // prev, brightness-matched, with its edges replicated so every shift stays
    // in bounds
    let mut pad = vec![0u8; pw * (h + 2 * r)];
    for y in 0..h + 2 * r {
        let row = &prev[y.saturating_sub(r).min(h - 1) * w..][..w];
        let dst = &mut pad[y * pw..][..pw];
        dst[..r].fill(lut[row[0] as usize]);
        for (d, &v) in dst[r..r + w].iter_mut().zip(row) {
            *d = lut[v as usize];
        }
        dst[r + w..].fill(lut[row[w - 1] as usize]);
    }
    // SAD of the block at (bx, by) against prev shifted by (dx, dy) − r; gives
    // up once it reaches `limit`.
    let sad = |bx: usize, by: usize, dx: usize, dy: usize, limit: u32| {
        let mut s = 0u32;
        for y in 0..BLOCK {
            let a: &[u8; BLOCK] = cur[(by + y) * w + bx..][..BLOCK].try_into().unwrap();
            let b: &[u8; BLOCK] = pad[(by + y + dy) * pw + bx + dx..][..BLOCK].try_into().unwrap();
            s += a.iter().zip(b).map(|(&a, &b)| a.abs_diff(b) as u32).sum::<u32>();
            if s >= limit {
                break;
            }
        }
        s
    };
    // per block: residual without a move, best residual, and its vector
    let mut zero = vec![0u32; n];
    let mut best = vec![0u32; n];
    let mut vec_ = vec![(0i8, 0i8); n];
    // The search is the expensive part (up to 5 ms when most of the picture
    // has to be searched), so the block rows are shared out over a few threads.
    let rows = bh.div_ceil(THREADS).max(1) * bw;
    std::thread::scope(|scope| {
        let sad = &sad;
        for (c, ((zero, best), vec_)) in zero.chunks_mut(rows).zip(best.chunks_mut(rows)).zip(vec_.chunks_mut(rows)).enumerate() {
            scope.spawn(move || {
                for k in 0..zero.len() {
                    let (i, j) = (k % bw, c * (rows / bw) + k / bw);
                    let (bx, by) = (i * BLOCK, j * BLOCK);
                    let z = sad(bx, by, r, r, u32::MAX);
                    // no motion first: ties (flat areas) keep the zero vector
                    let mut b = (z, r, r);
                    if z > SETTLED {
                        // the neighbours' vectors first: a good match early lets the
                        // full search give up on most candidates after a row or two
                        let left = (i > 0).then(|| vec_[k - 1]);
                        let up = (k >= bw).then(|| vec_[k - bw]);
                        for (vx, vy) in left.into_iter().chain(up) {
                            let (dx, dy) = ((vx as isize + r as isize) as usize, (vy as isize + r as isize) as usize);
                            let s = sad(bx, by, dx, dy, b.0);
                            if s < b.0 {
                                b = (s, dx, dy);
                            }
                        }
                        for dy in 0..=2 * r {
                            for dx in 0..=2 * r {
                                let s = sad(bx, by, dx, dy, b.0);
                                if s < b.0 {
                                    b = (s, dx, dy);
                                }
                            }
                        }
                    }
                    zero[k] = z;
                    best[k] = b.0;
                    vec_[k] = ((b.1 as isize - r as isize) as i8, (b.2 as isize - r as isize) as i8);
                }
            });
        }
    });
    let unexplained = |i: isize, j: isize| {
        i >= 0 && j >= 0 && (i as usize) < bw && (j as usize) < bh && best[j as usize * bw + i as usize] > UNEXPLAINED
    };
    let around = |i: usize, j: usize| (-1..=1isize).flat_map(move |dj| (-1..=1isize).map(move |di| (i as isize + di, j as isize + dj)));
    let (mut area, mut un, mut moving, mut resid) = (0u32, 0u32, 0u32, 0u64);
    for j in 0..bh {
        for i in 0..bw {
            let k = j * bw + i;
            resid += best[k] as u64;
            if best[k] > UNEXPLAINED {
                un += 1;
                if around(i, j).filter(|&(i, j)| unexplained(i, j)).count() as u32 >= SOLID {
                    area += 1;
                }
            }
            let (vx, vy) = vec_[k];
            let far = (vx as i32).pow(2) + (vy as i32).pow(2) >= 16;
            // matched far better than without the move
            if far && zero[k] >= 4 * BLOCK_PX && best[k] as f32 <= 0.4 * zero[k] as f32 {
                // … and in step with the blocks around it (the picture's edge
                // counts as agreeing)
                let agree = around(i, j)
                    .filter(|&(ni, nj)| (ni, nj) != (i as isize, j as isize))
                    .filter(|&(ni, nj)| {
                        let (ni, nj) = (ni.clamp(0, bw as isize - 1) as usize, nj.clamp(0, bh as isize - 1) as usize);
                        let (ux, uy) = vec_[nj * bw + ni];
                        (ux as i32 - vx as i32).abs() <= 2 && (uy as i32 - vy as i32).abs() <= 2
                    })
                    .count();
                if agree >= 4 {
                    moving += 1;
                }
            }
        }
    }
    Pair {
        area: area as f32 / n as f32,
        unexplained: un as f32 / n as f32,
        moving: moving as f32 / n as f32,
        resid: resid as f32 / (n as u64 * BLOCK_PX as u64) as f32,
    }
}

/// How often the guard steps in, logged every 10 s when it did.
#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    intervals: u32,
    held_intervals: u32,
    frames: u32,
    held_frames: u32,
}

impl Stats {
    fn report(&mut self) {
        let now = Instant::now();
        let since = *self.since.get_or_insert(now);
        if now - since < Duration::from_secs(10) {
            return;
        }
        let msg = format!(
            "interpolation guard: held {}/{} source intervals ({}/{} output frames) in {:.0} s",
            self.held_intervals,
            self.intervals,
            self.held_frames,
            self.frames,
            (now - since).as_secs_f64()
        );
        if self.held_intervals > 0 {
            log::info!(target: "motio::fruc", "{msg}");
        } else {
            log::debug!(target: "motio::fruc", "{msg}");
        }
        *self = Stats { since: Some(now), ..Default::default() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 384;
    const H: usize = 160;

    /// Deterministic noise, 0..=255.
    fn noise(seed: u32, n: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 24) as u8
            })
            .collect()
    }

    /// A textured picture: noise blurred to features two pixels across (16 to
    /// a block, so unrelated blocks don't match by chance), at high contrast.
    /// `(ox, oy)` moves the picture's content.
    fn texture(seed: u32, ox: usize, oy: usize) -> Vec<u8> {
        const M: usize = 32;
        let (tw, th) = (W + 2 * M, H + 2 * M);
        let raw = noise(seed, tw * th);
        let mut out = vec![0u8; W * H];
        for y in 0..H {
            for x in 0..W {
                let (cx, cy) = (x + M - ox, y + M - oy);
                let s: i32 = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|&(dx, dy)| raw[(cy + dy) * tw + cx + dx] as i32).sum();
                out[y * W + x] = ((s / 4 - 128) * 2 + 128).clamp(0, 255) as u8;
            }
        }
        out
    }

    #[test]
    fn a_still_picture_is_explained() {
        let a = texture(1, 0, 0);
        let p = analyse(&a, &a, W, H);
        assert_eq!(p, Pair::default());
    }

    #[test]
    fn a_pan_is_explained_and_moving() {
        let (a, b) = (texture(1, 0, 0), texture(1, 7, 3));
        let p = analyse(&b, &a, W, H);
        // what the pan brings in at the top and left edges is unexplained, but
        // a seam one block wide is not area
        assert!(p.area == 0.0 && p.unexplained < 0.08, "{p:?}");
        assert!(p.moving > 0.85, "{p:?}");
        assert!(Policy::default().classify(p) == (Kind::Calm, false));
    }

    #[test]
    fn a_fade_is_explained() {
        let a = texture(1, 0, 0);
        let b: Vec<u8> = a.iter().map(|&v| (v / 2 + 40).saturating_add(30)).collect();
        let dim: Vec<u8> = a.iter().map(|&v| v / 2 + 40).collect();
        let p = analyse(&b, &dim, W, H);
        assert!(p.area == 0.0 && p.resid < 1.0, "{p:?}");
    }

    #[test]
    fn unrelated_pictures_are_a_cut() {
        let (a, b) = (texture(1, 0, 0), texture(2, 0, 0));
        let p = analyse(&b, &a, W, H);
        assert!(p.unexplained > 0.9 && p.area > 0.9 && p.moving < MOVING, "{p:?}");
        assert_eq!(Policy::default().classify(p).0, Kind::Cut);
    }

    #[test]
    fn a_patch_that_changes_is_unexplained_area() {
        let a = texture(1, 0, 0);
        let other = texture(2, 0, 0);
        let mut b = a.clone();
        // 64×48 px = 48 of 960 blocks = 5 % of the picture
        for y in 40..88 {
            b[y * W + 96..][..64].copy_from_slice(&other[y * W + 96..][..64]);
        }
        let p = analyse(&b, &a, W, H);
        assert!((0.03..0.06).contains(&p.area), "{p:?}");
        assert_eq!(Policy::default().classify(p), (Kind::Hot, false));
    }

    #[test]
    fn thin_unexplained_seams_are_not_area() {
        let a = texture(1, 0, 0);
        let other = texture(2, 0, 0);
        let mut b = a.clone();
        // one block wide, the full height: 20 of 960 blocks, none of them solid
        for y in 0..H {
            b[y * W + 200..][..8].copy_from_slice(&other[y * W + 200..][..8]);
        }
        let p = analyse(&b, &a, W, H);
        assert!(p.unexplained > 0.015 && p.area == 0.0, "{p:?}");
    }

    fn pair(area: f32, unexplained: f32, moving: f32) -> Pair {
        Pair { area, unexplained, moving, resid: unexplained * 12.0 }
    }

    #[test]
    fn steady_glitter_is_texture_but_its_first_interval_is_not() {
        let mut p = Policy::default();
        assert_eq!(p.classify(pair(0.005, 0.05, 0.0)), (Kind::Calm, false));
        // jumps in: a cut into the water shot
        assert_eq!(p.classify(pair(0.40, 0.50, 0.0)), (Kind::Cut, false));
        assert_eq!(p.classify(pair(0.40, 0.52, 0.0)), (Kind::Texture, true));
        assert_eq!(p.classify(pair(0.38, 0.49, 0.005)), (Kind::Texture, true));
        // something moves through it
        assert_eq!(p.classify(pair(0.38, 0.44, 0.08)), (Kind::Hot, false));
        // a patch of chaos is not texture however steady it is
        let mut p = Policy::default();
        assert_eq!(p.classify(pair(0.15, 0.22, 0.0)).0, Kind::Hot);
        assert_eq!(p.classify(pair(0.15, 0.22, 0.0)).0, Kind::Hot);
    }

    /// Holds for a run of intervals, judged with [`LEAD`] intervals of lookahead.
    fn holds(kinds: &[Kind]) -> String {
        let mut p = Policy::default();
        (0..kinds.len()).map(|k| if p.hold(kinds[k], kinds[k + 1..].iter().copied().take(LEAD)) { 'H' } else { '.' }).collect()
    }

    #[test]
    fn hot_intervals_hold_their_neighbours_and_cuts_only_themselves() {
        use Kind::{Calm as C, Cut as X, Hot as O, Texture as T};
        let tail = TAIL as usize;
        let run = |head: &[Kind], calm: usize| holds(&[head, &vec![C; calm]].concat());
        let hs = |n: usize| "H".repeat(n);
        // two before, itself, and the tail after
        assert_eq!(run(&[C, C, C, C, O], tail + 2), format!("..{}..", hs(3 + tail)));
        assert_eq!(holds(&[C, C, C, X, C, C, C]), "...H...");
        // a cut ends the tail, and nothing is held for trouble beyond it
        assert_eq!(holds(&[O, C, C, X, C, C, O, C]), "HHHHHHHH");
        assert_eq!(holds(&[O, C, X, C, C, C, C, C, C, X, O]), "HHH......HH");
        // so does water
        assert_eq!(holds(&[O, C, T, T, C, C]), "HH....");
        assert_eq!(holds(&[C, C, C, C]), "....");
    }

    /// Calibration aid, not a test: prints the verdict for every interval of a
    /// dump of consecutive source thumbnails, to compare against labelled
    /// frames. `MOTIO_GUARD_THUMBS` names a file of three little-endian u32
    /// (width, height, count) followed by count × width × height luma bytes.
    ///
    ///   cargo test --release --bin motio guard::tests::dump -- --ignored --nocapture
    #[test]
    #[ignore]
    fn dump() {
        let path = std::env::var("MOTIO_GUARD_THUMBS").expect("MOTIO_GUARD_THUMBS");
        let data = std::fs::read(path).unwrap();
        let word = |i: usize| u32::from_le_bytes(data[4 * i..][..4].try_into().unwrap()) as usize;
        let (w, h, n) = (word(0), word(1), word(2));
        let thumb = |k: usize| &data[12 + k * w * h..][..w * h];
        let mut policy = Policy::default();
        let t0 = Instant::now();
        let judged: Vec<_> = (1..n).map(|k| (analyse(thumb(k), thumb(k - 1), w, h), k)).collect();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / judged.len().max(1) as f64;
        let kinds: Vec<_> = judged.iter().map(|&(p, _)| policy.classify(p)).collect();
        let mut policy = Policy::default();
        let mut held = 0;
        for (k, &(p, a)) in judged.iter().enumerate() {
            let hold = policy.hold(kinds[k].0, kinds[k + 1..].iter().map(|x| x.0).take(LEAD));
            held += hold as usize;
            println!(
                "{} {:.4} {:.4} {:.4} {:.2} {:?} {} {}",
                a - 1,
                p.area,
                p.unexplained,
                p.moving,
                p.resid,
                kinds[k].0,
                kinds[k].1 as u8,
                hold as u8
            );
        }
        eprintln!("held {held}/{} intervals, {ms:.2} ms per interval", judged.len());
    }
}
