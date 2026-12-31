//! Subtitle auto-sync: line the subtitle's timing up with where people
//! actually talk.
//!
//! 1. **Speech map.** The audio is decoded once (in the background) into a
//!    10 ms on/off speech signal. With 5.1/7.1 audio only the centre channel is
//!    used: mixes put dialogue there, so music and effects barely leak in.
//!    Each 10 ms frame is band-passed to the voice range; it counts as speech
//!    when it stands clearly above the *local* noise floor.
//! 2. **Global fit.** Every candidate (frame-rate ratio, offset) is scored by
//!    how much of the subtitles' on-screen time lands on speech (+1) versus
//!    silence (−1), using prefix sums so each line costs O(1).
//! 3. **Piecewise fit.** The track is cut into ~8 minute stretches, each
//!    allowed its own small correction around the global fit, so cuts that
//!    differ between releases (extra scenes, adverts) still line up.
//!
//! Advert and credit lines (`subs::is_ad`) never take part: they sit where no
//! one speaks and would only drag the fit.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use anyhow::{anyhow, Result};
use ffmpeg_next as ff;
use ff::ffi;

use crate::dsp::Biquad;
use crate::subs::{self, SubDecoder, SubEvent, SubStore};

/// Speech-map resolution.
pub const STEP: f64 = 0.01;

/// Per 10 ms: +1 speech, −1 no speech, 0 not analysed.
pub type SpeechMap = Vec<i8>;

pub enum Source {
    Embedded(usize),
    Loaded(Vec<SubEvent>),
}

/// Collect the selected text track in the audio pass. Only a complete timeline
/// allows sampling long files (75 s out of every 150 s) without losing cues.
pub fn analyse(path: &str, stream: Option<usize>, source: Source, progress: &AtomicU32, cancel: &AtomicBool) -> Result<(SpeechMap, Vec<SubEvent>)> {
    let mut input = ff::format::input(&path)?;
    let duration = if input.duration() > 0 { input.duration() as f64 / ffi::AV_TIME_BASE as f64 } else { 0.0 };
    let (idx, par, tb) = {
        let st = match stream {
            Some(i) => input.stream(i).ok_or_else(|| anyhow!("no stream {i}"))?,
            None => input.streams().best(ff::media::Type::Audio).ok_or_else(|| anyhow!("no audio"))?,
        };
        (st.index(), st.parameters(), st.time_base())
    };
    let mut store = SubStore::default();
    let mut sub = match source {
        Source::Loaded(events) => {
            store.events = events;
            None
        }
        Source::Embedded(i) => {
            let st = input.stream(i).ok_or_else(|| anyhow!("no subtitle stream {i}"))?;
            if !subs::is_text_sub(st.parameters().id()) {
                return Err(anyhow!("select a text subtitle track"));
            }
            Some((i, SubDecoder::new(st.parameters(), st.time_base())?))
        }
    };
    // Skip video and all unselected streams.
    unsafe {
        let ctx = input.as_mut_ptr();
        for i in 0..(*ctx).nb_streams as usize {
            if i != idx && !sub.as_ref().is_some_and(|(s, _)| *s == i) {
                (**(*ctx).streams.add(i)).discard = ffi::AVDiscard::AVDISCARD_ALL;
            }
        }
    }
    let mut dec = ff::codec::context::Context::from_parameters(par)?.decoder().audio()?;
    let n = ((duration.max(1.0) + 5.0) / STEP) as usize;
    let mut sum = vec![0f32; n];
    let mut cnt = vec![0u16; n];

    let windows: Vec<(f64, f64)> = if sub.is_some() || duration < 1800.0 {
        vec![(0.0, f64::INFINITY)]
    } else {
        let (len, every) = (75.0, 150.0);
        (0..).map(|k| k as f64 * every).take_while(|&t| t < duration).map(|t| (t, t + len)).collect()
    };
    let total: f64 = windows.iter().map(|(a, b)| b.min(duration.max(*a + 1.0)) - a).sum();
    let mut done = 0.0;

    let mut graph: Option<ff::filter::Graph> = None;
    let mut bands = [Biquad::default(); 2];
    let mut frame = ff::frame::Audio::empty();
    let mut out = ff::frame::Audio::empty();

    for &(w0, w1) in &windows {
        if w0 > 0.0 {
            let ts = (w0 * ffi::AV_TIME_BASE as f64) as i64;
            if input.seek(ts, ..ts).is_err() {
                continue;
            }
            dec.flush();
        }
        // band-pass to the voice range, rebuilt per window (fresh state)
        let mut rate_seen = 0u32;
        'win: loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("cancelled"));
            }
            let mut pkt = ff::Packet::empty();
            match pkt.read(&mut input) {
                Ok(()) => {}
                Err(ff::Error::Eof) => break,
                Err(e) => return Err(e.into()),
            }
            if let Some((i, decoder)) = &mut sub {
                if pkt.stream() == *i {
                    if let Some(event) = decoder.decode(&pkt) {
                        store.push(event);
                    }
                    continue;
                }
            }
            if pkt.stream() != idx || dec.send_packet(&pkt).is_err() {
                continue;
            }
            while dec.receive_frame(&mut frame).is_ok() {
                let Some(pts) = frame.pts().map(|p| p as f64 * f64::from(tb)) else { continue };
                if pts >= w1 {
                    break 'win;
                }
                if graph.is_none() {
                    graph = Some(voice_graph(&frame, tb)?);
                }
                let g = graph.as_mut().unwrap();
                if g.get("in").unwrap().source().add(&frame).is_err() {
                    continue;
                }
                while g.get("out").unwrap().sink().frame(&mut out).is_ok() {
                    let rate = out.rate().max(1);
                    if rate != rate_seen {
                        rate_seen = rate;
                        bands[0].high_pass(rate as f32, 250.0, 0.707);
                        bands[1].low_pass(rate as f32, 3400.0, 0.707);
                    }
                    let ns = out.samples();
                    let x: &[f32] = bytemuck::cast_slice(&out.data(0)[..ns * 4]);
                    for (k, &v) in x.iter().enumerate() {
                        let y = bands[0].run(v);
                        let y = bands[1].run(y);
                        let i = ((pts + k as f64 / rate as f64) / STEP) as usize;
                        if i < n {
                            sum[i] += y * y;
                            cnt[i] = cnt[i].saturating_add(1);
                        }
                    }
                }
                if duration > 0.0 {
                    let pos = (pts - w0).max(0.0);
                    progress.store((((done + pos) / total) * 1000.0).min(999.0) as u32, Ordering::Relaxed);
                }
            }
        }
        done += (w1.min(duration.max(w0 + 1.0))) - w0;
    }
    progress.store(1000, Ordering::Relaxed);
    let db: Vec<Option<f32>> = (0..n).map(|i| (cnt[i] > 8).then(|| 10.0 * (sum[i] / cnt[i] as f32 + 1e-12).log10())).collect();
    Ok((detect_speech(&db), store.events))
}

/// abuffer → one voice channel (centre if there is one) as float.
fn voice_graph(f: &ff::frame::Audio, tb: ff::Rational) -> Result<ff::filter::Graph> {
    let (fmt, layout, has_fc, channels) = unsafe {
        let p = f.as_ptr();
        let mut buf = [0i8; 128];
        ffi::av_channel_layout_describe(&(*p).ch_layout, buf.as_mut_ptr() as *mut _, buf.len());
        let layout = std::ffi::CStr::from_ptr(buf.as_ptr() as *const _).to_string_lossy().into_owned();
        let fc = ffi::av_channel_layout_index_from_channel(&(*p).ch_layout, ffi::AVChannel::AV_CHAN_FRONT_CENTER) >= 0;
        let name = std::ffi::CStr::from_ptr(ffi::av_get_sample_fmt_name(std::mem::transmute::<i32, ffi::AVSampleFormat>((*p).format)))
            .to_string_lossy()
            .into_owned();
        (name, layout, fc, (*p).ch_layout.nb_channels)
    };
    let mut g = ff::filter::Graph::new();
    let args = format!(
        "time_base={}/{}:sample_rate={}:sample_fmt={fmt}:channel_layout={layout}",
        tb.numerator(),
        tb.denominator().max(1),
        f.rate()
    );
    g.add(&ff::filter::find("abuffer").unwrap(), "in", &args)?;
    g.add(&ff::filter::find("abuffersink").unwrap(), "out", "")?;
    // dialogue lives in the centre channel of 5.1/7.1 mixes
    let pick = if has_fc && channels >= 3 {
        "pan=mono|c0=FC"
    } else if channels >= 2 {
        "pan=mono|c0=0.5*c0+0.5*c1"
    } else {
        "anull"
    };
    g.output("in", 0)?.input("out", 0)?.parse(&format!("{pick},aformat=sample_fmts=flt:channel_layouts=mono"))?;
    g.validate()?;
    Ok(g)
}

/// 10 ms energies (dB, None = not analysed) → speech map. A frame is speech
/// when it is loud in absolute terms and ~9 dB above the quieter part of the
/// 6 s around it (so steady music or rain doesn't count).
fn detect_speech(db: &[Option<f32>]) -> SpeechMap {
    let n = db.len();
    let blk = 50;
    let nb = n.div_ceil(blk);
    let block_floor: Vec<Option<f32>> = (0..nb)
        .map(|b| {
            let mut v: Vec<f32> = db[b * blk..((b + 1) * blk).min(n)].iter().flatten().copied().collect();
            if v.len() < 10 {
                return None;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            Some(v[v.len() / 5])
        })
        .collect();
    let floor: Vec<Option<f32>> = (0..nb)
        .map(|b| {
            let mut v: Vec<f32> = block_floor[b.saturating_sub(6)..(b + 7).min(nb)].iter().flatten().copied().collect();
            if v.is_empty() {
                return None;
            }
            v.sort_by(|a, b| a.total_cmp(b));
            Some(v[v.len() / 5])
        })
        .collect();
    let mut s: Vec<i8> = (0..n)
        .map(|i| match (db[i], floor[i / blk]) {
            (Some(d), Some(f)) => if d > -58.0 && d > f + 9.0 { 1 } else { -1 },
            _ => 0,
        })
        .collect();
    // close gaps between syllables (≤ 200 ms), drop blips (< 80 ms)
    let runs = |s: &[i8], want: i8| -> Vec<(usize, usize)> {
        let mut out = vec![];
        let mut i = 0;
        while i < s.len() {
            if s[i] == want {
                let j = (i..s.len()).find(|&k| s[k] != want).unwrap_or(s.len());
                out.push((i, j));
                i = j;
            } else {
                i += 1;
            }
        }
        out
    };
    for (a, b) in runs(&s, -1) {
        if a > 0 && b < n && s[a - 1] == 1 && s[b] == 1 && b - a <= 20 {
            s[a..b].fill(1);
        }
    }
    for (a, b) in runs(&s, 1) {
        if b - a < 8 {
            s[a..b].fill(-1);
        }
    }
    s
}

/// Result of a fit.
pub struct Fit {
    /// Frame-rate ratio applied to subtitle times.
    pub scale: f64,
    /// Offset of the whole track, seconds (after scaling).
    pub offset: f64,
    /// Stretches that needed their own correction.
    pub pieces: usize,
    /// 0..1: share of usable subtitle time that lands on speech, after…
    pub match_rate: f64,
    /// …and before the fit.
    pub before: f64,
    pub events: Vec<SubEvent>,
}

struct Scorer {
    /// prefix sums of the map (+1 speech, −1 silence, 0 unknown)
    pre: Vec<i64>,
    /// prefix count of analysed frames
    known: Vec<i64>,
}

impl Scorer {
    fn new(speech: &[i8]) -> Self {
        let mut pre = Vec::with_capacity(speech.len() + 1);
        let mut known = Vec::with_capacity(speech.len() + 1);
        pre.push(0i64);
        known.push(0i64);
        let (mut acc, mut k) = (0i64, 0i64);
        for &s in speech {
            acc += s as i64;
            k += (s != 0) as i64;
            pre.push(acc);
            known.push(k);
        }
        Self { pre, known }
    }
    /// Score of the interval [a, b) seconds.
    #[inline]
    fn interval(&self, a: f64, b: f64) -> i64 {
        let n = self.pre.len() - 1;
        let i = ((a / STEP).max(0.0) as usize).min(n);
        let j = ((b / STEP).max(0.0) as usize).min(n);
        if j <= i {
            // outside the audio: a mild penalty, so shifting lines off the end isn't free
            return -(((b - a) / STEP) as i64) / 4;
        }
        self.pre[j] - self.pre[i]
    }
    /// (speech frames, analysed frames) in [a, b).
    fn counts(&self, a: f64, b: f64) -> (f64, f64) {
        let n = self.pre.len() - 1;
        let i = ((a / STEP).max(0.0) as usize).min(n);
        let j = ((b / STEP).max(0.0) as usize).min(n);
        if j <= i {
            return (0.0, 0.0);
        }
        let k = (self.known[j] - self.known[i]) as f64;
        let s = (self.pre[j] - self.pre[i]) as f64;
        ((s + k) / 2.0, k)
    }
}

/// Lines that take part in the fit: dialogue of a sensible length.
fn usable(events: &[SubEvent]) -> Vec<(f64, f64)> {
    events
        .iter()
        .filter(|e| !e.ad && e.end.is_finite() && !e.text.trim().is_empty())
        .map(|e| (e.start, e.end))
        .filter(|(a, b)| b - a >= 0.4 && b - a <= 12.0)
        .collect::<Vec<_>>()
}

fn score(sc: &Scorer, lines: &[(f64, f64)], scale: f64, off: f64) -> i64 {
    lines.iter().map(|&(a, b)| sc.interval(a * scale + off, b * scale + off)).sum()
}

/// Best offset for `lines` (already scaled) within [lo, hi], coarse then fine.
fn best_offset(sc: &Scorer, lines: &[(f64, f64)], scale: f64, lo: f64, hi: f64, coarse: f64) -> (f64, i64) {
    let mut best = (0.0, i64::MIN);
    let mut o = lo;
    while o <= hi {
        let s = score(sc, lines, scale, o);
        if s > best.1 {
            best = (o, s);
        }
        o += coarse;
    }
    let (c, _) = best;
    let mut o = c - coarse;
    while o <= c + coarse {
        let s = score(sc, lines, scale, o);
        if s > best.1 {
            best = (o, s);
        }
        o += STEP;
    }
    best
}

/// Fit `events` to the speech map.
pub fn fit(events: &[SubEvent], speech: &[i8]) -> Result<Fit> {
    let lines = usable(events);
    if lines.len() < 20 {
        return Err(anyhow!("too few dialogue lines to sync"));
    }
    let sc = Scorer::new(speech);
    // frame-rate mismatches between releases (PAL speed-up and friends)
    const SCALES: &[f64] = &[1.0, 25.0 / 23.976, 23.976 / 25.0, 25.0 / 24.0, 24.0 / 25.0, 24.0 / 23.976, 23.976 / 24.0];
    let mut best = (1.0, 0.0, i64::MIN);
    for &s in SCALES {
        let (o, v) = best_offset(&sc, &lines, s, -180.0, 180.0, 0.1);
        if v > best.2 {
            best = (s, o, v);
        }
    }
    let (scale, offset, _) = best;

    // piecewise: ~8 minute stretches, each within ±10 s of the global fit
    let span = 480.0;
    let t0 = lines.first().map(|l| l.0).unwrap_or(0.0);
    let t1 = lines.last().map(|l| l.1).unwrap_or(0.0);
    let nseg = (((t1 - t0) / span).ceil() as usize).max(1);
    let mut offs = vec![offset; nseg];
    let seg_of = |t: f64| (((t - t0) / span) as usize).min(nseg - 1);
    for (k, off) in offs.iter_mut().enumerate() {
        let seg: Vec<(f64, f64)> = lines.iter().copied().filter(|l| seg_of(l.0) == k).collect();
        if seg.len() < 12 {
            continue;
        }
        let base = score(&sc, &seg, scale, offset);
        let (o, v) = best_offset(&sc, &seg, scale, offset - 10.0, offset + 10.0, 0.05);
        // take the local fit only when it is clearly better
        let known: f64 = seg.iter().map(|&(a, b)| sc.counts(a * scale + offset, b * scale + offset).1).sum();
        if known < 300.0 {
            continue; // too little of this stretch was analysed
        }
        let gain = (v - base) as f64 / known;
        if gain > 0.04 {
            *off = o;
        }
    }
    // smooth isolated outliers
    if nseg >= 3 {
        let src = offs.clone();
        for k in 1..nseg - 1 {
            let mut v = [src[k - 1], src[k], src[k + 1]];
            v.sort_by(|a, b| a.total_cmp(b));
            if (src[k] - v[1]).abs() > 1.5 && (src[k - 1] - src[k + 1]).abs() < 0.5 {
                offs[k] = v[1];
            }
        }
    }
    // Per line offsets. Where two neighbouring stretches disagree, find the
    // line where one timing hands over to the other (a cut scene, an advert
    // break) instead of switching at the stretch boundary.
    let mut line_off: Vec<f64> = lines.iter().map(|l| offs[seg_of(l.0)]).collect();
    for k in 0..nseg.saturating_sub(1) {
        let (oa, ob) = (offs[k], offs[k + 1]);
        if (oa - ob).abs() < 0.3 {
            continue;
        }
        let idx: Vec<usize> = (0..lines.len()).filter(|&i| seg_of(lines[i].0) == k || seg_of(lines[i].0) == k + 1).collect();
        let sa: Vec<i64> = idx.iter().map(|&i| sc.interval(lines[i].0 * scale + oa, lines[i].1 * scale + oa)).collect();
        let sb: Vec<i64> = idx.iter().map(|&i| sc.interval(lines[i].0 * scale + ob, lines[i].1 * scale + ob)).collect();
        // split j: lines [0, j) take oa, [j, ..) take ob
        let total_b: i64 = sb.iter().sum();
        let (mut best_j, mut best) = (0usize, total_b);
        let (mut left, mut right) = (0i64, total_b);
        for j in 0..idx.len() {
            left += sa[j];
            right -= sb[j];
            if left + right > best {
                best = left + right;
                best_j = j + 1;
            }
        }
        for (n, &i) in idx.iter().enumerate() {
            line_off[i] = if n < best_j { oa } else { ob };
        }
    }
    let pieces = {
        let mut n = 0;
        for w in line_off.windows(2) {
            if (w[0] - w[1]).abs() > 0.6 {
                n += 1;
            }
        }
        n
    };
    // any time → the offset of the nearest usable line at or before it
    let shift = |t: f64| -> f64 {
        if !t.is_finite() {
            return t;
        }
        let i = lines.partition_point(|l| l.0 <= t);
        let o = if i == 0 { line_off.first().copied().unwrap_or(offset) } else { line_off[i - 1] };
        t * scale + o
    };
    let out: Vec<SubEvent> = events
        .iter()
        .map(|e| {
            let mut e = e.clone();
            let s = shift(e.start);
            e.end = if e.end.is_finite() { s + (e.end - e.start) * scale } else { e.end };
            e.start = s;
            e
        })
        .collect();
    let rate = |f: &dyn Fn(f64) -> f64, s: f64| {
        let (mut hit, mut total) = (0.0, 0.0);
        for &(a, b) in &lines {
            let (h, k) = sc.counts(f(a), f(a) + (b - a) * s);
            hit += h;
            total += k;
        }
        hit / f64::max(total, 1.0)
    };
    let match_rate = rate(&shift, scale);
    let before = rate(&|t| t, 1.0);
    Ok(Fit { scale, offset, pieces, match_rate, before, events: out })
}
