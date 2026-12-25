//! Intro detection.
//!
//! Two sources, cheapest first:
//! 1. **Chapters.** A chapter named Intro / Opening is exact. Most remuxes
//!    and WEB releases carry one.
//! 2. **Audio.** When chapters do not name an intro, the opening theme is
//!    the same audio in every episode. Envelopes (0.2 s RMS, in dB, the first
//!    15 minutes, audio only) are compared against up to four siblings in the
//!    folder: the best 10 s window correlation scores every time shift, local
//!    correlation finds the repeated stretch, and a linear fit (allowing a
//!    loudness or gain difference) trims its exact edges.
//!
//! Detection runs in the background; the player never waits for it.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, Result};
use ffmpeg_next as ff;
use ff::ffi;

/// Envelope resolution, bins per second.
pub const HZ: f64 = 5.0;
const MAX_SCAN: f64 = 900.0;
const MIN_INTRO: f64 = 20.0;
const MAX_INTRO: f64 = 240.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intro {
    pub start: f64,
    pub end: f64,
}

/// A chapter whose title names the opening, when it is a plausible length.
pub fn from_chapters(chapters: &[(f64, String)], duration: f64) -> Option<Intro> {
    let limit = if duration > 0.0 { duration } else { f64::INFINITY };
    for (i, (start, title)) in chapters.iter().enumerate() {
        if !title_is_intro(title) || !start.is_finite() {
            continue;
        }
        let end = chapters.get(i + 1).map(|c| c.0).unwrap_or(limit);
        if !end.is_finite() || end <= *start {
            continue;
        }
        let len = end - *start;
        if !(5.0..=MAX_INTRO).contains(&len) || *start > limit * 0.65 {
            continue;
        }
        return Some(Intro { start: start.max(0.0), end });
    }
    None
}

fn title_is_intro(title: &str) -> bool {
    let t = title.trim().to_lowercase();
    if t.is_empty() {
        return false;
    }
    const BAD: &[&str] = &["end", "credit", "outro", "closing", "next ep", "preview", "trailer"];
    if BAD.iter().any(|b| t.contains(b)) {
        return false;
    }
    if t.contains("title sequence") || t.contains("theme song") || t.contains("opening theme") {
        return true;
    }
    t.split(|c: char| !c.is_alphanumeric()).any(|w| matches!(w, "intro" | "opening" | "op"))
}

/// Log-energy envelope of the first audio stream, 0.2 s per bin.
pub fn envelope(path: &str, cancel: &AtomicBool) -> Result<Vec<f32>> {
    let mut input = ff::format::input(&path)?;
    let (idx, par, tb) = {
        let st = input.streams().best(ff::media::Type::Audio).ok_or_else(|| anyhow!("no audio"))?;
        (st.index(), st.parameters(), st.time_base())
    };
    // Only the audio stream is wanted: let the demuxer skip the rest.
    unsafe {
        let ctx = input.as_mut_ptr();
        for i in 0..(*ctx).nb_streams as usize {
            if i != idx {
                (**(*ctx).streams.add(i)).discard = ffi::AVDiscard::AVDISCARD_ALL;
            }
        }
    }
    let mut dec = ff::codec::context::Context::from_parameters(par)?.decoder().audio()?;
    let n = (MAX_SCAN * HZ) as usize;
    let mut sum = vec![0f64; n];
    let mut cnt = vec![0u32; n];
    let mut graph: Option<ff::filter::Graph> = None;
    let mut frame = ff::frame::Audio::empty();
    let mut out = ff::frame::Audio::empty();
    let mut packets = input.packets();
    'outer: loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("cancelled"));
        }
        let Some((st, pkt)) = packets.next() else { break };
        if st.index() != idx || dec.send_packet(&pkt).is_err() {
            continue;
        }
        while dec.receive_frame(&mut frame).is_ok() {
            let Some(pts) = frame.pts().map(|p| p as f64 * f64::from(tb)) else { continue };
            if pts >= MAX_SCAN {
                break 'outer;
            }
            if graph.is_none() {
                graph = Some(mono_graph(&frame, tb)?);
            }
            let g = graph.as_mut().unwrap();
            if g.get("in").unwrap().source().add(&frame).is_err() {
                continue;
            }
            while g.get("out").unwrap().sink().frame(&mut out).is_ok() {
                let rate = out.rate().max(1);
                let ns = out.samples();
                if ns == 0 {
                    continue;
                }
                let data = out.data(0);
                let nbytes = data.len().min(ns * 4);
                let x: &[f32] = bytemuck::cast_slice(&data[..nbytes]);
                for (k, &v) in x.iter().enumerate() {
                    let t = pts + k as f64 / rate as f64;
                    if t >= MAX_SCAN {
                        break;
                    }
                    let i = (t * HZ) as usize;
                    if i < n {
                        sum[i] += f64::from(v) * f64::from(v);
                        cnt[i] += 1;
                    }
                }
            }
        }
    }
    let last = cnt.iter().rposition(|&c| c > 0).map(|i| i + 1).unwrap_or(0);
    Ok((0..last).map(|i| if cnt[i] > 0 { (10.0 * (sum[i] / f64::from(cnt[i]) + 1e-12).log10()) as f32 } else { -90.0 }).collect())
}

/// abuffer → 8 kHz mono float for the RMS envelope.
fn mono_graph(f: &ff::frame::Audio, tb: ff::Rational) -> Result<ff::filter::Graph> {
    let (fmt, layout) = unsafe {
        let p = f.as_ptr();
        let mut buf = [0i8; 128];
        ffi::av_channel_layout_describe(&(*p).ch_layout, buf.as_mut_ptr() as *mut _, buf.len());
        let layout = std::ffi::CStr::from_ptr(buf.as_ptr() as *const _).to_string_lossy().into_owned();
        let name = std::ffi::CStr::from_ptr(ffi::av_get_sample_fmt_name(std::mem::transmute::<i32, ffi::AVSampleFormat>((*p).format)))
            .to_string_lossy()
            .into_owned();
        (name, layout)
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
    g.output("in", 0)?.input("out", 0)?.parse("aresample=8000,aformat=sample_fmts=flt:channel_layouts=mono")?;
    g.validate()?;
    Ok(g)
}

fn smooth(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    (0..n).map(|i| 0.25 * x[i.saturating_sub(1)] + 0.5 * x[i] + 0.25 * x[(i + 1).min(n - 1)]).collect()
}


fn local_corr(x: &[f32], y: &[f32], shift: i32, i: usize, w: usize) -> Option<f32> {
    let half = w / 2;
    let l = i.checked_sub(half)?;
    let r = l + w;
    if r > x.len() {
        return None;
    }
    let yl = l as i32 - shift;
    let yr = r as i32 - shift;
    if yl < 0 || yr as usize > y.len() {
        return None;
    }
    let (yl, yr) = (yl as usize, yr as usize);
    let xs = &x[l..r];
    let ys = &y[yl..yr];
    let mx = xs.iter().sum::<f32>() / w as f32;
    let my = ys.iter().sum::<f32>() / w as f32;
    let mut vx = 0f32;
    let mut vy = 0f32;
    let mut cov = 0f32;
    for k in 0..w {
        let a = xs[k] - mx;
        let b = ys[k] - my;
        vx += a * a;
        vy += b * b;
        cov += a * b;
    }
    if vx < 1e-6 || vy < 1e-6 {
        Some(0.0)
    } else {
        Some(cov / (vx * vy).sqrt())
    }
}

/// Compare two envelopes and return the repeated opening in `a`, if there is
/// a convincing one.
pub fn match_intro(a_raw: &[f32], b_raw: &[f32]) -> Option<Intro> {
    if (a_raw.len() as f64) < HZ * 20.0 || (b_raw.len() as f64) < HZ * 20.0 {
        return None;
    }
    let a = smooth(a_raw);
    let b = smooth(b_raw);
    // Score every time shift by its best 10 s window correlation. Short sign
    // patterns break when the opening starts between two envelope bins, while
    // window correlation survives that sub-bin offset.
    let (win, stride) = (50usize, 10usize);
    let mut scored: Vec<(i32, f32)> = Vec::new();
    let lo_shift = -(b.len() as i32 - 10);
    let hi_shift = a.len() as i32 - 10;
    for shift in lo_shift..=hi_shift {
        let lo = 10usize.max(10i32.saturating_add(shift).max(0) as usize);
        let hi_i = ((a.len() - 10) as i32).min((b.len() - 10) as i32 + shift);
        if hi_i <= lo as i32 + win as i32 {
            continue;
        }
        let hi = hi_i as usize;
        let mut best_corr = 0f32;
        let mut i = lo;
        while i + win <= hi {
            if let Some(c) = local_corr(&a, &b, shift, i + win / 2, win) {
                if c > best_corr {
                    best_corr = c;
                }
            }
            i += stride;
        }
        if best_corr > 0.55 {
            scored.push((shift, best_corr));
        }
    }
    scored.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    // Keep distinct peaks, then try their immediate neighbours: a 0.2–0.8 s
    // offset can score slightly lower over a long window yet line up much
    // better for the short rough scan.
    let mut peaks: Vec<i32> = Vec::new();
    for (shift, _) in scored {
        if peaks.iter().any(|p| (p - shift).abs() < 24) {
            continue;
        }
        peaks.push(shift);
        if peaks.len() == 8 {
            break;
        }
    }
    let mut shifts: Vec<i32> = Vec::new();
    for peak in peaks {
        for d in -4..=4 {
            let s = peak + d;
            if !shifts.contains(&s) {
                shifts.push(s);
            }
        }
    }

    let (w, rough_min, gap) = (20usize, (HZ * 8.0) as usize, 8usize);
    let mut best: Option<(Intro, f32, f32)> = None;
    for shift in shifts {
        let lo = 10usize.max(10i32.saturating_add(shift).max(0) as usize);
        let hi_i = ((a.len() - 10) as i32).min((b.len() - 10) as i32 + shift);
        if hi_i <= lo as i32 {
            continue;
        }
        let hi = hi_i as usize;
        let mut runs: Vec<(usize, usize)> = vec![];
        let mut start: Option<(usize, usize)> = None;
        for i in lo..hi {
            let good = local_corr(&a, &b, shift, i, w).is_some_and(|r| r > 0.55);
            if good {
                match &mut start {
                    None => start = Some((i, i)),
                    Some((_, last)) if i - *last <= gap + 1 => *last = i,
                    Some((s, last)) => {
                        if *last - *s + 1 >= rough_min {
                            runs.push((*s, *last));
                        }
                        start = Some((i, i));
                    }
                }
            }
        }
        if let Some((s, last)) = start {
            if last - s + 1 >= rough_min {
                runs.push((s, last));
            }
        }
        log::debug!("intro shift {shift} rough {runs:?}");
        for (rs, re) in runs {
            let Some(intro) = refine(a_raw, b_raw, shift, rs, re) else { continue };
            let dur_a = a_raw.len() as f64 / HZ;
            let dur_b = b_raw.len() as f64 / HZ;
            if intro.start > dur_a * 0.65 || intro.start > dur_b * 0.65 {
                continue;
            }
            let Some(corr) = whole_fit(a_raw, b_raw, shift, intro) else { continue };
            log::debug!("intro refined {intro:?} corr {corr:.3}");
            if corr < 0.80 {
                continue;
            }
            let score = (intro.end - intro.start) as f32 * corr;
            let better = match &best {
                None => true,
                // longest convincing stretch wins; ties prefer the earlier one
                Some((cur, _, cur_score)) => {
                    if (score - *cur_score).abs() <= 0.05 {
                        intro.start < cur.start
                    } else {
                        score > *cur_score
                    }
                }
            };
            if better {
                best = Some((intro, corr, score));
            }
        }
    }
    best.map(|(i, _, _)| i)
}

/// Trim the rough region's edges with a linear fit (gain + offset) between
/// the two envelopes.
fn refine(a: &[f32], b: &[f32], shift: i32, rs: usize, re: usize) -> Option<Intro> {
    let b_at = |i: usize| -> Option<f32> {
        let j = i as i32 - shift;
        (j >= 0 && (j as usize) < b.len()).then(|| b[j as usize])
    };
    let (c0, c1) = (rs + 10.min((re - rs) / 4), re.saturating_sub(10.min((re - rs) / 4)));
    let mut sx = 0f64;
    let mut sy = 0f64;
    let mut syy = 0f64;
    let mut sxy = 0f64;
    let mut n = 0f64;
    for i in c0..=c1 {
        let Some(y) = b_at(i) else { continue };
        let (x, y) = (f64::from(a[i]), f64::from(y));
        sx += x;
        sy += y;
        syy += y * y;
        sxy += x * y;
        n += 1.0;
    }
    if n < 5.0 {
        return None;
    }
    let (mx, my) = (sx / n, sy / n);
    let vy = syy - n * my * my;
    let cov = sxy - n * mx * my;
    let g = if vy > 1e-6 { cov / vy } else { 1.0 };
    let c = mx - g * my;
    let resid = |i: usize| -> Option<f32> {
        let y = b_at(i)?;
        let x = f64::from(a[i]);
        let err = (x - (g * f64::from(y) + c)).abs() as f32;
        let mut sum = 0f32;
        let mut cnt = 0f32;
        for d in -2i32..=2 {
            let k = i as i32 + d;
            if k < 0 || k as usize >= a.len() {
                continue;
            }
            if let Some(yk) = b_at(k as usize) {
                sum += (f64::from(a[k as usize]) - (g * f64::from(yk) + c)).abs() as f32;
                cnt += 1.0;
            }
        }
        Some(if cnt > 0.0 { sum / cnt } else { err })
    };
    let inner: Vec<f32> = (rs + 8..=re.saturating_sub(8)).step_by(3).filter_map(resid).collect();
    let mut inner_sorted = inner.clone();
    inner_sorted.sort_by(|x, y| x.total_cmp(y));
    let med = inner_sorted.get(inner_sorted.len() / 2).copied().unwrap_or(0.0);
    let thr = (med * 4.0).clamp(0.25, 2.0);
    let third = (rs * 2 + re) / 3;
    let two_third = (rs + re * 2) / 3;
    let mid = (third..=two_third).filter_map(|i| resid(i).map(|r| (i, r))).filter(|(_, r)| *r <= thr).min_by(|x, y| x.1.total_cmp(&y.1))?.0;
    // The rough run already carries up to half a correlation window of edge
    // blur; look only that far outside it for the precise cut.
    let (lo, hi) = (rs.saturating_sub(10), (re + 10).min(a.len()));
    let mut l = mid;
    while l > lo {
        let Some(r) = resid(l - 1) else { break };
        if r <= thr {
            l -= 1;
        } else {
            break;
        }
    }
    let mut r = mid;
    while r + 1 < hi {
        let Some(v) = resid(r + 1) else { break };
        if v <= thr {
            r += 1;
        } else {
            break;
        }
    }
    let intro = Intro { start: l as f64 / HZ, end: (r + 1) as f64 / HZ };
    let len = intro.end - intro.start;
    (MIN_INTRO..=MAX_INTRO).contains(&len).then_some(intro)
}

/// Correlation of the two raw envelopes over the refined region.
fn whole_fit(a: &[f32], b: &[f32], shift: i32, intro: Intro) -> Option<f32> {
    let l = (intro.start * HZ).round() as usize;
    let r = ((intro.end * HZ).round() as usize).min(a.len());
    let mut xs = Vec::with_capacity(r.saturating_sub(l));
    let mut ys = Vec::with_capacity(r.saturating_sub(l));
    for i in l..r {
        let j = i as i32 - shift;
        if j < 0 || j as usize >= b.len() {
            continue;
        }
        xs.push(a[i]);
        ys.push(b[j as usize]);
    }
    if xs.len() < 10 {
        return None;
    }
    let n = xs.len() as f32;
    let mx = xs.iter().sum::<f32>() / n;
    let my = ys.iter().sum::<f32>() / n;
    let (mut vx, mut vy, mut cov) = (0f32, 0f32, 0f32);
    for k in 0..xs.len() {
        let dx = xs[k] - mx;
        let dy = ys[k] - my;
        vx += dx * dx;
        vy += dy * dy;
        cov += dx * dy;
    }
    if vx < 1e-6 || vy < 1e-6 {
        return None;
    }
    Some(cov / (vx * vy).sqrt())
}

/// Whether two path strings name the same file, even with different separators.
pub fn same_file(a: &str, b: &str) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => Path::new(a) == Path::new(b),
    }
}

/// An unnamed chapter whose length matches a known shared opening. Some
/// releases (e.g. a pilot with its own mix) keep chapters named "Chapter N";
/// the chapter cut still lines up with the intro length.
pub fn chapter_by_length(chapters: &[(f64, String)], len: f64) -> Option<Intro> {
    let mut best: Option<(Intro, f64)> = None;
    for (i, (start, _)) in chapters.iter().enumerate() {
        let Some(&(end, _)) = chapters.get(i + 1) else { continue };
        if !start.is_finite() || !end.is_finite() || *start < 30.0 || end <= *start {
            continue;
        }
        let dur = end - *start;
        if dur < len * 0.8 || dur > len * 1.25 {
            continue;
        }
        let diff = (dur - len).abs();
        if best.as_ref().is_none_or(|(_, d)| diff < *d) {
            best = Some((Intro { start: *start, end }, diff));
        }
    }
    best.map(|(i, _)| i)
}

fn chapters_of(input: &ff::format::context::Input) -> Vec<(f64, String)> {
    let mut v: Vec<(f64, String)> = input
        .chapters()
        .map(|c| {
            let tb = c.time_base();
            let t = c.start() as f64 * tb.numerator() as f64 / tb.denominator().max(1) as f64;
            (t.max(0.0), c.metadata().get("title").map(str::to_string).unwrap_or_default())
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

fn shared_len(envs: &[Vec<f32>]) -> Option<f64> {
    for i in 0..envs.len() {
        for j in i + 1..envs.len() {
            if let Some(intro) = match_intro(&envs[i], &envs[j]) {
                return Some(intro.end - intro.start);
            }
        }
    }
    None
}

/// Decode the open file and up to four siblings in the background.
pub fn detect(path: &str, siblings: &[String], cancel: &AtomicBool) -> Result<Option<Intro>, String> {
    let cur = envelope(path, cancel).map_err(|e| e.to_string())?;
    if (cur.len() as f64) < HZ * 20.0 {
        return Ok(None);
    }
    let mut others: Vec<Vec<f32>> = Vec::new();
    let mut best_audio: Option<Intro> = None;
    for other in siblings.iter().filter(|p| !same_file(p, path)).take(4) {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let Ok(env) = envelope(other, cancel) else { continue };
        if let Some(intro) = match_intro(&cur, &env) {
            // A long opening match is convincing on its own; return without
            // decoding the remaining siblings.
            if intro.end - intro.start >= 30.0 {
                return Ok(Some(intro));
            }
            let longer = best_audio.is_none_or(|b| intro.end - intro.start > b.end - b.start);
            if longer {
                best_audio = Some(intro);
            }
        }
        others.push(env);
    }
    let shared = shared_len(&others);
    if let Some(intro) = best_audio {
        let len = intro.end - intro.start;
        // A partial melody match (e.g. a pilot with its own mix) is much
        // shorter than the opening the siblings share; reject it so the
        // chapter fallback can locate the real cut.
        let ok = match shared {
            Some(s) => len >= s * 0.6,
            None => true,
        };
        if ok {
            return Ok(Some(intro));
        }
    }
    // Current file's audio did not match (a pilot with its own mix, for
    // example). If siblings share an opening, fall back to a chapter cut of
    // the same length in the current file.
    let Some(len) = shared else { return Ok(None) };
    let Ok(input) = ff::format::input(&path) else { return Ok(None) };
    let chapters = chapters_of(&input);
    Ok(chapter_by_length(&chapters, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chapters(list: &[(f64, &str)], duration: f64) -> Option<Intro> {
        let v: Vec<(f64, String)> = list.iter().map(|(t, s)| (*t, (*s).to_string())).collect();
        from_chapters(&v, duration)
    }

    #[test]
    fn chapter_names() {
        assert_eq!(chapters(&[(0.0, "Cold open"), (120.0, "Opening"), (210.0, "Episode")], 1400.0), Some(Intro { start: 120.0, end: 210.0 }));
        assert_eq!(chapters(&[(300.0, "Intro"), (390.0, "Part 1")], 1400.0), Some(Intro { start: 300.0, end: 390.0 }));
        assert_eq!(chapters(&[(1200.0, "End credits"), (1320.0, "Preview")], 1400.0), None);
        assert_eq!(chapters(&[(0.0, "Intro"), (300.0, "Movie")], 1400.0), None);
        assert_eq!(chapters(&[], 1400.0), None);
    }

    #[test]
    fn finds_shared_opening() {
        let hz = HZ;
        let n = 3600;
        let ilen = (60.0 * hz) as usize;
        let base: Vec<f32> = (0..ilen)
            .map(|k| {
                let k = k as f32;
                0.5 * (k / 9.0).sin() + 0.35 * (k / 3.7).sin() + 0.2 * (k / 1.9).sin()
            })
            .collect();
        let mut noise = 1234567u32;
        let mut rnd = move || {
            noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
            (noise >> 8) as f32 / 16777216.0
        };
        let mut a: Vec<f32> = (0..n).map(|i| 0.35 * (i as f32 / 23.0).sin() + 0.25 * (i as f32 / 7.0).sin() + (rnd() - 0.5) * 0.4).collect();
        let mut b: Vec<f32> = (0..n).map(|i| 0.35 * (i as f32 / 19.0).sin() + 0.25 * (i as f32 / 5.0).sin() + (rnd() - 0.5) * 0.4).collect();
        for k in 0..ilen {
            a[(30.0 * hz) as usize + k] = base[k];
            b[(150.0 * hz) as usize + k] = base[k] * 1.4 + 1.5;
        }
        let found = match_intro(&a, &b).expect("shared opening");
        assert!((found.start - 30.0).abs() < 1.0, "{found:?}");
        assert!((found.end - 90.0).abs() < 1.0, "{found:?}");
    }

    #[test]
    fn ignores_unrelated_audio() {
        let n = 1800;
        let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 2.0 + ((i * 7919) % 13) as f32 * 0.12).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).sin() * 2.0 + ((i * 104729) % 17) as f32 * 0.09).collect();
        assert!(match_intro(&a, &b).is_none());
    }

    #[test]
    fn unnamed_chapter_matches_shared_length() {
        let list = vec![
            (0.0, String::from("Chapter 1")),
            (6.0, String::from("Chapter 2")),
            (436.4, String::from("Chapter 3")),
            (536.5, String::from("Chapter 4")),
            (1094.5, String::from("Chapter 5")),
        ];
        assert_eq!(chapter_by_length(&list, 93.6), Some(Intro { start: 436.4, end: 536.5 }));
        assert_eq!(chapter_by_length(&list, 30.0), None);
    }

    #[test]
    fn rejects_tiny_envelopes() {
        assert!(match_intro(&[0.0; 10], &[0.0; 10]).is_none());
        let _ = smooth(&[1.0, 2.0, 3.0]);
    }
}
