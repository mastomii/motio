//! File facts for the UI: codec / HDR / audio descriptions, chapters, and a
//! background worker that decodes one thumbnail frame per recent file (for the
//! home screen) with the bundled FFmpeg, in software, off the render thread.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Weak};
use std::thread;

use crossbeam_channel::{unbounded, Receiver, Sender};
use ffmpeg_next as ff;
use ff::ffi;
use crate::geometry::Geometry;

/// "HEVC", "H.264", "E-AC-3" … from an FFmpeg codec id.
pub fn codec_name(id: ffi::AVCodecID) -> String {
    let raw = unsafe { CStr::from_ptr(ffi::avcodec_get_name(id)) }.to_string_lossy().into_owned();
    match raw.as_str() {
        "hevc" => "HEVC".into(),
        "h264" => "H.264".into(),
        "av1" => "AV1".into(),
        "vp9" => "VP9".into(),
        "vp8" => "VP8".into(),
        "mpeg2video" => "MPEG-2".into(),
        "mpeg4" => "MPEG-4".into(),
        "prores" => "ProRes".into(),
        "eac3" => "E-AC-3".into(),
        "ac3" => "AC-3".into(),
        "aac" => "AAC".into(),
        "dts" => "DTS".into(),
        "truehd" => "TrueHD".into(),
        "flac" => "FLAC".into(),
        "opus" => "Opus".into(),
        "vorbis" => "Vorbis".into(),
        "mp3" => "MP3".into(),
        s if s.starts_with("pcm_") => "PCM".into(),
        s => s.to_uppercase(),
    }
}

/// Video codec with profile, e.g. "HEVC Main 10".
pub fn video_codec(par: *const ffi::AVCodecParameters) -> String {
    unsafe {
        let name = codec_name((*par).codec_id);
        let prof = ffi::avcodec_profile_name((*par).codec_id, (*par).profile);
        if prof.is_null() {
            name
        } else {
            format!("{name} {}", CStr::from_ptr(prof).to_string_lossy())
        }
    }
}

/// "HDR10" (PQ) or "HLG" for HDR transfer functions.
pub fn hdr_kind(par: *const ffi::AVCodecParameters) -> Option<&'static str> {
    use ffi::AVColorTransferCharacteristic as T;
    match unsafe { (*par).color_trc } {
        T::AVCOL_TRC_SMPTE2084 => Some("HDR10"),
        T::AVCOL_TRC_ARIB_STD_B67 => Some("HLG"),
        _ => None,
    }
}

/// "E-AC-3 5.1 · 48 kHz".
pub fn audio_desc(par: *const ffi::AVCodecParameters) -> String {
    unsafe {
        let ch = match (*par).ch_layout.nb_channels {
            1 => "mono".to_string(),
            2 => "stereo".to_string(),
            6 => "5.1".to_string(),
            8 => "7.1".to_string(),
            n => format!("{n} ch"),
        };
        let rate = (*par).sample_rate as f64 / 1000.0;
        format!("{} {ch} · {} kHz", codec_name((*par).codec_id), if rate.fract() == 0.0 { format!("{rate:.0}") } else { format!("{rate:.1}") })
    }
}

/// "2160p", "1080p" … by height (with a little slack for cropped encodes).
pub fn res_label(w: u32, h: u32) -> String {
    let h = h.max(w * 9 / 21); // cinemascope crops count by width
    match h {
        2000.. => "2160p".into(),
        1350..=1999 => "1440p".into(),
        1000..=1349 => "1080p".into(),
        680..=999 => "720p".into(),
        _ => format!("{h}p"),
    }
}

/// Chapter starts (seconds) and titles.
pub fn chapters(input: &ff::format::context::Input) -> Vec<(f64, String)> {
    let mut v: Vec<(f64, String)> = input
        .chapters()
        .map(|c| {
            let tb = c.time_base();
            let t = c.start() as f64 * tb.numerator() as f64 / tb.denominator().max(1) as f64;
            let title = c.metadata().get("title").map(str::to_string).unwrap_or_default();
            (t.max(0.0), title)
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (i, c) in v.iter_mut().enumerate() {
        if c.1.trim().is_empty() {
            c.1 = format!("Chapter {}", i + 1);
        }
    }
    v
}

/// What the home screen shows about a file.
#[derive(Clone, Debug)]
pub struct Probe {
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    pub codec: String,
    pub hdr: Option<&'static str>,
    /// RGBA thumbnail (width, height, pixels).
    pub thumb: Option<(usize, usize, Vec<u8>)>,
}

impl Probe {
    /// "2160p HDR10 · HEVC".
    pub fn format(&self) -> String {
        let mut s = res_label(self.width, self.height);
        if let Some(h) = self.hdr {
            s += " ";
            s += h;
        }
        let codec = self.codec.split(' ').next().unwrap_or("");
        if !codec.is_empty() {
            s += " · ";
            s += codec;
        }
        s
    }
}

pub const THUMB_W: u32 = 480;

/// Open `path`, read its facts and decode a frame near `at` seconds.
/// Without a resume time, skip fades and title cards when possible.
pub fn probe(path: &str, at: f64) -> Option<Probe> {
    probe_frame(ff::format::input(&path).ok()?, at, THUMB_W)
}

pub(crate) fn probe_frame(mut input: ff::format::context::Input, at: f64, edge: u32) -> Option<Probe> {
    let (idx, par, width, height, codec, hdr, geometry) = {
        let st = input.streams().best(ff::media::Type::Video)?;
        let p = st.parameters();
        let raw = unsafe { p.as_ptr() };
        let (w, h) = unsafe { ((*raw).width as u32, (*raw).height as u32) };
        (st.index(), p, w, h, video_codec(raw), hdr_kind(raw), Geometry::from_stream(&st))
    };
    let duration = if input.duration() > 0 { input.duration() as f64 / ffi::AV_TIME_BASE as f64 } else { 0.0 };
    let mut out = Probe { duration, width, height, codec, hdr, thumb: None };
    if width == 0 || height == 0 {
        return Some(out);
    }

    let mut dec = ff::codec::context::Context::from_parameters(par).ok()?;
    unsafe {
        // Avoid buffering a frame per CPU core to extract a single still.
        (*dec.as_mut_ptr()).thread_count = 2;
    }
    let mut dec = dec.decoder().video().ok()?;
    let first = if at > 1.0 { at } else { duration * 0.15 };
    let attempts = if at <= 1.0 && duration > 5.0 { 3 } else { 1 };
    let mut best = -1.0;
    for (i, target) in [first, duration * 0.33, duration * 0.54].into_iter().take(attempts).enumerate() {
        if target > 0.5 {
            let ts = (target * ffi::AV_TIME_BASE as f64) as i64;
            if input.seek(ts, ..ts).is_err() && i > 0 { break; }
            dec.flush();
        }
        let Some(frame) = first_frame(&mut input, &mut dec, idx) else { continue };
        let Some(still) = to_rgba(&frame, edge, hdr == Some("HDR10"), geometry) else { continue };
        let score = if attempts > 1 { frame_score(&still.2) } else { 0.0 };
        if score > best {
            out.thumb = Some(still);
            best = score;
        }
        // A well-exposed, detailed first frame costs only one seek.
        if best >= 42.0 { break; }
    }
    Some(out)
}

fn first_frame(input: &mut ff::format::context::Input, dec: &mut ff::decoder::Video, idx: usize) -> Option<ff::frame::Video> {
    let mut frame = ff::frame::Video::empty();
    for _ in 0..2000 {
        let mut pkt = ff::Packet::empty();
        match pkt.read(input) {
            Ok(()) if pkt.stream() == idx => {
                if dec.send_packet(&pkt).is_ok() && dec.receive_frame(&mut frame).is_ok() {
                    return Some(frame);
                }
            }
            Err(ff::Error::Eof) => {
                let _ = dec.send_eof();
                return dec.receive_frame(&mut frame).ok().map(|_| frame);
            }
            _ => {}
        }
    }
    None
}

// Reward luma contrast and local detail, discounting black or blown-out
// areas. Sampling a few thousand pixels also bounds work on wide backdrops.
fn frame_score(rgba: &[u8]) -> f32 {
    let mut sum = 0.0;
    let mut squares = 0.0;
    let mut usable = 0.0;
    let mut edges = 0.0;
    let mut n = 0.0;
    let luma = |p: &[u8]| (p[0] as f32 + 2.0 * p[1] as f32 + p[2] as f32) * 0.25;
    for p in rgba.chunks_exact(8).step_by((rgba.len() / 32768).max(1)) {
        let y = luma(p);
        sum += y;
        squares += y * y;
        edges += (y - luma(&p[4..])).abs();
        if (16.0..240.0).contains(&y) { usable += 1.0; }
        n += 1.0;
    }
    if n == 0.0 { return 0.0; }
    let variance = squares / n - (sum / n).powi(2);
    (variance.max(0.0).sqrt() + edges / n) * (usable / n)
}

/// Scale to square pixels, keeping the long edge bounded for portrait sources.
pub(crate) fn to_rgba(frame: &ff::frame::Video, edge: u32, pq: bool, geometry: Geometry) -> Option<(usize, usize, Vec<u8>)> {
    let (w, h) = (frame.width(), frame.height());
    if w == 0 || h == 0 {
        return None;
    }
    let (tw, th) = geometry.output_size((edge, edge));
    let mut sws = ff::software::scaling::Context::get(frame.format(), w, h, ff::format::Pixel::RGBA, tw, th, ff::software::scaling::Flags::BICUBIC).ok()?;
    let mut rgba = ff::frame::Video::empty();
    sws.run(frame, &mut rgba).ok()?;
    let stride = rgba.stride(0);
    let data = rgba.data(0);
    let mut px = Vec::with_capacity((tw * th * 4) as usize);
    let (ow, oh) = geometry.orient((tw, th));
    if geometry.turns == 0 {
        for y in 0..th as usize {
            px.extend_from_slice(&data[y * stride..y * stride + tw as usize * 4]);
        }
    } else {
        let sample = geometry.sampler((tw, th), (ow, oh));
        for y in 0..oh {
            for x in 0..ow {
                let (sx, sy) = sample(x, y);
                let i = sy * stride + sx * 4;
                px.extend_from_slice(&data[i..i + 4]);
            }
        }
    }
    if pq {
        tone_map_pq(&mut px);
    }
    Some((ow as usize, oh as usize, px))
}

/// Crude PQ → SDR for thumbnails (the player itself tone-maps with libplacebo):
/// PQ EOTF, Reinhard-style roll-off around 203 nit white, gamma 2.2, and a
/// small saturation lift for the BT.2020 primaries shown as BT.709.
fn tone_map_pq(px: &mut [u8]) {
    let mut lut = [0u8; 256];
    for (i, o) in lut.iter_mut().enumerate() {
        let e = (i as f64 / 255.0).powf(1.0 / 78.84375);
        let l = ((e - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * e)).powf(1.0 / 0.1593017578125) * 10000.0;
        let x = l / 203.0;
        let tm = x * (1.0 + x / 9.0) / (1.0 + x);
        *o = (tm.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
    }
    for p in px.chunks_exact_mut(4) {
        let (r, g, b) = (lut[p[0] as usize] as f32, lut[p[1] as usize] as f32, lut[p[2] as usize] as f32);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let sat = |c: f32| (y + (c - y) * 1.25).clamp(0.0, 255.0) as u8;
        p[0] = sat(r);
        p[1] = sat(g);
        p[2] = sat(b);
    }
}

/// Files discovered while browsing can include images and media playlists.
/// Do not follow network links while loading their metadata or thumbnails.
pub(crate) fn local_input(path: &str) -> Option<ff::format::context::Input> {
    if path.contains("://") || path.contains('\0') {
        return None;
    }
    let mut opts = ff::Dictionary::new();
    opts.set("protocol_whitelist", "file");
    opts.set("analyzeduration", "500000");
    opts.set("probesize", "262144");
    ff::format::input_with_dictionary(path, opts).ok()
}

fn playlist_duration(path: &str) -> f64 {
    let Some(input) = local_input(path) else { return 0.0 };
    input.duration().max(0) as f64 / ffi::AV_TIME_BASE as f64
}

enum ProbeJob {
    Thumbnail(String, f64),
    Duration(String, Weak<Vec<String>>),
}

/// One background worker for Home thumbnails and visible playlist rows.
pub struct Prober {
    tx: Sender<ProbeJob>,
    pub rx: Receiver<(String, Option<Probe>)>,
    duration_rx: Receiver<(Weak<Vec<String>>, String, f64)>,
    playlist: Weak<Vec<String>>,
    pub durations: Arc<HashMap<String, f64>>,
}

impl Prober {
    pub fn new() -> Self {
        let (tx, jobs) = unbounded();
        let (done, rx) = unbounded();
        let (timings, duration_rx) = unbounded();
        let _ = thread::Builder::new().name("motio-probe".into()).spawn(move || {
            while let Ok(job) = jobs.recv() {
                match job {
                    ProbeJob::Thumbnail(path, at) => {
                        let r = probe(&path, at);
                        if done.send((path, r)).is_err() {
                            break;
                        }
                    }
                    ProbeJob::Duration(path, list) => {
                        if list.strong_count() == 0 {
                            continue;
                        }
                        let seconds = playlist_duration(&path);
                        if timings.send((list, path, seconds)).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Self { tx, rx, duration_rx, playlist: Weak::new(), durations: Arc::default() }
    }

    pub fn request(&self, path: &str, at: f64) {
        let _ = self.tx.send(ProbeJob::Thumbnail(path.to_string(), at));
    }

    pub fn update_durations(&mut self, files: &Arc<Vec<String>>) {
        let current = Arc::downgrade(files);
        if !self.playlist.ptr_eq(&current) {
            self.playlist = current;
            self.durations = Arc::default();
        }
        while let Ok((list, path, seconds)) = self.duration_rx.try_recv() {
            if self.playlist.ptr_eq(&list) {
                Arc::make_mut(&mut self.durations).insert(path, seconds);
            }
        }
    }

    pub fn request_duration(&mut self, path: String) {
        // Missing rows are requested again on redraw if the queue is full.
        if self.durations.contains_key(&path) || self.tx.len() >= 32 {
            return;
        }
        // A zero marks pending or unavailable, so neither is resubmitted.
        Arc::make_mut(&mut self.durations).insert(path.clone(), 0.0);
        if !path.contains("://") {
            let _ = self.tx.send(ProbeJob::Duration(path, self.playlist.clone()));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn quality_uses_a_single_middle_dot() {
        let sample = super::Probe { duration: 0.0, width: 1920, height: 1080, codec: "HEVC".into(), hdr: Some("HDR10"), thumb: None };
        assert_eq!(sample.format(), "1080p HDR10 · HEVC");
    }

    use super::*;

    #[test]
    fn thumbnail_prefers_detail_to_fades_or_title_cards() {
        let detailed = [60, 85, 95, 255, 85, 100, 120, 255, 190, 160, 150, 255, 185, 185, 185, 255];
        let score = frame_score(&detailed);
        assert!(score > 42.0);
        assert!(score > frame_score(&[0; 64]));
        assert!(score > frame_score(&[255; 64]));
        assert!(score > frame_score(&[128; 64]));
        assert!(score > frame_score(&[0, 0, 0, 255, 255, 255, 255, 255]));
    }

    #[test]
    fn playlist_reads_duration_without_home_thumbnail() {
        ff::init().unwrap();
        let demo = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/demo.mp4");
        assert!(playlist_duration(demo) > 0.0);
        assert_eq!(playlist_duration("https://example.invalid/video"), 0.0);
        assert_eq!(playlist_duration("missing-file-for-duration-test.mp4"), 0.0);
    }
}

// ---------------------------------------------------------------- seek previews

enum PrevMsg {
    Open(u64, String),
    Want(u64, f64),
    Close,
}

/// A decoded seek preview: (file generation, time, width, height, RGBA).
pub type Preview = (u64, f64, usize, usize, Vec<u8>);

/// Seek-bar previews for the open file, decoded on the CPU from keyframes
/// only. Prefetch a few pictures between hover requests, latest hover wins.
pub struct Previewer {
    tx: Sender<PrevMsg>,
    pub rx: Receiver<Preview>,
    pub generation: u64,
}

struct PrevFile {
    gen: u64,
    input: ff::format::context::Input,
    dec: ff::decoder::Video,
    idx: usize,
    tb: f64,
    pq: bool,
    geometry: Geometry,
    prefetch: std::collections::VecDeque<f64>,
}

impl PrevFile {
    fn open(gen: u64, path: &str) -> Option<Self> {
        let input = ff::format::input(&path).ok()?;
        let (idx, par, tb, pq, geometry) = {
            let st = input.streams().best(ff::media::Type::Video)?;
            let tb = st.time_base();
            let raw = unsafe { st.parameters().as_ptr() };
            (st.index(), st.parameters(), tb.numerator() as f64 / tb.denominator().max(1) as f64, hdr_kind(raw) == Some("HDR10"), Geometry::from_stream(&st))
        };
        let duration = if input.duration() > 0 { input.duration() as f64 / ffi::AV_TIME_BASE as f64 } else { 0.0 };
        let mut ctx = ff::codec::context::Context::from_parameters(par).ok()?;
        unsafe {
            let c = ctx.as_mut_ptr();
            (*c).thread_count = 4;
            (*c).skip_frame = ffi::AVDiscard::AVDISCARD_NONKEY; // keyframes only
        }
        let dec = ctx.decoder().video().ok()?;
        let n = (duration / 30.0).ceil().clamp(1.0, 20.0) as usize;
        let prefetch = if duration > 1.0 { (0..n).map(|i| duration * (i as f64 + 0.5) / n as f64).collect() } else { Default::default() };
        Some(Self { gen, input, dec, idx, tb, pq, geometry, prefetch })
    }

    /// The keyframe at or before `t`, as (its time, RGBA).
    fn frame_at(&mut self, t: f64) -> Option<(f64, (usize, usize, Vec<u8>))> {
        let ts = (t.max(0.0) * ffi::AV_TIME_BASE as f64) as i64;
        self.input.seek(ts, ..ts).ok()?;
        self.dec.flush();
        let mut frame = ff::frame::Video::empty();
        for _ in 0..2000 {
            let mut pkt = ff::Packet::empty();
            match pkt.read(&mut self.input) {
                Ok(()) => {}
                Err(ff::Error::Eof) => {
                    let _ = self.dec.send_eof();
                    if self.dec.receive_frame(&mut frame).is_ok() {
                        break;
                    }
                    return None;
                }
                Err(_) => continue,
            }
            if pkt.stream() != self.idx {
                continue;
            }
            if self.dec.send_packet(&pkt).is_ok() && self.dec.receive_frame(&mut frame).is_ok() {
                break;
            }
        }
        let pts = frame.timestamp().or(frame.pts())?;
        Some((pts as f64 * self.tb, to_rgba(&frame, 400, self.pq, self.geometry)?))
    }
}

impl Previewer {
    pub fn new() -> Self {
        let (tx, jobs) = unbounded::<PrevMsg>();
        let (done, rx) = unbounded::<Preview>();
        let _ = thread::Builder::new().name("motio-preview".into()).spawn(move || {
            let mut file: Option<PrevFile> = None;
            loop {
                // wait for work, then take everything queued: the newest
                // request wins, an Open/Close resets
                let first = if file.as_ref().is_some_and(|f| !f.prefetch.is_empty()) {
                    // Pace speculative reads, wake immediately for a real request.
                    match jobs.recv_timeout(std::time::Duration::from_millis(120)) {
                        Ok(m) => Some(m),
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => None,
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
                    }
                } else {
                    match jobs.recv() {
                        Ok(m) => Some(m),
                        Err(_) => return,
                    }
                };
                let prefetch_due = first.is_none();
                let mut want = None;
                for m in first.into_iter().chain(std::iter::from_fn(|| jobs.try_recv().ok())) {
                    match m {
                        PrevMsg::Open(gen, path) => {
                            file = PrevFile::open(gen, &path);
                            want = None;
                        }
                        PrevMsg::Want(gen, t) => {
                            if file.as_ref().is_some_and(|f| f.gen == gen) {
                                want = Some(t);
                            }
                        }
                        PrevMsg::Close => {
                            file = None;
                            want = None;
                        }
                    }
                }
                let Some(f) = file.as_mut() else { continue };
                if !prefetch_due && want.is_none() {
                    continue;
                }
                let t = match want.or_else(|| f.prefetch.pop_front()) {
                    Some(t) => t,
                    None => continue,
                };
                if let Some((at, (w, h, px))) = f.frame_at(t) {
                    if done.send((f.gen, at, w, h, px)).is_err() {
                        return;
                    }
                }
            }
        });
        Self { tx, rx, generation: 0 }
    }

    /// Start previews for a newly opened file (local files only).
    pub fn open(&mut self, path: &str) {
        self.generation += 1;
        let msg = if path.contains("://") { PrevMsg::Close } else { PrevMsg::Open(self.generation, path.to_string()) };
        let _ = self.tx.send(msg);
    }

    pub fn close(&mut self) {
        self.generation += 1;
        let _ = self.tx.send(PrevMsg::Close);
    }

    pub fn want(&self, t: f64) {
        let _ = self.tx.send(PrevMsg::Want(self.generation, t));
    }
}
