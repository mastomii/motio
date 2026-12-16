//! File facts for the UI: codec / HDR / audio descriptions, chapters, and a
//! background worker that decodes one thumbnail frame per recent file (for the
//! home screen) with the bundled FFmpeg, in software, off the render thread.

use std::ffi::CStr;
use std::thread;

use crossbeam_channel::{unbounded, Receiver, Sender};
use ffmpeg_next as ff;
use ff::ffi;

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

/// Open `path`, read its facts and decode one frame near `at` seconds
/// (or 15% in, past most intros, when `at` is 0).
pub fn probe(path: &str, at: f64) -> Option<Probe> {
    let mut input = ff::format::input(&path).ok()?;
    let (idx, par, width, height, codec, hdr) = {
        let st = input.streams().best(ff::media::Type::Video)?;
        let p = st.parameters();
        let raw = unsafe { p.as_ptr() };
        let (w, h) = unsafe { ((*raw).width as u32, (*raw).height as u32) };
        (st.index(), p, w, h, video_codec(raw), hdr_kind(raw))
    };
    let duration = if input.duration() > 0 { input.duration() as f64 / ffi::AV_TIME_BASE as f64 } else { 0.0 };
    let mut out = Probe { duration, width, height, codec, hdr, thumb: None };
    if width == 0 || height == 0 {
        return Some(out);
    }

    let mut dec = ff::codec::context::Context::from_parameters(par).ok()?;
    unsafe {
        (*dec.as_mut_ptr()).thread_count = 0;
    }
    let mut dec = dec.decoder().video().ok()?;
    let target = if at > 1.0 { at } else { duration * 0.15 };
    if target > 0.5 {
        let ts = (target * ffi::AV_TIME_BASE as f64) as i64;
        let _ = input.seek(ts, ..ts);
    }
    let mut frame = ff::frame::Video::empty();
    let mut got = false;
    let mut n = 0;
    loop {
        let mut pkt = ff::Packet::empty();
        match pkt.read(&mut input) {
            Ok(()) => {}
            Err(ff::Error::Eof) => {
                let _ = dec.send_eof();
                got = dec.receive_frame(&mut frame).is_ok();
                break;
            }
            Err(_) => {
                n += 1;
                if n > 2000 {
                    break;
                }
                continue;
            }
        }
        if pkt.stream() != idx {
            continue;
        }
        n += 1;
        if dec.send_packet(&pkt).is_ok() && dec.receive_frame(&mut frame).is_ok() {
            got = true;
            break;
        }
        if n > 600 {
            break;
        }
    }
    if !got {
        return Some(out);
    }

    out.thumb = to_rgba(&frame, THUMB_W, hdr == Some("HDR10"));
    Some(out)
}

/// Scale a decoded frame to RGBA, `tw` wide (aspect kept, even height).
fn to_rgba(frame: &ff::frame::Video, tw: u32, pq: bool) -> Option<(usize, usize, Vec<u8>)> {
    let (w, h) = (frame.width(), frame.height());
    if w == 0 || h == 0 {
        return None;
    }
    let th = ((tw as f64 * h as f64 / w as f64 / 2.0).round() as u32 * 2).max(2);
    let mut sws = ff::software::scaling::Context::get(frame.format(), w, h, ff::format::Pixel::RGBA, tw, th, ff::software::scaling::Flags::BICUBIC).ok()?;
    let mut rgba = ff::frame::Video::empty();
    sws.run(frame, &mut rgba).ok()?;
    let stride = rgba.stride(0);
    let data = rgba.data(0);
    let mut px = Vec::with_capacity((tw * th * 4) as usize);
    for y in 0..th as usize {
        px.extend_from_slice(&data[y * stride..y * stride + tw as usize * 4]);
    }
    if pq {
        tone_map_pq(&mut px);
    }
    Some((tw as usize, th as usize, px))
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

/// Background prober: send (path, seconds), receive (path, result).
pub struct Prober {
    tx: Sender<(String, f64)>,
    pub rx: Receiver<(String, Option<Probe>)>,
}

impl Prober {
    pub fn new() -> Self {
        let (tx, jobs) = unbounded::<(String, f64)>();
        let (done, rx) = unbounded();
        let _ = thread::Builder::new().name("motio-probe".into()).spawn(move || {
            while let Ok((path, at)) = jobs.recv() {
                let r = probe(&path, at);
                if done.send((path, r)).is_err() {
                    break;
                }
            }
        });
        Self { tx, rx }
    }

    pub fn request(&self, path: &str, at: f64) {
        let _ = self.tx.send((path.to_string(), at));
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
/// only (so a frame costs one keyframe decode). On open it prefetches ~40
/// frames spread over the file; hover requests jump the queue, latest wins.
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
    prefetch: std::collections::VecDeque<f64>,
}

impl PrevFile {
    fn open(gen: u64, path: &str) -> Option<Self> {
        let input = ff::format::input(&path).ok()?;
        let (idx, par, tb, pq) = {
            let st = input.streams().best(ff::media::Type::Video)?;
            let tb = st.time_base();
            let raw = unsafe { st.parameters().as_ptr() };
            (st.index(), st.parameters(), tb.numerator() as f64 / tb.denominator().max(1) as f64, hdr_kind(raw) == Some("HDR10"))
        };
        let duration = if input.duration() > 0 { input.duration() as f64 / ffi::AV_TIME_BASE as f64 } else { 0.0 };
        let mut ctx = ff::codec::context::Context::from_parameters(par).ok()?;
        unsafe {
            let c = ctx.as_mut_ptr();
            (*c).thread_count = 4;
            (*c).skip_frame = ffi::AVDiscard::AVDISCARD_NONKEY; // keyframes only
        }
        let dec = ctx.decoder().video().ok()?;
        let n = 40;
        let prefetch = if duration > 1.0 { (0..n).map(|i| duration * (i as f64 + 0.5) / n as f64).collect() } else { Default::default() };
        Some(Self { gen, input, dec, idx, tb, pq, prefetch })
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
        Some((pts as f64 * self.tb, to_rgba(&frame, 400, self.pq)?))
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
                    jobs.try_recv().ok()
                } else {
                    match jobs.recv() {
                        Ok(m) => Some(m),
                        Err(_) => return,
                    }
                };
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
