//! Subtitles: decoding (text, ASS, and bitmap such as PGS/VobSub), the event
//! store the UI reads, external files, and spotting advertisement lines.
//!
//! Embedded tracks are decoded by the demux thread as packets arrive (a 4K
//! remux can be 60 GB; reading it twice is not an option). External files are
//! small and decoded whole, which also makes them syncable (see `sync`).

use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use ffmpeg_next as ff;
use ff::ffi;

/// A decoded bitmap subtitle (RGBA, straight alpha) placed on its canvas.
#[derive(Clone)]
pub struct SubImage {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub rgba: Arc<Vec<u8>>,
}

#[derive(Clone)]
pub struct SubEvent {
    /// Unique, for caching the bitmap's texture.
    pub id: u64,
    pub start: f64,
    /// `f64::INFINITY` until the next event closes it (PGS works that way).
    pub end: f64,
    pub text: String,
    pub images: Vec<SubImage>,
    /// Canvas the images are placed on (0 = the video size).
    pub canvas: (u32, u32),
    /// Looks like an advert / credit line rather than dialogue.
    pub ad: bool,
}

/// Events of the selected track, sorted by start.
#[derive(Default)]
pub struct SubStore {
    pub events: Vec<SubEvent>,
    /// Bumped when the track changes (so the UI drops its textures).
    pub gen: u64,
    /// Where this track came from: an external file, or an embedded stream.
    pub label: String,
    /// The track is complete (external file), so it can be auto-synced.
    pub complete: bool,
}

impl SubStore {
    pub fn replace(&mut self, events: Vec<SubEvent>, label: String, complete: bool) {
        self.events = events;
        self.gen += 1;
        self.label = label;
        self.complete = complete;
    }

    pub fn clear(&mut self) {
        self.replace(vec![], String::new(), false);
    }

    /// Insert a streamed event (dedupes repeats after a seek; closes the
    /// open-ended event before it).
    pub fn push(&mut self, ev: SubEvent) {
        let i = self.events.partition_point(|e| e.start < ev.start - 0.0005);
        if i < self.events.len() && (self.events[i].start - ev.start).abs() < 0.0005 {
            if ev.text.is_empty() && ev.images.is_empty() {
                return;
            }
            self.events[i] = ev;
            return;
        }
        if i > 0 && self.events[i - 1].end.is_infinite() {
            self.events[i - 1].end = ev.start;
        }
        if ev.text.is_empty() && ev.images.is_empty() {
            return; // a "clear" event only ends the previous one
        }
        let mut ev = ev;
        if ev.end.is_infinite() {
            if let Some(next) = self.events.get(i) {
                ev.end = next.start;
            }
        }
        self.events.insert(i, ev);
    }

    /// Events showing at `t`.
    pub fn at(&self, t: f64) -> impl Iterator<Item = &SubEvent> {
        // events rarely last over 10 s; scan back from the first that starts after t
        let i = self.events.partition_point(|e| e.start <= t);
        let lo = self.events[..i].partition_point(|e| e.start < t - 30.0);
        self.events[lo..i].iter().filter(move |e| t < e.end.min(e.start + 30.0))
    }
}

pub type Subs = Arc<Mutex<SubStore>>;

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Advert / credit lines: links, "subtitles by", release groups…
pub fn is_ad(text: &str) -> bool {
    let t = text.to_lowercase();
    const KEYS: &[&str] = &[
        "www.", "http", ".com", ".net", ".org", ".id/", ".tv", "@", "subtitle", "subtitles by", "sub by", "subs by",
        "translated by", "translated to", "translation by", "terjemah", "alih bahasa", "diterjemahkan", "sync by",
        "synced by", "resync", "re-sync", "encoded by", "created and encoded", "ripped by", "opensubtitles", "subscene",
        "yify", "yts", "addic7ed", "podnapisi", "advertise", "support us", "become vip", "donate", "telegram", "whatsapp",
        "instagram", "facebook", "twitter", "follow us", "visit", "download", "torrent", "join us", "iklan",
    ];
    KEYS.iter().any(|k| t.contains(k))
}

/// ASS dialogue payload → plain text: drop the leading fields and override tags.
fn ass_to_text(ass: &str) -> String {
    // "ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text"
    let text = ass.splitn(9, ',').nth(8).unwrap_or(ass);
    let mut out = String::with_capacity(text.len());
    let mut depth = 0;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => depth += 1,
            '}' if depth > 0 => depth -= 1,
            _ if depth > 0 => {}
            '\\' => match chars.peek() {
                Some('N') | Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('h') => {
                    chars.next();
                    out.push(' ');
                }
                _ => out.push('\\'),
            },
            _ => out.push(c),
        }
    }
    // drop simple HTML-ish tags some SRT files carry (<i>, <font …>)
    let mut clean = String::with_capacity(out.len());
    let mut in_tag = false;
    for c in out.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if in_tag => {}
            _ => clean.push(c),
        }
    }
    clean.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

/// A subtitle decoder for one stream.
pub struct SubDecoder {
    dec: ff::decoder::Subtitle,
    canvas: (u32, u32),
}

impl SubDecoder {
    pub fn new(par: ff::codec::Parameters, tb: ff::Rational) -> Result<Self> {
        let mut ctx = ff::codec::context::Context::from_parameters(par)?;
        unsafe {
            (*ctx.as_mut_ptr()).pkt_timebase = tb.into();
        }
        let dec = ctx.decoder().subtitle()?;
        let canvas = unsafe {
            let c = dec.as_ptr();
            ((*c).width.max(0) as u32, (*c).height.max(0) as u32)
        };
        Ok(Self { dec, canvas })
    }

    pub fn flush(&mut self) {
        self.dec.flush();
    }

    /// Decode one packet into an event (or none).
    pub fn decode(&mut self, pkt: &ff::Packet) -> Option<SubEvent> {
        unsafe {
            let mut sub: ffi::AVSubtitle = std::mem::zeroed();
            let mut got = 0;
            let r = ffi::avcodec_decode_subtitle2(self.dec.as_mut_ptr(), &mut sub, &mut got, ff::packet::Ref::as_ptr(pkt));
            if r < 0 || got == 0 {
                return None;
            }
            let ev = self.convert(&sub, pkt);
            ffi::avsubtitle_free(&mut sub);
            ev
        }
    }

    unsafe fn convert(&self, sub: &ffi::AVSubtitle, pkt: &ff::Packet) -> Option<SubEvent> {
        let base = if sub.pts != ffi::AV_NOPTS_VALUE {
            sub.pts as f64 / ffi::AV_TIME_BASE as f64
        } else {
            let c = self.dec.as_ptr();
            let tb = (*c).pkt_timebase;
            pkt.pts()? as f64 * tb.num as f64 / tb.den.max(1) as f64
        };
        let start = base + sub.start_display_time as f64 / 1000.0;
        let end = if sub.end_display_time == 0 || sub.end_display_time == u32::MAX {
            f64::INFINITY
        } else {
            base + sub.end_display_time as f64 / 1000.0
        };
        let mut text = String::new();
        let mut images = vec![];
        for i in 0..sub.num_rects as usize {
            let r = &**sub.rects.add(i);
            match r.type_ {
                ffi::AVSubtitleType::SUBTITLE_BITMAP if r.w > 0 && r.h > 0 && !r.data[0].is_null() => {
                    let (w, h) = (r.w as usize, r.h as usize);
                    let pal = r.data[1] as *const u32;
                    let mut rgba = vec![0u8; w * h * 4];
                    for y in 0..h {
                        let row = r.data[0].add(y * r.linesize[0] as usize);
                        for x in 0..w {
                            let idx = *row.add(x) as usize;
                            let argb = if idx < r.nb_colors as usize && !pal.is_null() { *pal.add(idx) } else { 0 };
                            let o = (y * w + x) * 4;
                            rgba[o] = (argb >> 16) as u8;
                            rgba[o + 1] = (argb >> 8) as u8;
                            rgba[o + 2] = argb as u8;
                            rgba[o + 3] = (argb >> 24) as u8;
                        }
                    }
                    images.push(SubImage { x: r.x, y: r.y, w: w as u32, h: h as u32, rgba: Arc::new(rgba) });
                }
                ffi::AVSubtitleType::SUBTITLE_TEXT if !r.text.is_null() => {
                    let s = std::ffi::CStr::from_ptr(r.text).to_string_lossy();
                    push_line(&mut text, &ass_to_text(&format!(",,,,,,,,{s}")));
                }
                ffi::AVSubtitleType::SUBTITLE_ASS if !r.ass.is_null() => {
                    let s = std::ffi::CStr::from_ptr(r.ass).to_string_lossy();
                    push_line(&mut text, &ass_to_text(&s));
                }
                _ => {}
            }
        }
        let ad = !text.is_empty() && is_ad(&text);
        Some(SubEvent {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            start,
            end,
            text,
            images,
            canvas: self.canvas,
            ad,
        })
    }
}

fn push_line(out: &mut String, s: &str) {
    if s.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(s);
}

/// Subtitle files next to the video: "Movie.srt", "Movie.id.srt", "Movie.en.forced.ass"…
pub fn find_external(video: &str) -> Vec<String> {
    let p = std::path::Path::new(video);
    let (Some(dir), Some(stem)) = (p.parent(), p.file_stem().map(|s| s.to_string_lossy().to_lowercase())) else { return vec![] };
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out: Vec<String> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|f| {
            let ext = f.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            let name = f.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            matches!(ext.as_str(), "srt" | "ass" | "ssa" | "vtt" | "sub") && name.starts_with(&stem)
        })
        .map(|f| f.to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

/// "Movie.id.srt" → "Indonesian (srt)"; otherwise the file name.
pub fn external_label(video: &str, sub: &str) -> String {
    let vstem = std::path::Path::new(video).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let p = std::path::Path::new(sub);
    let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let tag = stem.strip_prefix(&vstem).unwrap_or("").trim_matches(|c| c == '.' || c == ' ' || c == '_' || c == '-');
    if tag.is_empty() {
        return format!("External ({ext})");
    }
    let lang = tag.split('.').next().unwrap_or(tag);
    format!("{} ({ext})", language_name(lang).map(str::to_string).unwrap_or_else(|| tag.to_string()))
}

pub fn language_name(code: &str) -> Option<&'static str> {
    Some(match code.to_lowercase().as_str() {
        "id" | "ind" | "indonesian" => "Indonesian",
        "en" | "eng" | "english" => "English",
        "es" | "spa" => "Spanish",
        "fr" | "fre" | "fra" => "French",
        "de" | "ger" | "deu" => "German",
        "it" | "ita" => "Italian",
        "pt" | "por" => "Portuguese",
        "ja" | "jpn" => "Japanese",
        "ko" | "kor" => "Korean",
        "zh" | "chi" | "zho" => "Chinese",
        "ms" | "may" | "msa" => "Malay",
        "ar" | "ara" => "Arabic",
        "ru" | "rus" => "Russian",
        "nl" | "dut" | "nld" => "Dutch",
        "th" | "tha" => "Thai",
        "vi" | "vie" => "Vietnamese",
        "hi" | "hin" => "Hindi",
        "tr" | "tur" => "Turkish",
        _ => return None,
    })
}

/// Decode a whole subtitle file.
pub fn load_file(path: &str) -> Result<Vec<SubEvent>> {
    let mut input = ff::format::input(&path)?;
    let (idx, par, tb) = {
        let st = input.streams().best(ff::media::Type::Subtitle).ok_or_else(|| anyhow!("no subtitles in {path}"))?;
        (st.index(), st.parameters(), st.time_base())
    };
    let mut dec = SubDecoder::new(par, tb)?;
    let mut store = SubStore::default();
    for (st, pkt) in input.packets() {
        if st.index() == idx {
            if let Some(ev) = dec.decode(&pkt) {
                store.push(ev);
            }
        }
    }
    Ok(store.events)
}
