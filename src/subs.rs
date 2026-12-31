//! Subtitles: decoding (text, ASS, and bitmap such as PGS/VobSub), the event
//! store the UI reads, external files, and spotting advertisement lines.
//!
//! Embedded tracks are decoded by the demux thread as packets arrive (a 4K
//! remux can be 60 GB). Only explicit sync reads a whole embedded text track,
//! in the same pass as speech analysis. External files are decoded whole.

use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use ffmpeg_next as ff;
use ff::ffi;

pub const LANGUAGES: &[&str] = &[
    "Indonesian", "English", "Arabic", "Chinese", "Dutch", "French", "German", "Hindi", "Italian",
    "Japanese", "Korean", "Malay", "Portuguese", "Russian", "Spanish", "Thai", "Turkish", "Vietnamese",
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Languages {
    pub audio: &'static str,
    pub subtitles: &'static str,
}

impl Default for Languages {
    fn default() -> Self {
        Self { audio: "Automatic", subtitles: "Automatic" }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrackFlags {
    pub language: Option<&'static str>,
    pub forced: bool,
    pub default: bool,
    pub text_sub: bool,
}

impl TrackFlags {
    /// Prefer a full translation for an explicit language. Automatic only
    /// opts in to embedded subtitles marked forced or default.
    fn rank(self, preferred: &str, external: bool) -> Option<u8> {
        match preferred {
            "Off" => None,
            "Forced only" => self.forced.then_some(u8::from(self.default)),
            "Automatic" if self.forced => Some(2),
            "Automatic" if self.default => Some(1),
            "Automatic" => external.then_some(0),
            _ if self.language == Some(preferred) => Some(2 * u8::from(!self.forced) + u8::from(self.default)),
            _ => None,
        }
    }
}

pub fn preferred_track(tracks: &[crate::media::Track], preferred: &str) -> Option<usize> {
    tracks.iter().rev().filter_map(|(i, _, flags)| Some((*i, flags.rank(preferred, false)?)))
        .max_by_key(|(_, score)| *score).map(|(i, _)| i)
}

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
    /// ASS \an7, \an8 and \an9 (often signs or translations above dialogue).
    pub top: bool,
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
    /// Full timeline (external or synced embedded); ignore streamed packets.
    pub complete: bool,
    longest: f64,
}

impl SubStore {
    pub fn replace(&mut self, events: Vec<SubEvent>, label: String, complete: bool) {
        self.longest = events.iter().map(|e| e.end - e.start).filter(|s| s.is_finite()).fold(0.0, f64::max);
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
        if self.complete {
            return;
        }
        if ev.end.is_finite() {
            self.longest = self.longest.max(ev.end - ev.start);
        }
        let first = self.events.partition_point(|e| e.start < ev.start - 0.0005);
        let i = self.events.partition_point(|e| e.start <= ev.start + 0.0005);
        if let Some(old) = self.events[first..i].iter_mut().find(|e| e.text == ev.text && e.top == ev.top) {
            if ev.text.is_empty() && ev.images.is_empty() {
                return;
            }
            let end = old.end;
            *old = ev;
            if old.end.is_infinite() {
                old.end = end;
            }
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

    /// Only evict expired embedded bitmaps. The demuxer can be several
    /// seconds ahead of the clock, especially when a video has no audio.
    pub fn trim_bitmaps(&mut self, playhead: f64, budget: usize) {
        let bytes = |e: &SubEvent| e.images.iter().map(|im| im.rgba.len()).sum::<usize>();
        let mut total: usize = self.events.iter().map(bytes).sum();
        for e in &mut self.events {
            if total <= budget {
                break;
            }
            if !e.images.is_empty() && e.end <= playhead - 10.0 {
                total -= bytes(e);
                // Retain timestamps only. A seek into this cue must reread
                // its packet even if a newer video keyframe is available.
                e.images.clear();
            }
        }
    }

    /// Re-read the start of an evicted cue when seeking into its middle.
    pub fn seek_from(&self, target: f64) -> f64 {
        let i = self.events.partition_point(|e| e.start <= target);
        self.events[..i].last()
            .filter(|e| e.text.is_empty() && e.images.is_empty() && target < e.end.min(e.start + 30.0))
            .map_or(target, |e| (e.start - 0.001).max(0.0))
    }

    /// Discard queued bitmaps from the old timeline after a successful seek.
    pub fn discard_ahead(&mut self, target: f64) {
        let i = self.events.partition_point(|e| e.start <= target + 10.0);
        for e in &mut self.events[i..] {
            e.images.clear();
        }
    }

    /// Events showing at `t`.
    pub fn at(&self, t: f64) -> impl Iterator<Item = &SubEvent> {
        // events rarely last over 10 s; scan back from the first that starts after t
        let i = self.events.partition_point(|e| e.start <= t);
        let lo = self.events[..i].partition_point(|e| e.start < t - self.longest.max(30.0));
        self.events[lo..i].iter().filter(move |e| {
            (!e.images.is_empty() || !e.text.is_empty()) && t < e.end && (e.end.is_finite() || t < e.start + 30.0)
        })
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

pub fn is_text_sub(id: ff::codec::Id) -> bool {
    unsafe {
        let desc = ffi::avcodec_descriptor_get(id.into());
        !desc.is_null() && (*desc).props & ffi::AV_CODEC_PROP_TEXT_SUB as i32 != 0
    }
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
        let mut top = false;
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
                    top |= [r"\an7", r"\an8", r"\an9"].iter().any(|tag| s.contains(tag));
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
            top,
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

pub(crate) fn external_flags(video: &str, sub: &str) -> Option<TrackFlags> {
    use std::path::Path;
    let stem = Path::new(video).file_stem()?.to_str()?.to_lowercase();
    let path = Path::new(sub);
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(ext.as_str(), "srt" | "ass" | "ssa" | "vtt" | "sub") {
        return None;
    }
    let name = path.file_stem()?.to_str()?.to_lowercase();
    let tag = name.strip_prefix(&stem)?;
    let mut flags = TrackFlags::default();
    if tag.is_empty() {
        return Some(flags);
    }
    // Require a separator and recognizable tags. "1" must not claim
    // "10.id.srt", "1.2.srt" or "1 - Episode 2.srt".
    if !tag.starts_with(['.', ' ', '_', '-', '[', '(']) {
        return None;
    }
    let mut has_language = false;
    for part in tag.split(['.', ' ', '_', '-', '[', ']', '(', ')']).filter(|s| !s.is_empty()) {
        match part {
            "forced" => flags.forced = true,
            "default" => flags.default = true,
            "cc" | "sdh" | "full" | "signs" | "songs" => {}
            _ if !has_language && (language_name(part).is_some() ||
                ((2..=3).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_alphabetic()))) => {
                flags.language = language_name(part);
                has_language = true;
            }
            _ if has_language && (part.len() == 2 || part.len() == 4) && part.bytes().all(|b| b.is_ascii_alphabetic()) => {}
            _ => return None,
        }
    }
    Some(flags)
}

pub fn preferred_external(video: &str, files: &[String], preferred: &str) -> Option<String> {
    files.iter().rev().filter_map(|file| {
        let flags = external_flags(video, file)?;
        Some((file, flags.rank(preferred, true)?))
    }).max_by_key(|(_, score)| *score).map(|(file, _)| file.clone())
}

/// Subtitle files next to the video: "Movie.srt", "Movie.id.srt", "Movie.en.forced.ass"…
pub fn find_external(video: &str) -> Vec<String> {
    if video.contains("://") {
        return vec![];
    }
    let dir = std::path::Path::new(video).parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out: Vec<String> = rd
        .flatten()
        .filter(|e| external_flags(video, &e.file_name().to_string_lossy()).is_some() && e.path().is_file())
        .map(|e| e.path().to_string_lossy().into_owned())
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
    let flags = external_flags(video, sub).unwrap_or_default();
    let lang = flags.language.unwrap_or(tag);
    let suffix = if flags.forced { " · Forced" } else if flags.default { " · Default" } else { "" };
    format!("{lang}{suffix} ({ext})")
}

pub fn language_name(code: &str) -> Option<&'static str> {
    let code = code.split(['-', '_']).next()?;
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
        _ => return LANGUAGES.iter().copied().find(|name| name.eq_ignore_ascii_case(code)),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtitle_must_belong_to_the_episode() {
        let video = "Episode 1.mkv";
        for file in ["Episode 1.srt", "episode 1.ID.SRT", "Episode 1 - English.ass", "Episode 1.en-US.forced.vtt"] {
            assert!(external_flags(video, file).is_some(), "{file}");
        }
        for file in ["Episode 10.id.srt", "Episode 11.srt", "Episode 1.2.srt", "Episode 1 - Episode 2.srt", "Episode 1.mp4"] {
            assert!(external_flags(video, file).is_none(), "{file}");
        }
        assert!(external_flags("1.mp4", "10.id.srt").is_none());
    }

    #[test]
    fn language_preference_respects_disposition_and_off() {
        let en = TrackFlags { language: language_name("eng"), forced: true, ..Default::default() };
        let id = TrackFlags { language: language_name("id-ID"), default: true, ..Default::default() };
        let tracks = vec![(2, String::new(), id), (4, String::new(), en), (5, String::new(), TrackFlags { forced: false, ..en })];
        assert_eq!(preferred_track(&tracks, "Automatic"), Some(4));
        assert_eq!(preferred_track(&tracks, "Forced only"), Some(4));
        assert_eq!(preferred_track(&tracks, "Indonesian"), Some(2));
        assert_eq!(preferred_track(&tracks, "English"), Some(5));
        assert_eq!(preferred_track(&tracks, "Off"), None);
        let files = ["film.en.forced.ass".into(), "film.ind.srt".into(), "film.eng.srt".into()];
        assert_eq!(preferred_external("film.mkv", &files, "English"), Some(files[2].clone()));
        assert_eq!(preferred_external("film.mkv", &files, "Indonesian"), Some(files[1].clone()));
        assert_eq!(preferred_external("film.mkv", &files, "Off"), None);
    }

    fn event(start: f64) -> SubEvent {
        SubEvent { id: 0, start, end: start + 3.0, text: String::new(), top: false, images: vec![], canvas: (0, 0), ad: false }
    }

    #[test]
    fn trim_expired_bitmaps_and_decode_again_on_seek() {
        let mut store = SubStore::default();
        let image = SubImage { x: 0, y: 0, w: 1, h: 1, rgba: Arc::new(vec![0; 4]) };
        for t in [0.0, 40.0, 80.0] {
            store.push(SubEvent { images: vec![image.clone()], ..event(t) });
        }
        store.trim_bitmaps(41.0, 8);
        assert_eq!(store.at(1.0).count(), 0);
        assert_eq!(store.events.iter().filter(|e| !e.images.is_empty()).count(), 2);
        assert_eq!(store.at(41.0).count(), 1);
        assert_eq!(store.at(81.0).count(), 1);
        assert_eq!(store.seek_from(1.0), 0.0);
        assert_eq!(store.seek_from(41.0), 41.0);
        store.discard_ahead(1.0);
        assert_eq!(store.at(81.0).count(), 0);
        store.push(SubEvent { images: vec![image], ..event(0.0) });
        assert_eq!(store.at(1.0).count(), 1);
    }

    #[test]
    fn streamed_packets_cannot_restore_old_timing_after_sync() {
        let mut store = SubStore::default();
        let cue = |start| SubEvent { text: "Dialogue".into(), ..event(start) };
        store.replace(vec![cue(10.0)], String::new(), true);
        store.push(cue(1.0));
        assert_eq!(store.at(1.5).count(), 0);
        assert_eq!(store.at(10.5).count(), 1);
        store.clear();
        store.push(cue(1.0));
        assert_eq!(store.at(1.5).count(), 1);
    }

    #[test]
    fn simultaneous_text_survives_seek_and_long_duration() {
        let mut store = SubStore::default();
        for _ in 0..2 {
            store.push(SubEvent { text: "Sign".into(), end: 60.0, top: true, ..event(0.0) });
            store.push(SubEvent { text: "Dialogue".into(), ..event(0.0) });
        }
        assert_eq!(store.at(1.0).count(), 2);
        assert_eq!(store.at(59.0).count(), 1);
        assert_eq!(store.at(60.0).count(), 0);
    }
}
