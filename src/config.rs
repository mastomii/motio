//! Settings that survive a restart, as plain `key=value` lines.
//! Portable mode: if `motio.ini` sits next to motio.exe it is used; otherwise
//! `%APPDATA%\Motio\motio.ini`.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::dsp::DspParams;
use crate::library::{Kind, Source};
use crate::media::{FrucQuality, NATURAL};
use crate::ui::{DOWNSCALERS, UPSCALERS};

pub struct Config {
    pub volume: f32,
    pub muted: bool,
    /// Empty follows the system default. Otherwise the stable CPAL endpoint ID.
    pub output_device: String,
    pub audio_delay_ms: i32,
    pub interpolate: bool,
    pub enhance: bool,
    pub ambient: bool,
    /// None = follow the display refresh rate.
    pub fps: Option<u32>,
    pub quality: FrucQuality,
    pub deinterlace: Option<bool>,
    pub upscaler: &'static str,
    pub downscaler: &'static str,
    pub deband: u8,
    pub sharpen: u8,
    /// brightness, contrast, saturation, gamma, hue (degrees)
    pub picture: [f32; 5],
    /// User-created bookmarks by local file, sorted in milliseconds.
    pub bookmarks: HashMap<String, Vec<u64>>,
    pub sources: Vec<Source>,
    pub watchlist: std::sync::Arc<std::collections::BTreeSet<String>>,
    pub source_index: usize,
    pub recent: Vec<String>,
    /// Per file: (last opened, unix seconds; resume position, seconds).
    pub history: HashMap<String, (u64, f64)>,
    pub dsp: DspParams,
    /// Play the next file in the folder when one ends.
    pub autoplay: bool,
    pub distraction_free: bool,
    /// Keep the window at the video's aspect ratio while resizing.
    pub lock_aspect: bool,
    pub auto_crop: bool,
    /// Subtitle size, relative (1 = default).
    pub sub_style: crate::ui::SubStyle,
    pub languages: crate::subs::Languages,
    pub series: crate::prefs::Profiles,
    /// Hide advert / credit lines in subtitles.
    pub hide_ads: bool,
    /// Window height in physical pixels, 0 = the video's native size.
    pub window_height: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            volume: 1.0,
            muted: false,
            output_device: String::new(),
            audio_delay_ms: 0,
            interpolate: true,
            enhance: true,
            ambient: false,
            fps: None,
            quality: FrucQuality::Auto,
            deinterlace: None,
            upscaler: "ewa_lanczos",
            downscaler: "mitchell",
            deband: NATURAL.deband,
            sharpen: NATURAL.sharpen,
            picture: NATURAL.color,
            sources: vec![],
            watchlist: Default::default(),
            source_index: 0,
            recent: vec![],
            history: HashMap::new(),
            bookmarks: HashMap::new(),
            dsp: DspParams::default(),
            autoplay: true,
            distraction_free: false,
            lock_aspect: true,
            auto_crop: false,
            sub_style: crate::ui::SubStyle::default(),
            languages: crate::subs::Languages::default(),
            series: Default::default(),
            hide_ads: true,
            window_height: 0,
        }
    }
}

fn path() -> Option<PathBuf> {
    if let Some(p) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("motio.ini"))) {
        if p.exists() {
            return Some(p);
        }
    }
    std::env::var_os("APPDATA").map(|d| PathBuf::from(d).join("Motio").join("motio.ini"))
}

fn quality_name(q: FrucQuality) -> &'static str {
    match q {
        FrucQuality::Auto => "auto",
        FrucQuality::Fast => "fast",
        FrucQuality::Balanced => "balanced",
        FrucQuality::Best => "best",
    }
}

fn known(list: &[(&'static str, &'static str)], v: &str) -> Option<&'static str> {
    list.iter().find(|(k, _)| *k == v).map(|(k, _)| *k)
}

/// Keep the ten visible titles plus unfinished local videos. Avoid retaining
/// remote URLs after they leave Recent files.
pub fn prune_history(recent: &[String], history: &mut HashMap<String, (u64, f64)>) {
    const LIMIT: usize = 100;
    history.retain(|p, (_, pos)| recent.contains(p) || (*pos > 0.0 && !p.contains("://")));
    if history.len() > LIMIT {
        let mut older: Vec<_> = history.iter().filter(|(p, _)| !recent.contains(p)).map(|(p, (t, _))| (*t, p.clone())).collect();
        older.sort_unstable();
        for (_, p) in older.into_iter().take(history.len() - LIMIT) {
            history.remove(&p);
        }
    }
}

impl Config {
    pub fn load() -> Self {
        path().and_then(|p| std::fs::read_to_string(p).ok()).map(|text| Self::parse(&text)).unwrap_or_default()
    }

    fn parse(text: &str) -> Self {
        let mut c = Config::default();
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let v = v.trim();
            match k.trim() {
                "volume" => c.volume = v.parse::<f32>().unwrap_or(1.0).clamp(0.0, 2.0),
                "eq" => {
                    for (i, g) in v.split(',').take(10).enumerate() {
                        c.dsp.eq[i] = g.trim().parse::<f32>().unwrap_or(0.0).clamp(-12.0, 12.0);
                    }
                }
                "bass" => c.dsp.bass = v.parse::<f32>().unwrap_or(0.0).clamp(0.0, 12.0),
                "dialogue" => c.dsp.dialogue = v.parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0),
                "surround" => c.dsp.surround = v.parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0),
                "night" => c.dsp.night = v == "true",
                "leveler" => c.dsp.leveler = v == "true",
                "series" => {
                    if let Ok((key, profile)) = serde_json::from_str(v) {
                        c.series.insert(key, profile);
                    }
                }
                "autoplay" => c.autoplay = v != "false",
                "distraction_free" => c.distraction_free = v == "true",
                "lock_aspect" => c.lock_aspect = v != "false",
                "auto_crop" => c.auto_crop = v == "true",
                "sub_size" => c.sub_style.size = v.parse::<f32>().unwrap_or(1.0).clamp(0.5, 2.5),
                "sub_pos" => c.sub_style.pos = v.parse::<f32>().unwrap_or(0.05).clamp(0.0, 0.45),
                "sub_font" if crate::ui::SUB_FONTS.iter().any(|f| f.0 == v) => c.sub_style.font = v.to_string(),
                "sub_color" => c.sub_style.color = v.parse::<u8>().unwrap_or(0).min(crate::ui::SUB_COLORS.len() as u8 - 1),
                "sub_box" => c.sub_style.boxed = v == "true",
                "audio_language" => c.languages.audio = crate::subs::language_name(v).unwrap_or("Automatic"),
                "subtitle_language" => {
                    c.languages.subtitles = match v {
                        "Off" => "Off",
                        "Forced only" => "Forced only",
                        _ => crate::subs::language_name(v).unwrap_or("Automatic"),
                    };
                }
                "hide_ads" => c.hide_ads = v != "false",
                "window_height" => {
                    let h = v.parse::<u32>().unwrap_or(0);
                    c.window_height = if matches!(h, 720 | 1080 | 1440 | 2160) { h } else { 0 };
                }
                "muted" => c.muted = v == "true",
                "output_device" => c.output_device = v.to_owned(),
                "audio_delay_ms" => c.audio_delay_ms = v.parse::<i32>().unwrap_or(0).clamp(-2000, 2000),
                "interpolate" => c.interpolate = v != "false",
                "enhance" => c.enhance = v != "false",
                "ambient" => c.ambient = v == "true",
                "fps" => c.fps = v.parse().ok().filter(|&f: &u32| (24..=360).contains(&f)),
                "deinterlace" => c.deinterlace = v.parse().ok(),
                "quality" => {
                    c.quality = match v {
                        "fast" => FrucQuality::Fast,
                        "balanced" => FrucQuality::Balanced,
                        "best" => FrucQuality::Best,
                        _ => FrucQuality::Auto,
                    }
                }
                "upscaler" => c.upscaler = known(UPSCALERS, v).unwrap_or(c.upscaler),
                "downscaler" => c.downscaler = known(DOWNSCALERS, v).unwrap_or(c.downscaler),
                "deband" => c.deband = v.parse::<u8>().unwrap_or(c.deband).min(3),
                "sharpen" => c.sharpen = v.parse::<u8>().unwrap_or(c.sharpen).min(3),
                "picture" => {
                    let x: Vec<f32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                    if x.len() == 5 && x.iter().all(|f| f.is_finite()) {
                        c.picture = [x[0].clamp(-0.5, 0.5), x[1].clamp(0.5, 1.5), x[2].clamp(0.0, 2.0), x[3].clamp(0.5, 2.0), x[4].clamp(-180.0, 180.0)];
                    }
                }
                "bookmark" => {
                    if let Some((t, file)) = v.split_once('|') {
                        if let Ok(ms) = t.parse() {
                            if !file.is_empty() && !file.contains("://") {
                                c.bookmarks.entry(file.to_string()).or_default().push(ms);
                            }
                        }
                    }
                }
                "watchlist" if !v.is_empty() && !v.contains("://") => {
                    std::sync::Arc::make_mut(&mut c.watchlist).insert(v.to_owned());
                }
                "library" => {
                    // A mapped drive may be temporarily offline. Don't probe it on startup.
                    let mut fields = v.splitn(3, '|');
                    let kind = match fields.next() {
                        Some("movies") => Kind::Movies,
                        Some("shows") => Kind::Shows,
                        _ => continue,
                    };
                    let (Some(name), Some(path)) = (fields.next(), fields.next()) else { continue };
                    if name.trim().is_empty() || path.is_empty() || path.contains("://") {
                        continue;
                    }
                    let path = crate::playlist::normalize(path);
                    if !c.sources.iter().any(|s| s.path.eq_ignore_ascii_case(&path)) {
                        c.sources.push(Source { kind, name: name.into(), path });
                    }
                }
                "library_index" => c.source_index = v.parse().unwrap_or(0),
                "recent" if !v.is_empty() => c.recent.push(v.to_string()),
                "history" => {
                    let mut it = v.splitn(3, '|');
                    if let (Some(t), Some(pos), Some(path)) = (it.next(), it.next(), it.next()) {
                        if let (Ok(t), Ok(pos)) = (t.parse(), pos.parse()) {
                            c.history.insert(path.to_string(), (t, pos));
                        }
                    }
                }
                _ => {}
            }
        }
        for times in c.bookmarks.values_mut() {
            times.sort_unstable();
            times.dedup();
        }
        c.recent.truncate(10);
        c.source_index = c.source_index.min(c.sources.len().saturating_sub(1));
        prune_history(&c.recent, &mut c.history);
        c
    }

    pub fn save(&self) {
        let Some(p) = path() else { return };
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Err(e) = std::fs::write(&p, self.serialize()) {
            log::warn!("cannot save {}: {e}", p.display());
        }
    }

    fn serialize(&self) -> String {
        let mut s = String::from("# Motio settings\n");
        if !self.sources.is_empty() {
            s += &format!("library_index={}\n", self.source_index);
            for source in &self.sources {
                let kind = match source.kind {
                    Kind::Movies => "movies",
                    Kind::Shows => "shows",
                };
                s += &format!("library={kind}|{}|{}\n", source.name, source.path);
            }
        }
        for profile in &self.series {
            if let Ok(json) = serde_json::to_string(&profile) {
                s += &format!("series={json}\n");
            }
        }
        for file in self.watchlist.iter() {
            s += &format!("watchlist={file}\n");
        }
        for (file, times) in &self.bookmarks {
            for ms in times {
                s += &format!("bookmark={ms}|{file}\n");
            }
        }
        s += &format!("volume={:.2}\nmuted={}\n", self.volume, self.muted);
        s += &format!("output_device={}\naudio_delay_ms={}\n", self.output_device, self.audio_delay_ms);
        s += &format!("interpolate={}\nenhance={}\n", self.interpolate, self.enhance);
        s += &format!("ambient={}\n", self.ambient);
        s += &format!("fps={}\n", self.fps.map(|f| f.to_string()).unwrap_or_else(|| "display".into()));
        s += &format!("quality={}\n", quality_name(self.quality));
        if let Some(enabled) = self.deinterlace {
            s += &format!("deinterlace={enabled}\n");
        }
        s += &format!("upscaler={}\ndownscaler={}\ndeband={}\nsharpen={}\n", self.upscaler, self.downscaler, self.deband, self.sharpen);
        let pic = self.picture;
        s += &format!("picture={:.3},{:.3},{:.3},{:.3},{:.1}\n", pic[0], pic[1], pic[2], pic[3], pic[4]);
        let d = &self.dsp;
        s += &format!("eq={}\n", d.eq.iter().map(|g| format!("{g:.1}")).collect::<Vec<_>>().join(","));
        s += &format!("bass={:.1}\ndialogue={:.2}\nsurround={:.2}\nnight={}\nleveler={}\n", d.bass, d.dialogue, d.surround, d.night, d.leveler);
        let st = &self.sub_style;
        s += &format!("audio_language={}\nsubtitle_language={}\n", self.languages.audio, self.languages.subtitles);
        s += &format!("autoplay={}\nhide_ads={}\nlock_aspect={}\nwindow_height={}\n", self.autoplay, self.hide_ads, self.lock_aspect, self.window_height);
        s += &format!("auto_crop={}\n", self.auto_crop);
        s += &format!("distraction_free={}\n", self.distraction_free);
        s += &format!("sub_font={}\nsub_size={:.2}\nsub_pos={:.3}\nsub_color={}\nsub_box={}\n", st.font, st.size, st.pos, st.color, st.boxed);
        for r in &self.recent {
            s += &format!("recent={r}\n");
        }
        for (r, (t, pos)) in &self.history {
            s += &format!("history={t}|{pos:.1}|{r}\n");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_prefs_roundtrip_separately_from_global_settings() {
        use crate::prefs::{Choice, Picture, Profile};
        let mut c = Config::default();
        let vivid = crate::media::PICTURE_PRESETS[1];
        let profile = Profile {
            audio: Some(Choice::language("Japanese")),
            subtitles: Some(Choice::language("Off")),
            dsp: Some(crate::dsp::PROFILES[1].1.clone()),
            picture: Some(Picture { color: vivid.color, deband: vivid.deband, sharpen: vivid.sharpen, enhance: true }),
        };
        c.series.insert(r"Z:\TV\日本 = A".into(), profile);
        let saved = Config::parse(&format!("series=invalid\n{}", c.serialize()));
        assert_eq!(saved.series, c.series);
        assert_eq!(saved.dsp, DspParams::default());
        assert_eq!(saved.picture, NATURAL.color);
        assert_eq!(saved.languages, crate::subs::Languages::default());
    }

    #[test]
    fn library_folders_survive_restart_without_mounting_the_drive() {
        let c = Config::parse(r"library_index=1
library=movies|Film 日本|Z:\media\Film 日本
library=shows|TV = Shows|Z:\media\series = tv
library=shows|Duplicate|z:\media\SERIES = tv
library=unknown|Invalid|Z:\random
library=shows|Broken
library=movies|Link|https://example.invalid/
watchlist=Z:\media\Film 日本\1 = 2.mkv
watchlist=Z:\media\Film 日本\1 = 2.mkv
watchlist=https://example.invalid/
recent=old.mp4");
        assert_eq!(c.sources.len(), 2);
        assert_eq!(c.sources[0].kind, Kind::Movies);
        assert_eq!(c.sources[1].kind, Kind::Shows);
        assert_eq!(c.sources[1].name, "TV = Shows");
        let saved = Config::parse(&c.serialize());
        assert_eq!(saved.sources, c.sources);
        assert_eq!(saved.watchlist.len(), 1);
        assert!(saved.watchlist.contains(r"Z:\media\Film 日本\1 = 2.mkv"));
        assert_eq!(saved.source_index, 1);
        assert_eq!(saved.recent, ["old.mp4"]);
        let empty = Config::parse("library_index=9");
        assert_eq!(empty.source_index, 0);
        assert!(empty.sources.is_empty());
    }

    #[test]
    fn ambient_light_is_opt_in_and_persists() {
        assert!(!Config::parse("enhance=true").ambient);
        let c = Config::parse("ambient=true");
        assert!(Config::parse(&c.serialize()).ambient);
    }

    #[test]
    fn automatic_crop_is_opt_in_and_persistent() {
        assert!(!Config::parse("").auto_crop);
        let c = Config::parse("auto_crop=true");
        assert!(Config::parse(&c.serialize()).auto_crop);
    }

    #[test]
    fn distraction_free_is_opt_in_and_persisted() {
        let mut c = Config::parse("autoplay=true");
        assert!(!c.distraction_free);
        for enabled in [true, false] {
            c.distraction_free = enabled;
            assert_eq!(Config::parse(&c.serialize()).distraction_free, enabled);
        }
    }

    #[test]
    fn resume_outlives_recent_list_but_is_bounded() {
        let recent = vec!["visible.mp4".to_owned()];
        let mut history: HashMap<_, _> = (1..=100).map(|i| (format!("{i}.mp4"), (i, 42.0))).collect();
        history.insert(recent[0].clone(), (0, 0.0));
        history.insert("finished.mp4".into(), (101, 0.0));
        history.insert("https://example.invalid/video".into(), (102, 42.0));
        prune_history(&recent, &mut history);
        assert_eq!(history.len(), 100);
        assert!(history.contains_key("visible.mp4"));
        assert!(!history.contains_key("1.mp4"));
        assert_eq!(history["2.mp4"], (2, 42.0));
        assert!(!history.contains_key("finished.mp4"));
        assert!(!history.contains_key("https://example.invalid/video"));
    }
}
