//! Settings that survive a restart, as plain `key=value` lines.
//! Portable mode: if `motio.ini` sits next to motio.exe it is used; otherwise
//! `%APPDATA%\Motio\motio.ini`.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::dsp::DspParams;
use crate::media::FrucQuality;
use crate::ui::{DOWNSCALERS, UPSCALERS};

pub struct Config {
    pub volume: f32,
    pub muted: bool,
    pub interpolate: bool,
    pub enhance: bool,
    /// None = follow the display refresh rate.
    pub fps: Option<u32>,
    pub quality: FrucQuality,
    pub upscaler: &'static str,
    pub downscaler: &'static str,
    pub deband: u8,
    pub sharpen: u8,
    /// brightness, contrast, saturation, gamma, hue (degrees)
    pub picture: [f32; 5],
    pub recent: Vec<String>,
    /// Per file: (last opened, unix seconds; resume position, seconds).
    pub history: HashMap<String, (u64, f64)>,
    pub dsp: DspParams,
    /// Play the next file in the folder when one ends.
    pub autoplay: bool,
    /// Keep the window at the video's aspect ratio while resizing.
    pub lock_aspect: bool,
    /// Subtitle size, relative (1 = default).
    pub sub_style: crate::ui::SubStyle,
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
            interpolate: true,
            enhance: true,
            fps: None,
            quality: FrucQuality::Auto,
            upscaler: "ewa_lanczossharp",
            downscaler: "mitchell",
            deband: 2,
            sharpen: 2,
            picture: [0.0, 1.0, 1.0, 1.0, 0.0],
            recent: vec![],
            history: HashMap::new(),
            dsp: DspParams::default(),
            autoplay: true,
            lock_aspect: true,
            sub_style: crate::ui::SubStyle::default(),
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

impl Config {
    pub fn load() -> Self {
        let mut c = Config::default();
        let Some(text) = path().and_then(|p| std::fs::read_to_string(p).ok()) else { return c };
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
                "autoplay" => c.autoplay = v != "false",
                "lock_aspect" => c.lock_aspect = v != "false",
                "sub_size" => c.sub_style.size = v.parse::<f32>().unwrap_or(1.0).clamp(0.5, 2.5),
                "sub_pos" => c.sub_style.pos = v.parse::<f32>().unwrap_or(0.05).clamp(0.0, 0.45),
                "sub_font" if crate::ui::SUB_FONTS.iter().any(|f| f.0 == v) => c.sub_style.font = v.to_string(),
                "sub_color" => c.sub_style.color = v.parse::<u8>().unwrap_or(0).min(crate::ui::SUB_COLORS.len() as u8 - 1),
                "sub_box" => c.sub_style.boxed = v == "true",
                "hide_ads" => c.hide_ads = v != "false",
                "window_height" => {
                    let h = v.parse::<u32>().unwrap_or(0);
                    c.window_height = if matches!(h, 720 | 1080 | 1440 | 2160) { h } else { 0 };
                }
                "muted" => c.muted = v == "true",
                "interpolate" => c.interpolate = v != "false",
                "enhance" => c.enhance = v != "false",
                "fps" => c.fps = v.parse().ok().filter(|&f: &u32| (24..=360).contains(&f)),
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
                "deband" => c.deband = v.parse::<u8>().unwrap_or(2).min(3),
                "sharpen" => c.sharpen = v.parse::<u8>().unwrap_or(2).min(3),
                "picture" => {
                    let x: Vec<f32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                    if x.len() == 5 && x.iter().all(|f| f.is_finite()) {
                        c.picture = [x[0].clamp(-0.5, 0.5), x[1].clamp(0.5, 1.5), x[2].clamp(0.0, 2.0), x[3].clamp(0.5, 2.0), x[4].clamp(-180.0, 180.0)];
                    }
                }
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
        c
    }

    pub fn save(&self) {
        let Some(p) = path() else { return };
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let mut s = String::from("# Motio settings\n");
        s += &format!("volume={:.2}\nmuted={}\n", self.volume, self.muted);
        s += &format!("interpolate={}\nenhance={}\n", self.interpolate, self.enhance);
        s += &format!("fps={}\n", self.fps.map(|f| f.to_string()).unwrap_or_else(|| "display".into()));
        s += &format!("quality={}\n", quality_name(self.quality));
        s += &format!("upscaler={}\ndownscaler={}\ndeband={}\nsharpen={}\n", self.upscaler, self.downscaler, self.deband, self.sharpen);
        let pic = self.picture;
        s += &format!("picture={:.3},{:.3},{:.3},{:.3},{:.1}\n", pic[0], pic[1], pic[2], pic[3], pic[4]);
        let d = &self.dsp;
        s += &format!("eq={}\n", d.eq.iter().map(|g| format!("{g:.1}")).collect::<Vec<_>>().join(","));
        s += &format!("bass={:.1}\ndialogue={:.2}\nsurround={:.2}\nnight={}\nleveler={}\n", d.bass, d.dialogue, d.surround, d.night, d.leveler);
        let st = &self.sub_style;
        s += &format!("autoplay={}\nhide_ads={}\nlock_aspect={}\nwindow_height={}\n", self.autoplay, self.hide_ads, self.lock_aspect, self.window_height);
        s += &format!("sub_font={}\nsub_size={:.2}\nsub_pos={:.3}\nsub_color={}\nsub_box={}\n", st.font, st.size, st.pos, st.color, st.boxed);
        for r in &self.recent {
            s += &format!("recent={r}\n");
            if let Some((t, pos)) = self.history.get(r) {
                s += &format!("history={t}|{pos:.1}|{r}\n");
            }
        }
        if let Err(e) = std::fs::write(&p, s) {
            log::warn!("cannot save {}: {e}", p.display());
        }
    }
}
