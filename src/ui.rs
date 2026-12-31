//! Motio's interface, painted with egui over the wgpu video.
//!
//! The video always fills the window. Over it float a slim title bar with the
//! menus and window buttons, and a single-row glass control deck; both hide
//! while the mouse rests during playback, leaving a hairline of progress.
//! A side sheet holds the video settings, the home screen lists what to
//! continue, and small on-screen displays report changes.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui::epaint::{Mesh, Shadow, Vertex, WHITE_UV};
use egui::text::{LayoutJob, TextWrapping};
use egui::{
    Align, Align2, AtomExt as _, Button, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Frame, Galley, Layout,
    Margin, Painter, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, TextureHandle, UiBuilder, Vec2,
};
use winit::window::{ResizeDirection, Window};

use crate::dsp::{self, DspParams};
use crate::media::{FrucQuality, PicturePreset, VideoSettings, NATURAL, PICTURE_PRESETS};

mod browser;
mod tmdb;

/// Logical height of the title bar.
pub const TITLE_H: f32 = 44.0;
const DECK_H: f32 = 84.0;
const SHEET_W: f32 = 384.0;

const HIDE_AFTER: Duration = Duration::from_millis(2500);
const TOAST_FOR: Duration = Duration::from_millis(1600);
const VOL_FOR: Duration = Duration::from_millis(1100);

// ---- palette
const HOME_BG: Color32 = Color32::from_rgb(18, 14, 20); // #120E14, the logo's ground
const TEXT: Color32 = Color32::from_rgb(247, 243, 238); // #F7F3EE
const ACCENT: Color32 = Color32::from_rgb(255, 92, 98); // coral, the middle of the mark's gradient
/// Second gradient stop (the mark's orange).
const ACCENT_2: Color32 = Color32::from_rgb(255, 152, 61);
/// Text on an accent fill.
const ON_ACCENT: Color32 = Color32::from_rgb(42, 8, 16);
const ACCENT_TEXT: Color32 = Color32::from_rgb(255, 140, 130);
const WARN: Color32 = Color32::from_rgb(242, 164, 95);
const GOOD: Color32 = Color32::from_rgb(126, 224, 168);

/// Tint over the frosted (blurred) video.
fn glass() -> Color32 {
    Color32::from_rgba_unmultiplied(20, 14, 22, 150)
}
fn pop_fill() -> Color32 {
    Color32::from_rgba_unmultiplied(31, 25, 34, 246)
}
fn dim() -> Color32 {
    white(0.64)
}
fn faint() -> Color32 {
    white(0.45)
}

/// Segoe Fluent Icons code points (same in Segoe MDL2 Assets on Windows 10),
/// used in menus; the deck and title bar draw their own stroke icons.
mod ic {
    pub const PLAY: &str = "\u{E768}";
    pub const PAUSE: &str = "\u{E769}";
    pub const STOP: &str = "\u{E71A}";
    pub const PREV: &str = "\u{E892}";
    pub const NEXT: &str = "\u{E893}";
    pub const OPEN: &str = "\u{E8E5}";
    pub const FOLDER: &str = "\u{E838}";
    pub const LINK: &str = "\u{E71B}";
    pub const CHECK: &str = "\u{E73E}";
    pub const INFO: &str = "\u{E946}";
    pub const KEYBOARD: &str = "\u{E765}";
    pub const RECENT: &str = "\u{E81C}";
    pub const CANCEL: &str = "\u{E711}";
    pub const BOOKMARK: &str = "\u{E8A4}";
    pub const REFRESH: &str = "\u{E72C}";
}

/// A recent file, for the home screen.
#[derive(Clone, Debug)]
pub struct LibItem {
    pub path: String,
    /// Unix seconds when it was last opened (0 = unknown).
    pub opened: u64,
    /// Resume position, seconds (0 = start).
    pub resume: f64,
    /// From the background probe, when done.
    pub duration: Option<f64>,
    pub format: Option<String>,
}

/// What the UI shows. Filled by the app every frame.
pub struct View {
    pub has_media: bool,
    pub seekable: bool,
    pub connecting: bool,
    pub buffering: bool,
    pub media_error: Option<String>,
    pub name: String,
    pub pos: f64,
    pub duration: f64,
    pub paused: bool,
    /// Ended and stopped; the play button replays from the start.
    pub finished: bool,
    pub volume: f32,
    pub muted: bool,
    pub output: (String, String),
    pub audio_delay_ms: i32,
    pub has_audio: bool,
    pub interp_on: bool,
    pub interp_active: bool,
    /// Name of the interpolator at work (empty when none is).
    pub interp_engine: &'static str,
    pub motion_reason: &'static str,
    pub src_fps: f64,
    pub out_fps: f64,
    pub display_fps: f64,
    pub enhance_on: bool,
    pub ambient: bool,
    pub enhanced: Option<(u32, u32)>,
    pub settings: VideoSettings,
    /// Interpolation target follows the display refresh rate.
    pub fps_auto: bool,
    pub fullscreen: bool,
    pub maximized: bool,
    pub on_top: bool,
    pub lock_aspect: bool,
    pub mini: bool,
    pub show_stats: bool,
    /// Statistics card rows (label, value).
    pub stats: Vec<(String, String)>,
    /// Recent frame intervals, ms, oldest first.
    pub frame_times: Vec<f32>,
    pub frame_budget_ms: f32,
    /// File facts for the Info tab (label, value).
    pub info: Vec<(String, String)>,
    pub chapters: Vec<(f64, String)>,
    pub ab_loop: crate::AbLoop,
    /// Milliseconds for the current file. URLs have no persistent bookmarks.
    pub bookmarks: Option<Vec<u64>>,
    pub library: Vec<LibItem>,
    pub sources: Arc<Vec<crate::library::Source>>,
    pub source_index: usize,
    pub catalog: crate::library::State,
    pub watchlist: Arc<std::collections::BTreeSet<String>>,
    pub playlist: crate::playlist::Playlist,
    pub playlist_durations: Arc<HashMap<String, f64>>,
    pub gpu: String,
    pub speed: f64,
    /// (stream index, label)
    pub audio_tracks: Vec<(usize, String)>,
    pub audio_track: Option<usize>,
    pub sub_tracks: Vec<(SubSel, String)>,
    pub sub: SubSel,
    pub sub_delay: f64,
    pub sub_style: SubStyle,
    pub languages: crate::subs::Languages,
    pub hide_ads: bool,
    /// Subtitle events showing now.
    pub sub_now: Vec<crate::subs::SubEvent>,
    /// Visible picture size after sample aspect, rotation and cropping.
    pub video_size: (u32, u32),
    pub geometry: Option<crate::geometry::Geometry>,
    /// Selected subtitles can be matched against the active audio.
    pub sub_can_sync: bool,
    /// Auto-sync running: progress 0..1.
    pub sync_progress: Option<f32>,
    /// Last auto-sync result.
    pub synced: Option<String>,
    pub dsp: DspParams,
    pub dsp_bypass: bool,
    pub spectrum: Vec<f32>,
    pub autoplay: bool,
    pub distraction_free: bool,
    pub compare: bool,
    /// Detected opening range, seconds.
    pub intro: Option<(f64, f64)>,
    /// Window height in physical pixels, 0 = the video's native size.
    pub window_height: u32,
}

/// How text subtitles look.
#[derive(Clone, Debug, PartialEq)]
pub struct SubStyle {
    /// Key from `SUB_FONTS`.
    pub font: String,
    /// Relative size (1 = 5.8% of the picture height).
    pub size: f32,
    /// Distance of the bottom line from the picture's bottom, 0..0.45.
    pub pos: f32,
    /// Index into `SUB_COLORS`.
    pub color: u8,
    /// Dark box behind the text instead of an outline.
    pub boxed: bool,
}

impl Default for SubStyle {
    fn default() -> Self {
        Self { font: "outfit".into(), size: 1.0, pos: 0.05, color: 0, boxed: false }
    }
}

/// Subtitle fonts: key, label, Windows font file (None = built in).
pub const SUB_FONTS: &[(&str, &str, Option<&str>)] = &[
    ("outfit", "Outfit", None),
    ("quicksand", "Quicksand", None),
    ("segoe", "Segoe UI", Some("seguisb.ttf")),
    ("arial", "Arial", Some("arialbd.ttf")),
    ("verdana", "Verdana", Some("verdanab.ttf")),
    ("tahoma", "Tahoma", Some("tahomabd.ttf")),
    ("trebuchet", "Trebuchet MS", Some("trebucbd.ttf")),
    ("calibri", "Calibri", Some("calibrib.ttf")),
    ("georgia", "Georgia", Some("georgiab.ttf")),
];

pub const SUB_COLORS: &[(&str, Color32)] = &[
    ("White", Color32::from_rgb(250, 250, 248)),
    ("Yellow", Color32::from_rgb(255, 226, 92)),
    ("Light gray", Color32::from_rgb(214, 214, 214)),
    ("Cyan", Color32::from_rgb(140, 232, 255)),
];

/// Fonts whose files were found (built-in ones always).
static SUB_FONTS_READY: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();

fn sub_font_ready(key: &str) -> bool {
    SUB_FONTS_READY.get().is_some_and(|v| v.contains(&key))
}

fn sub_font(key: &str, size: f32) -> FontId {
    if key != "outfit" && sub_font_ready(key) {
        FontId::new(size, FontFamily::Name(format!("sub_{key}").into()))
    } else {
        medium(size)
    }
}

/// Subtitle choice.
#[derive(Clone, Debug, PartialEq)]
pub enum SubSel {
    Off,
    /// Stream index in the file.
    Embedded(usize),
    /// A subtitle file.
    External(String),
}

#[derive(Clone, Debug)]
pub enum Action {
    ShowLibrary,
    LibraryHome,
    CreateLibrary(crate::library::Kind),
    SelectLibrary(usize),
    ToggleWatchlist(String),
    RefreshLibrary,
    MetadataChanged,
    RemoveLibrary,
    PlayLibrary { files: Vec<String>, index: usize, start: Option<f64> },
    OpenDialog,
    OpenFolder,
    Open(String),
    RetryOpen,
    CancelOpen,
    ClearRecent,
    RemoveRecent(String),
    Close,
    Quit,
    TogglePause,
    Stop,
    SeekTo(f64),
    SeekBy(f64),
    GoToTime,
    StepFrame(bool),
    CycleLoop,
    Bookmark(Option<u64>),
    Prev,
    Next,
    OpenItem(usize),
    ProbeDuration(String),
    AppendFiles,
    RemoveItem(usize),
    Repeat(crate::playlist::Repeat),
    Shuffle,
    ToggleInterp,
    ToggleEnhance,
    ToggleAmbient,
    /// `None` = follow the display refresh rate.
    TargetFps(Option<u32>),
    Settings(VideoSettings),
    PicturePreset(PicturePreset),
    SetGeometry(Option<crate::geometry::Geometry>),
    SetVolume(f32),
    VolumeBy(f32),
    SelectOutput(String),
    AudioDelay(i32),
    ToggleMute,
    ToggleFullscreen,
    ToggleOnTop,
    ToggleMini,
    ToggleLockAspect,
    ToggleDistractionFree,
    /// Trim the window to the video's shape now.
    FitToVideo,
    /// Set the window height in physical pixels, 0 = native.
    SetWindowHeight(u32),
    SkipIntro,
    ToggleStats,
    Minimize,
    ToggleMaximize,
    DragWindow,
    Resize(ResizeDirection),
    SetSpeed(f64),
    SetAudioTrack(usize),
    SetSub(SubSel),
    LoadSubFile,
    /// Absolute subtitle delay, seconds.
    SubDelay(f64),
    SubStyle(SubStyle),
    Languages(crate::subs::Languages),
    ToggleHideAds,
    SyncSubs,
    CancelSync,
    UndoSync,
    Dsp(DspParams),
    ToggleDspBypass,
    ToggleAutoplay,
    ToggleCompare,
    Screenshot,
    // handled inside the UI
    ToggleSettingsPanel,
    TogglePlaylistPanel,
    About,
    Shortcuts,
    OpenUrlDialog,
}

pub const UPSCALERS: &[(&str, &str)] = &[
    ("ewa_lanczossharp", "EWA Lanczos Sharp"),
    ("ewa_lanczos", "EWA Lanczos"),
    ("ewa_robidouxsharp", "EWA Robidoux Sharp"),
    ("spline36", "Spline36"),
    ("lanczos", "Lanczos"),
    ("mitchell", "Mitchell"),
    ("bilinear", "Bilinear"),
];
pub const DOWNSCALERS: &[(&str, &str)] = &[
    ("mitchell", "Mitchell"),
    ("hermite", "Hermite"),
    ("catmull_rom", "Catmull-Rom"),
    ("ewa_lanczos", "EWA Lanczos"),
    ("bilinear", "Bilinear"),
];
const DEBAND: &[(u8, &str)] = &[(0, "Off"), (1, "Low"), (2, "Medium"), (3, "High")];
const QUALITY: &[(FrucQuality, &str)] = &[
    (FrucQuality::Auto, "Auto"),
    (FrucQuality::Fast, "Fast"),
    (FrucQuality::Balanced, "Balanced"),
    (FrucQuality::Best, "Best"),
];
const FIXED_FPS: &[u32] = &[48, 50, 60, 72, 90, 120, 144];

pub fn label_of(list: &[(&'static str, &'static str)], key: &str) -> &'static str {
    list.iter().find(|(k, _)| *k == key).map(|(_, l)| *l).unwrap_or("Custom")
}

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Video,
    Audio,
    Subs,
    Library,
    Info,
}

#[derive(Clone, Copy, PartialEq)]
enum Sheet {
    Settings,
    Playlist,
}

pub const SPEEDS: &[f64] = &[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0];

pub fn fmt_speed(s: f64) -> String {
    format!("{}×", format!("{s:.2}").trim_end_matches('0').trim_end_matches('.'))
}

pub struct Ui {
    browser: browser::Browser,
    browsing: bool,
    in_player: bool,
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    prims: Vec<egui::ClippedPrimitive>,
    textures_free: Vec<egui::TextureId>,
    ppp: f32,
    pub repaint_after: Duration,
    last_activity: Instant,
    /// On-screen display: title, detail, since.
    toast: Option<(String, String, Instant)>,
    /// Volume display: last seen (volume, muted) and when it changed.
    vol_seen: Option<(f32, bool)>,
    vol_changed: Option<Instant>,
    vol_drag: bool,
    /// Seek-bar drag in progress: the time under the pointer.
    scrub: Option<f64>,
    sheet: Option<Sheet>,
    reveal_playlist: bool,
    tab: Tab,
    other_tab: Tab,
    tmdb: tmdb::Editor,
    show_about: bool,
    show_keys: bool,
    show_url: bool,
    url: String,
    folder_notice: Option<&'static str>,
    time_input: Option<String>,
    thumbs: HashMap<String, TextureHandle>,
    /// The Motio mark (128 px, mipmapped).
    logo: TextureHandle,
    tmdb_logo: Option<TextureHandle>,
    /// Seek previews of the open file: (time, texture), sorted by time.
    previews: Vec<(f64, TextureHandle)>,
    /// Time the seek bar wants a preview for (read by the app).
    preview_want: Option<f64>,
    last_want: f64,
    /// Bitmap subtitle textures by (event id, image index).
    sub_tex: HashMap<(u64, usize), TextureHandle>,
}

fn id(s: &str) -> egui::Id {
    egui::Id::unique(s)
}
fn white(a: f32) -> Color32 {
    Color32::from_white_alpha((a.clamp(0.0, 1.0) * 255.0) as u8)
}
fn black(a: f32) -> Color32 {
    Color32::from_black_alpha((a.clamp(0.0, 1.0) * 255.0) as u8)
}
fn accent(a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(ACCENT.r(), ACCENT.g(), ACCENT.b(), (a.clamp(0.0, 1.0) * 255.0) as u8)
}
fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_premultiplied(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()), l(a.a(), b.a()))
}
fn icons(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("icons".into()))
}
fn regular(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}
fn brand(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("brand".into()))
}
fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("medium".into()))
}
fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semibold".into()))
}
fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

pub fn fmt_time(t: f64, long: bool) -> String {
    let t = t.max(0.0) as u64;
    let (h, m, s) = (t / 3600, (t / 60) % 60, t % 60);
    if h > 0 || long { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

/// Seconds, mm:ss or hh:mm:ss. Fractional seconds are allowed in all forms.
fn parse_time(input: &str, duration: f64) -> Option<f64> {
    let mut parts = input.trim().rsplit(':');
    let seconds = parts.next()?;
    if !seconds.bytes().all(|c| c.is_ascii_digit() || c == b'.') {
        return None;
    }
    let mut t: f64 = seconds.parse().ok()?;
    if let Some(minutes) = parts.next() {
        let m: u32 = minutes.parse().ok()?;
        if t >= 60.0 {
            return None;
        }
        t += m as f64 * 60.0;
        if let Some(hours) = parts.next() {
            if m >= 60 || parts.next().is_some() {
                return None;
            }
            t += hours.parse::<u32>().ok()? as f64 * 3600.0;
        }
    }
    (t.is_finite() && (duration <= 0.0 || t < duration)).then_some(t)
}

/// "51 min", "1 h 12 min".
fn fmt_span(t: f64) -> String {
    let m = (t / 60.0).round().max(1.0) as u64;
    if m >= 60 { format!("{} h {} min", m / 60, m % 60) } else { format!("{m} min") }
}

/// "Today", "Yesterday", "3 days ago" …
fn fmt_when(unix: u64) -> String {
    if unix == 0 {
        return String::new();
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let ago = now.saturating_sub(unix);
    match ago {
        0..=59 => "Just now".into(),
        60..=3599 => format!("{} min ago", ago / 60),
        3600..=86_399 => "Today".into(),
        86_400..=172_799 => "Yesterday".into(),
        172_800..=604_799 => format!("{} days ago", ago / 86_400),
        604_800..=1_209_599 => "Last week".into(),
        _ => format!("{} weeks ago", ago / 604_800),
    }
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string())
}
fn folder_of(path: &str) -> String {
    std::path::Path::new(path).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A readable title from a file name: "ranu-kumbolo-dusk.2160p.hdr10.mkv"
/// → "Ranu Kumbolo Dusk" (stops at the first release tag).
pub fn pretty_title(path: &str) -> String {
    let stem = std::path::Path::new(path).file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let is_tag = |t: &str| {
        let l = t.to_ascii_lowercase();
        let res = l.len() >= 4 && l.ends_with('p') && l[..l.len() - 1].chars().all(|c| c.is_ascii_digit());
        let year = l.len() == 4 && l.chars().all(|c| c.is_ascii_digit()) && (l.starts_with("19") || l.starts_with("20"));
        res || year
            || ["x264", "x265", "h264", "h265", "hevc", "avc", "av1", "web", "webrip", "web-dl", "webdl", "bluray", "bdrip", "brrip", "remux", "10bit", "4k", "uhd", "dv", "hdr", "hdr10", "sdr"]
                .contains(&l.as_str())
            || l.starts_with("hdr")
    };
    let words: Vec<&str> = stem.split(|c: char| c == '.' || c == '_' || c == '-' || c == ' ').filter(|w| !w.is_empty()).collect();
    let mut out: Vec<String> = vec![];
    for w in &words {
        if !out.is_empty() && is_tag(w) {
            break;
        }
        out.push(w.to_string());
    }
    if out.is_empty() {
        return stem;
    }
    let lower = stem.chars().all(|c| !c.is_uppercase());
    out.iter()
        .map(|w| {
            if lower {
                let mut c = w.chars();
                c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
            } else {
                w.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Type: Outfit (UI text, weights 400/500/600) and Quicksand Bold (the
/// "motio" wordmark, as in the logo). Both are embedded (SIL OFL, licences in
/// assets/fonts) so Motio stands alone. Icons come from Segoe Fluent Icons
/// (MDL2 Assets on Windows 10) and statistics from Consolas, both always on
/// Windows; Segoe UI fills any glyph Outfit lacks.
fn install_fonts(ctx: &egui::Context) {
    use egui::epaint::text::{FontTweak, VariationCoords};
    static OUTFIT: &[u8] = include_bytes!("../assets/fonts/Outfit.ttf");
    static QUICKSAND: &[u8] = include_bytes!("../assets/fonts/Quicksand.ttf");
    let mut fonts = egui::FontDefinitions::default();
    let dir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
    let load = |f: &str| std::fs::read(format!("{dir}\\Fonts\\{f}")).ok();
    let mut add = |name: &str, data: egui::FontData| {
        fonts.font_data.insert(name.into(), Arc::new(data));
    };
    let weight = |w: f32| FontTweak { coords: VariationCoords::new([(b"wght", w)]), ..Default::default() };
    add("ui400", egui::FontData::from_static(OUTFIT).tweak(weight(400.0)));
    add("ui500", egui::FontData::from_static(OUTFIT).tweak(weight(500.0)));
    add("ui600", egui::FontData::from_static(OUTFIT).tweak(weight(600.0)));
    add("brand", egui::FontData::from_static(QUICKSAND).tweak(weight(700.0)));
    let mut tail = vec![];
    if let Some(d) = load("segoeui.ttf") {
        add("segoe", egui::FontData::from_owned(d));
        tail.push("segoe".to_string());
    }
    let icon = load("SegoeIcons.ttf").or_else(|| load("segmdl2.ttf")).map(|d| add("icons", egui::FontData::from_owned(d))).is_some();
    let mono = load("consola.ttf").map(|d| add("consolas", egui::FontData::from_owned(d))).is_some();
    if icon {
        tail.push("icons".to_string());
    }
    tail.extend(fonts.families[&FontFamily::Proportional].iter().cloned());
    let fam = |first: &str| [vec![first.to_string()], tail.clone()].concat();
    let mut ico = vec![];
    if icon {
        ico.push("icons".to_string());
    }
    ico.extend(fam("ui400"));
    let mut mono_f = vec![];
    if mono {
        mono_f.push("consolas".to_string());
    }
    mono_f.extend(fonts.families[&FontFamily::Monospace].iter().cloned());
    mono_f.extend(fam("ui400"));

    fonts.families.insert(FontFamily::Proportional, fam("ui400"));
    fonts.families.insert(FontFamily::Name("medium".into()), fam("ui500"));
    fonts.families.insert(FontFamily::Name("semibold".into()), fam("ui600"));
    fonts.families.insert(FontFamily::Name("brand".into()), fam("brand"));
    fonts.families.insert(FontFamily::Name("icons".into()), ico);
    fonts.families.insert(FontFamily::Monospace, mono_f);

    // subtitle fonts: built-in Quicksand, plus Windows fonts that exist
    let mut ready = vec!["outfit", "quicksand"];
    fonts.font_data.insert("sub_quicksand".into(), Arc::new(egui::FontData::from_static(QUICKSAND).tweak(weight(600.0))));
    fonts.families.insert(FontFamily::Name("sub_quicksand".into()), fam("sub_quicksand"));
    for &(key, _, file) in SUB_FONTS {
        let Some(file) = file else { continue };
        if let Some(d) = load(file) {
            let name = format!("sub_{key}");
            fonts.font_data.insert(name.clone(), Arc::new(egui::FontData::from_owned(d)));
            fonts.families.insert(FontFamily::Name(name.clone().into()), fam(&name));
            ready.push(key);
        }
    }
    let _ = SUB_FONTS_READY.set(ready);
    ctx.set_fonts(fonts);
}

fn install_style(ctx: &egui::Context) {
    ctx.all_styles_mut(|s| {
        use egui::TextStyle as T;
        s.text_styles = [
            (T::Small, regular(11.5)),
            (T::Body, regular(13.5)),
            (T::Button, medium(13.0)),
            (T::Heading, semibold(16.0)),
            (T::Monospace, mono(12.5)),
        ]
        .into();
        let sp = &mut s.spacing;
        sp.item_spacing = Vec2::new(8.0, 4.0);
        sp.button_padding = Vec2::new(10.0, 7.0);
        sp.menu_margin = Margin::same(6);
        sp.interact_size.y = 32.0;
        sp.menu_width = 280.0;
        sp.combo_width = 200.0;
        sp.menu_spacing = 4.0;

        let v = &mut s.visuals;
        *v = egui::Visuals::dark();
        // every egui button (menus, menu items, dialogs) shows the hand;
        // set after the reset above, which would wipe it
        v.interact_cursor = Some(CursorIcon::PointingHand);
        v.panel_fill = HOME_BG;
        v.window_fill = pop_fill();
        v.faint_bg_color = white(0.05);
        v.extreme_bg_color = Color32::from_rgb(20, 20, 24);
        v.window_stroke = Stroke::new(1.0, white(0.1));
        v.window_corner_radius = CornerRadius::same(14);
        v.menu_corner_radius = CornerRadius::same(12);
        let sh = Shadow { offset: [0, 14], blur: 40, spread: 0, color: black(0.5) };
        v.window_shadow = sh;
        v.popup_shadow = sh;
        v.selection.bg_fill = accent(0.45);
        v.selection.stroke = Stroke::new(1.0, TEXT);
        v.hyperlink_color = ACCENT_TEXT;
        v.text_cursor.stroke = Stroke::new(1.5, ACCENT);
        let w = &mut v.widgets;
        w.noninteractive.bg_stroke = Stroke::new(1.0, white(0.08));
        w.noninteractive.fg_stroke = Stroke::new(1.0, dim());
        w.noninteractive.corner_radius = CornerRadius::same(8);
        for (st, fill) in [(&mut w.inactive, white(0.0)), (&mut w.hovered, white(0.11)), (&mut w.active, white(0.16)), (&mut w.open, white(0.14))] {
            st.bg_fill = fill;
            st.weak_bg_fill = fill;
            st.bg_stroke = Stroke::NONE;
            st.fg_stroke = Stroke::new(1.0, TEXT);
            st.corner_radius = CornerRadius::same(8);
            st.expansion = 0.0;
        }
        w.inactive.fg_stroke = Stroke::new(1.0, white(0.86));
        w.inactive.bg_fill = white(0.08); // text field / slider rail
    });
}

/// Vertical gradient (top colour → bottom colour).
fn gradient(rect: Rect, top: Color32, bottom: Color32) -> Shape {
    let mut m = Mesh::default();
    let v = |pos, color| Vertex { pos, uv: WHITE_UV, color };
    m.vertices.extend([v(rect.left_top(), top), v(rect.right_top(), top), v(rect.right_bottom(), bottom), v(rect.left_bottom(), bottom)]);
    m.indices.extend([0, 1, 2, 0, 2, 3]);
    Shape::mesh(m)
}

thread_local! {
    /// Frosted regions requested this frame (logical rect, radius, opacity).
    static FROST: std::cell::RefCell<Vec<(Rect, f32, f32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Ask the renderer to blur the video under `rect`.
fn frost(rect: Rect, radius: f32, opacity: f32) {
    if opacity > 0.01 {
        FROST.with(|f| f.borrow_mut().push((rect, radius, opacity)));
    }
}

/// Glass surface: frosted video, shadow, translucent tint, hairline border.
fn glass_rect(p: &Painter, rect: Rect, radius: u8) {
    frost(rect, radius as f32, p.opacity());
    p.add(Shadow { offset: [0, 12], blur: 36, spread: 0, color: black(0.35) }.as_shape(rect, CornerRadius::same(radius)));
    p.rect(rect, CornerRadius::same(radius), glass(), Stroke::new(1.0, white(0.09)), StrokeKind::Inside);
}

/// Draw a one-line galley vertically centred on `cy` by its digit/cap height
/// (optical centre), not by the line box, which sits low in Segoe UI.
fn place(p: &Painter, g: Arc<Galley>, x: f32, cy: f32, color: Color32) {
    let font = g.job.sections.first().map(|s| s.format.font_id.clone()).unwrap_or_else(|| regular(13.0));
    let r = p.layout_no_wrap("0".into(), font, color);
    let dy = r.mesh_bounds.center().y;
    p.galley(Pos2::new(x, cy - dy), g, color);
}

/// One line of text cut to `max_w` with an ellipsis.
fn elided(p: &Painter, text: &str, font: FontId, color: Color32, max_w: f32) -> Arc<Galley> {
    let mut job = LayoutJob::simple_singleline(text.to_string(), font, color);
    job.wrap = TextWrapping::truncate_at_width(max_w.max(10.0));
    p.layout_job(job)
}

// ---------------------------------------------------------------- stroke icons

#[derive(Clone, Copy)]
enum Ico {
    Captions,
    Back10,
    Fwd30,
    Replay,
    Volume(u8),
    Muted,
    Sliders,
    Pip,
    Full,
    Unfull,
    Sparkle,
    Film,
    Skip,
    Previous,
    Close,
}

/// Draw a 24-unit stroke icon centred at `c`, `size` points across.
fn draw_icon(p: &Painter, icon: Ico, c: Pos2, size: f32, color: Color32) {
    let k = size / 24.0;
    let at = |x: f32, y: f32| Pos2::new(c.x + (x - 12.0) * k, c.y + (y - 12.0) * k);
    let st = Stroke::new((1.8 * k).max(1.1), color);
    let line = |pts: &[(f32, f32)]| Shape::line(pts.iter().map(|&(x, y)| at(x, y)).collect(), st);
    let closed = |pts: &[(f32, f32)]| Shape::closed_line(pts.iter().map(|&(x, y)| at(x, y)).collect(), st);
    let arc = |cx: f32, cy: f32, r: f32, a0: f32, a1: f32| {
        let n = 28;
        let pts = (0..=n)
            .map(|i| {
                let a = (a0 + (a1 - a0) * i as f32 / n as f32).to_radians();
                at(cx + r * a.cos(), cy + r * a.sin())
            })
            .collect();
        Shape::line(pts, st)
    };
    let rrect = |x0: f32, y0: f32, x1: f32, y1: f32, r: f32| {
        p.rect_stroke(Rect::from_min_max(at(x0, y0), at(x1, y1)), CornerRadius::same((r * k).round() as u8), st, StrokeKind::Middle);
    };
    match icon {
        Ico::Captions => {
            rrect(3.0, 5.0, 21.0, 19.0, 3.0);
            let g = p.layout_no_wrap("CC".into(), semibold(8.0 * k), color);
            let c = at(12.0, 12.0);
            p.galley(c - g.mesh_bounds.center().to_vec2(), g, color);
        }
        Ico::Back10 | Ico::Fwd30 => {
            let back = matches!(icon, Ico::Back10);
            // circular arrow (Lucide rotate-ccw / rotate-cw geometry), digits inside
            if back {
                p.add(arc(12.0, 12.0, 9.0, 180.0, -135.0));
                p.add(line(&[(5.64, 5.64), (3.0, 8.0)]));
                p.add(line(&[(3.0, 3.0), (3.0, 8.0), (8.0, 8.0)]));
            } else {
                p.add(arc(12.0, 12.0, 9.0, 0.0, 315.0));
                p.add(line(&[(18.36, 5.64), (21.0, 8.0)]));
                p.add(line(&[(21.0, 3.0), (21.0, 8.0), (16.0, 8.0)]));
            }
            let label = if back { "10" } else { "30" };
            let g = p.layout_no_wrap(label.into(), semibold(7.5 * k), color);
            let c = at(12.0, 12.4);
            p.galley(c - g.mesh_bounds.center().to_vec2(), g, color);
        }
        Ico::Replay => {
            p.add(arc(12.0, 12.0, 9.0, 180.0, -135.0));
            p.add(line(&[(5.64, 5.64), (3.0, 8.0)]));
            p.add(line(&[(3.0, 3.0), (3.0, 8.0), (8.0, 8.0)]));
        }
        Ico::Skip => {
            p.add(closed(&[(5.0, 5.5), (15.5, 12.0), (5.0, 18.5)]));
            p.add(line(&[(19.0, 5.5), (19.0, 18.5)]));
        }
        Ico::Previous => {
            p.add(closed(&[(19.0, 5.5), (8.5, 12.0), (19.0, 18.5)]));
            p.add(line(&[(5.0, 5.5), (5.0, 18.5)]));
        }
        Ico::Volume(_) | Ico::Muted => {
            let level = if let Ico::Volume(l) = icon { l } else { 0 };
            p.add(closed(&[(4.0, 9.5), (7.5, 9.5), (12.0, 5.5), (12.0, 18.5), (7.5, 14.5), (4.0, 14.5)]));
            match icon {
                Ico::Muted => {
                    p.add(line(&[(15.5, 9.5), (20.5, 14.5)]));
                    p.add(line(&[(20.5, 9.5), (15.5, 14.5)]));
                }
                _ => {
                    if level >= 1 {
                        p.add(arc(12.2, 12.0, 4.5, -42.0, 42.0));
                    }
                    if level >= 2 {
                        p.add(arc(12.2, 12.0, 8.0, -43.0, 43.0));
                    }
                }
            }
        }
        Ico::Sliders => {
            p.add(line(&[(4.0, 7.0), (13.0, 7.0)]));
            p.add(line(&[(17.0, 7.0), (20.0, 7.0)]));
            p.add(line(&[(4.0, 17.0), (7.0, 17.0)]));
            p.add(line(&[(11.0, 17.0), (20.0, 17.0)]));
            p.circle_stroke(at(15.0, 7.0), 2.0 * k, st);
            p.circle_stroke(at(9.0, 17.0), 2.0 * k, st);
        }
        Ico::Pip => {
            rrect(3.0, 5.0, 21.0, 19.0, 2.5);
            p.rect_filled(Rect::from_min_max(at(12.0, 11.5), at(18.5, 16.5)), CornerRadius::same((1.2 * k) as u8), color);
        }
        Ico::Full => {
            p.add(line(&[(4.0, 9.0), (4.0, 4.0), (9.0, 4.0)]));
            p.add(line(&[(20.0, 9.0), (20.0, 4.0), (15.0, 4.0)]));
            p.add(line(&[(4.0, 15.0), (4.0, 20.0), (9.0, 20.0)]));
            p.add(line(&[(20.0, 15.0), (20.0, 20.0), (15.0, 20.0)]));
        }
        Ico::Unfull => {
            p.add(line(&[(9.0, 4.0), (9.0, 9.0), (4.0, 9.0)]));
            p.add(line(&[(15.0, 4.0), (15.0, 9.0), (20.0, 9.0)]));
            p.add(line(&[(4.0, 15.0), (9.0, 15.0), (9.0, 20.0)]));
            p.add(line(&[(20.0, 15.0), (15.0, 15.0), (15.0, 20.0)]));
        }
        Ico::Sparkle => {
            p.add(closed(&[(12.0, 3.0), (13.9, 8.1), (19.0, 10.0), (13.9, 11.9), (12.0, 17.0), (10.1, 11.9), (5.0, 10.0), (10.1, 8.1)]));
        }
        Ico::Film => {
            rrect(3.0, 4.0, 21.0, 20.0, 2.5);
            for (a, b) in [((7.0, 4.0), (7.0, 20.0)), ((17.0, 4.0), (17.0, 20.0)), ((3.0, 9.0), (7.0, 9.0)), ((3.0, 15.0), (7.0, 15.0)), ((17.0, 9.0), (21.0, 9.0)), ((17.0, 15.0), (21.0, 15.0))] {
                p.add(line(&[a, b]));
            }
        }
        Ico::Close => {
            p.add(line(&[(6.0, 6.0), (18.0, 18.0)]));
            p.add(line(&[(18.0, 6.0), (6.0, 18.0)]));
        }
    }
}

fn volume_ico(v: f32, muted: bool) -> Ico {
    if muted || v <= 0.001 {
        Ico::Muted
    } else if v < 0.5 {
        Ico::Volume(1)
    } else {
        Ico::Volume(2)
    }
}

/// Filled play triangle or pause bars, centred at `c`.
fn play_glyph(p: &Painter, c: Pos2, s: f32, playing: bool, color: Color32) {
    if playing {
        let (w, h) = (s * 0.21, s * 0.7);
        for dx in [-s * 0.195, s * 0.195] {
            p.rect_filled(Rect::from_center_size(c + Vec2::new(dx, 0.0), Vec2::new(w, h)), CornerRadius::same((s * 0.06) as u8), color);
        }
    } else {
        let o = c + Vec2::new(s * 0.07, 0.0);
        p.add(Shape::convex_polygon(
            vec![o + Vec2::new(-s * 0.28, -s * 0.36), o + Vec2::new(s * 0.36, 0.0), o + Vec2::new(-s * 0.28, s * 0.36)],
            color,
            Stroke::new(s * 0.06, color),
        ));
    }
}

// ---------------------------------------------------------------- widgets

/// Mouse wheel → volume change: 5 % per notch (wheel up = louder), applied at
/// once rather than eased, so each notch is felt. Touchpads scroll in small
/// pixel steps and get a proportional change.
fn wheel_volume_step(ctx: &egui::Context) -> Option<f32> {
    use egui::{Event, MouseWheelUnit as U};
    // wheel notches this frame, from the raw events (a notch = 1 line)
    let notches: f32 = ctx.input(|i| {
        i.raw
            .events
            .iter()
            .map(|e| match e {
                Event::MouseWheel { unit: U::Line, delta, .. } => delta.y,
                Event::MouseWheel { unit: U::Point, delta, .. } => delta.y / 50.0,
                Event::MouseWheel { unit: U::Page, delta, .. } => delta.y * 3.0,
                _ => 0.0,
            })
            .sum()
    });
    (notches != 0.0).then(|| (notches * 0.05).clamp(-0.25, 0.25))
}

fn icon_atom(icon: &str) -> egui::Atom<'static> {
    RichText::new(icon.to_string()).font(icons(14.0)).color(dim()).atom_size(Vec2::new(22.0, 16.0))
}

/// Menu entry: icon column, label, right-aligned shortcut.
fn item(ui: &mut egui::Ui, icon: &str, text: &str, shortcut: &str, enabled: bool) -> bool {
    let b = Button::new((icon_atom(icon), RichText::new(text.to_string()).color(TEXT))).shortcut_text(RichText::new(shortcut.to_string()).size(12.0).color(faint()));
    ui.add_enabled(enabled, b).clicked()
}

fn check(ui: &mut egui::Ui, on: bool, text: &str, shortcut: &str, enabled: bool) -> bool {
    item(ui, if on { ic::CHECK } else { "" }, text, shortcut, enabled)
}

fn submenu(ui: &mut egui::Ui, icon: &str, text: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.menu_button((icon_atom(icon), RichText::new(text.to_string()).color(TEXT)), |ui| {
        menu_setup(ui);
        add(ui)
    });
}

fn menu_setup(ui: &mut egui::Ui) {
    ui.spacing_mut().button_padding = Vec2::new(10.0, 8.0);
    ui.spacing_mut().item_spacing.y = 0.0;
    ui.set_min_width(240.0);
}

fn scroll_menu(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    let height = (ui.ctx().content_rect().height() - TITLE_H - 24.0).max(80.0);
    egui::ScrollArea::vertical().max_height(height).show(ui, add);
}

fn menu_heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.add_space(10.0);
        ui.label(RichText::new(text).font(semibold(11.0)).color(faint()));
    });
    ui.add_space(4.0);
}

/// Windows-style switch.
fn switch(ui: &mut egui::Ui, on: bool, salt: &str) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(Vec2::new(40.0, 22.0), Sense::click());
    let r = r.on_hover_cursor(CursorIcon::PointingHand);
    let t = ui.ctx().animate_bool_with_time(id(salt), on, 0.14);
    let p = ui.painter();
    let bg = mix(white(0.18), ACCENT, t);
    p.rect_filled(rect, CornerRadius::same(11), if r.hovered() { mix(bg, Color32::WHITE, 0.08) } else { bg });
    let x = egui::lerp(rect.left() + 11.0..=rect.right() - 11.0, t);
    p.circle_filled(Pos2::new(x, rect.center().y), 8.0, Color32::WHITE);
    r
}

/// Segmented control; returns true when the value changed.
fn segmented<T: PartialEq + Copy>(ui: &mut egui::Ui, value: &mut T, options: &[(T, &str)], height: f32) -> bool {
    let mut changed = false;
    let (outer, group) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height + 6.0), Sense::hover());
    ui.painter().rect_filled(outer, CornerRadius::same(10), black(0.3));
    let n = options.len() as f32;
    let w = (outer.width() - 6.0 - 2.0 * (n - 1.0)) / n;
    for (i, (val, label)) in options.iter().enumerate() {
        let r = Rect::from_min_size(outer.min + Vec2::new(3.0 + i as f32 * (w + 2.0), 3.0), Vec2::new(w, height));
        let resp = ui.interact(r, group.id.with(i), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
        let sel = *value == *val;
        let p = ui.painter();
        if sel {
            p.rect_filled(r, CornerRadius::same(7), white(0.16));
        } else if resp.hovered() {
            p.rect_filled(r, CornerRadius::same(7), white(0.06));
        }
        p.text(r.center(), Align2::CENTER_CENTER, *label, regular(12.5), if sel { TEXT } else { dim() });
        if resp.clicked() && !sel {
            *value = *val;
            changed = true;
        }
    }
    changed
}

/// Flat round-cornered icon button at a fixed rect.
fn hit(ui: &mut egui::Ui, rect: Rect, salt: &str) -> egui::Response {
    let r = ui.interact(rect, id(salt), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
    if r.hovered() {
        let a = if r.is_pointer_button_down_on() { 0.16 } else { 0.1 };
        ui.painter().rect_filled(rect, CornerRadius::same(10), white(a));
    }
    r
}

fn deck_icon(ui: &mut egui::Ui, rect: Rect, icon: Ico, active: bool, salt: &str) -> egui::Response {
    let r = hit(ui, rect, salt);
    let c = if active { ACCENT_TEXT } else if r.hovered() { Color32::WHITE } else { white(0.86) };
    let size = if matches!(icon, Ico::Back10 | Ico::Fwd30) { 21.0 } else { 18.0 };
    draw_icon(ui.painter(), icon, rect.center(), size, c);
    r
}

/// Button with an icon glyph and a label, both centred on the button by
/// their ink (egui's line box puts Outfit and Fluent glyphs off centre).
/// `primary` paints the brand gradient.
fn action_button(ui: &mut egui::Ui, icon: &str, label: &str, primary: bool) -> egui::Response {
    let (h, pad, gap, icon_w) = (38.0, 16.0, 8.0, 16.0);
    let fg = if primary { ON_ACCENT } else { TEXT };
    let g = ui.painter().layout_no_wrap(label.to_string(), medium(13.5), fg);
    let gi = ui.painter().layout_no_wrap(icon.to_string(), icons(15.0), fg);
    let w = pad + icon_w + gap + g.size().x + pad + 2.0;
    let (rect, r) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    let r = r.on_hover_cursor(CursorIcon::PointingHand);
    let hov = ui.ctx().animate_bool_with_time(r.id, r.hovered(), 0.12);
    let p = ui.painter();
    let radius = CornerRadius::same(11);
    if primary {
        p.add(Shadow { offset: [0, 6], blur: 18, spread: 0, color: accent(0.22 + 0.12 * hov) }.as_shape(rect, radius));
        let (l, rr) = (mix(ACCENT, Color32::WHITE, 0.08 * hov), mix(ACCENT_2, Color32::WHITE, 0.08 * hov));
        p.add(h_gradient(rect, radius, l, rr));
    } else {
        p.rect(rect, radius, white(0.06 + 0.05 * hov), Stroke::new(1.0, white(0.10 + 0.06 * hov)), StrokeKind::Inside);
    }
    let cy = rect.center().y;
    let ic = Pos2::new(rect.left() + pad + icon_w / 2.0, cy);
    p.galley(ic - gi.mesh_bounds.center().to_vec2(), gi, fg);
    place(p, g, rect.left() + pad + icon_w + gap, cy, fg);
    r.on_hover_cursor(CursorIcon::PointingHand)
}

/// Rounded rectangle filled with a left-to-right gradient.
fn h_gradient(rect: Rect, radius: CornerRadius, left: Color32, right: Color32) -> Shape {
    // tessellate a rounded rect, then colour each vertex by its x
    let shape = egui::epaint::RectShape::filled(rect, radius, Color32::WHITE);
    let mut mesh = Mesh::default();
    let mut tess = egui::epaint::Tessellator::new(1.0, egui::epaint::TessellationOptions::default(), [1, 1], vec![]);
    tess.tessellate_rect(&shape, &mut mesh);
    for v in &mut mesh.vertices {
        let t = ((v.pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        let c = mix(left, right, t);
        v.color = Color32::from_rgba_premultiplied(
            (c.r() as u16 * v.color.a() as u16 / 255) as u8,
            (c.g() as u16 * v.color.a() as u16 / 255) as u8,
            (c.b() as u16 * v.color.a() as u16 / 255) as u8,
            (c.a() as u16 * v.color.a() as u16 / 255) as u8,
        );
    }
    Shape::mesh(mesh)
}

// ---------------------------------------------------------------- menus

fn file_menu(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    menu_setup(ui);
    if item(ui, ic::OPEN, "Open file…", "Ctrl+O", true) {
        a.push(Action::OpenDialog);
    }
    if item(ui, ic::FOLDER, "Open folder…", "", true) {
        a.push(Action::OpenFolder);
    }
    if item(ui, ic::RECENT, "Library", "", true) {
        if v.has_media {
            a.push(Action::Close);
        }
        a.push(Action::ShowLibrary);
    }
    if v.has_media && item(ui, "", "Add to playlist…", "", true) {
        a.push(Action::AppendFiles);
    }
    if item(ui, ic::LINK, "Open URL…", "Ctrl+U", true) {
        a.push(Action::OpenUrlDialog);
    }
    ui.add_enabled_ui(!v.library.is_empty(), |ui| {
        submenu(ui, ic::RECENT, "Open recent", |ui| {
            for (i, it) in v.library.iter().enumerate() {
                let sc = if i < 9 { format!("{}", i + 1) } else { String::new() };
                if item(ui, "", &file_name(&it.path), &sc, true) {
                    a.push(Action::Open(it.path.clone()));
                }
            }
        });
    });
    ui.separator();
    if item(ui, "", "Close", "Ctrl+W", v.has_media) {
        a.push(Action::Close);
    }
    if item(ui, "", "Exit", "Alt+F4", true) {
        a.push(Action::Quit);
    }
}

fn intro_active(v: &View) -> bool {
    v.intro.is_some_and(|(s, e)| v.pos >= s && v.pos < e)
}

fn playlist_items(
    ui: &mut egui::Ui,
    list: &crate::playlist::Playlist,
    durations: &HashMap<String, f64>,
    current_duration: f64,
    reveal: bool,
    a: &mut Vec<Action>,
) {
    const ROW: f32 = 40.0;
    ui.spacing_mut().item_spacing.y = 2.0;
    let mut scroll = egui::ScrollArea::vertical().id_salt("playlist").auto_shrink([false, false]).min_scrolled_height(0.0);
    if reveal {
        let stride = ROW + ui.spacing().item_spacing.y;
        let offset = list.index as f32 * stride - (ui.available_height() - ROW) * 0.5;
        scroll = scroll.vertical_scroll_offset(offset.max(0.0));
    }
    scroll.show_rows(ui, ROW, list.files.len(), |ui, rows| {
        for i in rows {
            let (_, rect) = ui.allocate_space(Vec2::new(ui.available_width(), ROW));
            if !ui.is_rect_visible(rect) {
                continue;
            }
            let path = &list.files[i];
            let current = i == list.index;
            let seconds = if current {
                current_duration
            } else if let Some(&duration) = durations.get(path) {
                duration
            } else {
                a.push(Action::ProbeDuration(path.clone()));
                0.0
            };
            let time = if seconds > 0.0 { fmt_time(seconds, false) } else { "—".into() };
            let name = file_name(path);
            let cy = rect.center().y;
            let marker = Pos2::new(rect.left() + 17.0, cy);
            if current {
                ui.painter().rect_filled(rect, CornerRadius::same(10), accent(0.14));
                play_glyph(ui.painter(), marker, 14.0, false, ACCENT_TEXT);
                ui.interact(rect, id("playlist_current"), Sense::hover()).on_hover_text(path);
            } else {
                let open = rect.with_max_x(rect.right() - 34.0);
                let row = hit(ui, open, &format!("playlist_open_{i}")).on_hover_text(path);
                row.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{name} · {time}")));
                if row.clicked() {
                    a.push(Action::OpenItem(i));
                }
                ui.painter().text(marker, Align2::CENTER_CENTER, i + 1, regular(12.0), faint());
                let remove = Rect::from_center_size(rect.right_center() - Vec2::new(17.0, 0.0), Vec2::splat(28.0));
                let x = hit(ui, remove, &format!("playlist_remove_{i}")).on_hover_text("Remove from playlist");
                x.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Remove {name} from playlist")));
                draw_icon(ui.painter(), Ico::Close, remove.center(), 13.0, if x.hovered() { TEXT } else { faint() });
                if x.clicked() {
                    a.push(Action::RemoveItem(i));
                }
            }
            let p = ui.painter();
            let right = rect.right() - 40.0;
            let x = rect.left() + 34.0;
            let color = if current { ACCENT_TEXT } else { TEXT };
            let duration = p.text(Pos2::new(right, cy), Align2::RIGHT_CENTER, time, mono(12.0), if current { ACCENT_TEXT } else { dim() });
            let title = elided(p, &name, medium(13.5), color, right - x - duration.width().max(55.0) - 10.0);
            place(p, title, x, cy, color);
        }
    });
}

fn playlist_menu(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    use crate::playlist::Repeat;
    let list = &v.playlist;
    if list.files.len() > 1 {
        if item(ui, ic::PREV, "Previous file", "PgUp", list.neighbour(-1).is_some()) {
            a.push(Action::Prev);
        }
        if item(ui, ic::NEXT, "Next file", "PgDn", list.neighbour(1).is_some()) {
            a.push(Action::Next);
        }
        if item(ui, ic::FOLDER, "Playlist", "", true) {
            a.push(Action::TogglePlaylistPanel);
        }
        if check(ui, list.shuffled(), "Shuffle", "", true) {
            a.push(Action::Shuffle);
        }
    }
    if v.has_media {
        submenu(ui, "", "Repeat", |ui| {
            for (mode, label) in [(Repeat::Off, "Off"), (Repeat::One, "One"), (Repeat::All, "All")] {
                if check(ui, mode == list.repeat, label, "", true) {
                    a.push(Action::Repeat(mode));
                }
            }
        });
    }
}

fn navigation_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    for (label, d, sc) in [("Forward 5 seconds", 5.0, "→"), ("Back 5 seconds", -5.0, "←"), ("Forward 30 seconds", 30.0, "Ctrl+→"), ("Back 30 seconds", -30.0, "Ctrl+←")] {
        if item(ui, "", label, sc, v.seekable) {
            a.push(Action::SeekBy(d));
        }
    }
    if item(ui, "", "Go to start", "Home", v.seekable) {
        a.push(Action::SeekTo(0.0));
    }
    if item(ui, "", "Go to time…", "Ctrl+G", v.seekable) {
        a.push(Action::GoToTime);
    }
    for (next, label, key) in [(false, "Previous frame", ","), (true, "Next frame", ".")] {
        if item(ui, "", label, key, v.seekable) {
            a.push(Action::StepFrame(next));
        }
    }
    let label = match v.ab_loop {
        crate::AbLoop::Off => "Set loop start (A)",
        crate::AbLoop::Start(_) => "Set loop end (B)",
        crate::AbLoop::Active(..) => "Clear A–B loop",
    };
    if item(ui, "", label, "L", v.seekable) {
        a.push(Action::CycleLoop);
    }
    if let Some(marks) = &v.bookmarks {
        ui.separator();
        if item(ui, ic::BOOKMARK, "Add bookmark", "Ctrl+B", v.seekable) {
            a.push(Action::Bookmark(None));
        }
        if !marks.is_empty() {
            submenu(ui, "", "Bookmarks", |ui| {
                egui::ScrollArea::vertical().max_height(230.0).show(ui, |ui| {
                    for &ms in marks {
                        let time = ms as f64 / 1000.0;
                        ui.horizontal(|ui| {
                            if item(ui, "", &format!("{}.{:03}", fmt_time(time, false), ms % 1000), "", v.seekable) {
                                a.push(Action::SeekTo(time));
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("Remove").clicked() {
                                    a.push(Action::Bookmark(Some(ms)));
                                }
                            });
                        });
                    }
                });
            });
        }
    }
}

fn play_item(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    let (icon, label) = if v.finished {
        (ic::REFRESH, "Replay")
    } else if v.paused {
        (ic::PLAY, "Play")
    } else {
        (ic::PAUSE, "Pause")
    };
    if item(ui, icon, label, "Space", true) {
        a.push(Action::TogglePause);
    }
}

fn audio_tracks(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    for (i, label) in &v.audio_tracks {
        if check(ui, v.audio_track == Some(*i), label, "", true) {
            a.push(Action::SetAudioTrack(*i));
        }
    }
}

fn playback_menu(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    menu_setup(ui);
    if v.has_media {
        play_item(ui, v, a);
        if intro_active(v) && item(ui, ic::NEXT, "Skip intro", "", true) {
            a.push(Action::SkipIntro);
        }
        if item(ui, ic::STOP, "Stop", "S", true) {
            a.push(Action::Stop);
        }
        if v.seekable {
            submenu(ui, "", "Navigation", |ui| scroll_menu(ui, |ui| navigation_items(ui, v, a)));
            if !v.chapters.is_empty() {
                submenu(ui, ic::BOOKMARK, "Chapters", |ui| chapter_items(ui, v, a));
            }
            submenu(ui, "", &format!("Speed · {}", fmt_speed(v.speed)), |ui| speed_items(ui, v, a));
        }
        if v.audio_tracks.len() > 1 {
            submenu(ui, "", "Audio track", |ui| audio_tracks(ui, v, a));
        }
        if item(ui, "", "Screenshot", "Ctrl+S", true) {
            a.push(Action::Screenshot);
        }
        ui.separator();
        playlist_menu(ui, v, a);
    }
    if check(ui, v.autoplay, "Auto-play next file", "", true) {
        a.push(Action::ToggleAutoplay);
    }
}

fn speed_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    ui.set_width(240.0);
    ui.add_enabled_ui(v.seekable, |ui| {
        let mut sp = v.speed as f32;
        slider(ui, "Speed", &mut sp, 0.25..=4.0, 1.0, &|x| fmt_speed(x as f64));
        if (sp as f64 - v.speed).abs() > 0.02 {
            a.push(Action::SetSpeed((sp as f64 * 20.0).round() / 20.0));
        }
    });
    ui.separator();
    for &s in SPEEDS {
        let sc = if (s - 1.0).abs() < 1e-3 { "Backspace" } else { "" };
        if check(ui, (v.speed - s).abs() < 1e-3, &if (s - 1.0).abs() < 1e-3 { "Normal".to_string() } else { fmt_speed(s) }, sc, v.seekable) {
            a.push(Action::SetSpeed(s));
        }
    }
}

fn subtitle_tracks(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    if check(ui, v.sub == SubSel::Off, "Off", "", v.has_media) {
        a.push(Action::SetSub(SubSel::Off));
    }
    for (sel, label) in &v.sub_tracks {
        if check(ui, v.sub == *sel, label, "", true) {
            a.push(Action::SetSub(sel.clone()));
        }
    }
}

fn sub_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    subtitle_tracks(ui, v, a);
    if item(ui, ic::OPEN, "Load subtitle file…", "", v.has_media) {
        a.push(Action::LoadSubFile);
    }
}

fn sync_item(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    match v.sync_progress {
        Some(p) => {
            if item(ui, "", &format!("Syncing… {:.0}%  (cancel)", p * 100.0), "", true) {
                a.push(Action::CancelSync);
            }
        }
        None => {
            let hint = if v.sub_can_sync { "" } else { "needs text subtitles and audio" };
            if item(ui, "", "Sync to audio", hint, v.sub_can_sync) {
                a.push(Action::SyncSubs);
            }
        }
    }
    if v.synced.is_some() && item(ui, "", "Undo sync", "", true) {
        a.push(Action::UndoSync);
    }
}

fn chapter_index(chapters: &[(f64, String)], t: f64) -> Option<usize> {
    chapters.iter().rposition(|c| c.0 <= t + 0.25)
}

fn chapter_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    let cur = chapter_index(&v.chapters, v.pos);
    for (i, (t, title)) in v.chapters.iter().enumerate() {
        if check(ui, cur == Some(i), title, &fmt_time(*t, v.duration >= 3600.0), true) {
            a.push(Action::SeekTo(*t));
        }
    }
}

fn fps_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    menu_heading(ui, "TARGET FRAME RATE");
    if check(ui, v.fps_auto, &format!("Match display · {:.0} Hz", v.display_fps), "", true) {
        a.push(Action::TargetFps(None));
    }
    for &f in FIXED_FPS {
        let above = (f as f64) > v.display_fps + 1.0;
        let on = !v.fps_auto && (v.settings.target.fps - f as f64).abs() < 0.01;
        let sc = if above { "above display" } else { "" };
        if check(ui, on, &format!("{f} fps"), sc, !above) {
            a.push(Action::TargetFps(Some(f)));
        }
    }
}

// Selecting the current preset is meaningful too: it exits Compare or bypass.
fn picture_presets(ui: &mut egui::Ui, current: &str, a: &mut Vec<Action>) {
    for &preset in PICTURE_PRESETS {
        if check(ui, current == preset.name, preset.name, "", true) {
            a.push(Action::PicturePreset(preset));
        }
    }
}

fn audio_profiles(ui: &mut egui::Ui, current: &DspParams, a: &mut Vec<Action>) {
    for (name, profile) in dsp::PROFILES {
        if check(ui, current == profile, name, "", true) {
            a.push(Action::Dsp(profile.clone()));
        }
    }
}

fn eq_presets(ui: &mut egui::Ui, current: &DspParams, a: &mut Vec<Action>) {
    let selected = dsp::preset_name(&current.eq);
    for (name, gains) in dsp::PRESETS {
        if check(ui, selected == *name, name, "", true) {
            a.push(Action::Dsp(DspParams { eq: *gains, ..current.clone() }));
        }
    }
}

fn output_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    // Only enumerate devices when the output picker is actually open.
    type Outputs = (Instant, Option<Arc<Vec<(String, String)>>>);
    let key = id("output_devices");
    let cached = ui.ctx().data(|d| d.get_temp::<Outputs>(key));
    let list = if let Some((_, list)) = cached.filter(|(when, _)| when.elapsed() < Duration::from_secs(2)) {
        list
    } else {
        let list = crate::audio::AudioOut::outputs().ok().map(Arc::new);
        ui.ctx().data_mut(|d| d.insert_temp(key, (Instant::now(), list.clone())));
        list
    };
    let Some(list) = list else {
        ui.label("Cannot list audio outputs");
        if ui.button("Retry").clicked() {
            ui.ctx().data_mut(|d| d.remove::<Outputs>(key));
        }
        return;
    };
    if check(ui, v.output.0.is_empty() && !v.output.1.is_empty(), "System default", "", true) {
        a.push(Action::SelectOutput(String::new()));
    }
    for (id, name) in list.iter() {
        if check(ui, v.output.0 == *id, name, "", true) {
            a.push(Action::SelectOutput(id.clone()));
        }
    }
}

const WINDOW_HEIGHTS: &[u32] = &[0, 720, 1080, 1440, 2160];

pub fn window_size_label(height: u32) -> String {
    if height == 0 {
        "Real size".into()
    } else {
        format!("{height}p")
    }
}

fn window_size_items(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    for h in WINDOW_HEIGHTS {
        if check(ui, v.window_height == *h, &window_size_label(*h), "", true) {
            a.push(Action::SetWindowHeight(*h));
        }
    }
}

fn transform_menu(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    let Some(mut g) = v.geometry else { return };
    submenu(ui, "", "Rotate, zoom & crop", |ui| {
        if item(ui, "", "Rotate right", "", true) {
            g.turns = (g.turns + 1) % 4;
        }
        if item(ui, "", "Rotate left", "", true) {
            g.turns = (g.turns + 3) % 4;
        }
        submenu(ui, "", &format!("Zoom · {}%", g.zoom), |ui| {
            for zoom in [100, 110, 125, 150, 175, 200] {
                if check(ui, g.zoom == zoom, &format!("{zoom}%"), "", true) {
                    g.zoom = zoom;
                }
            }
        });
        submenu(ui, "", "Crop", |ui| {
            if check(ui, g.auto_trim.is_some(), "Auto remove black bars", "", true) {
                g.auto_trim = g.auto_trim.is_none().then_some((0, 0));
                g.crop = None;
            }
            for (label, crop) in [
                ("Original", None),
                ("16:9", Some((16, 9))),
                ("4:3", Some((4, 3))),
                ("2.39:1", Some((239, 100))),
                ("1:1", Some((1, 1))),
            ] {
                if check(ui, g.auto_trim.is_none() && g.crop == crop, label, "", true) {
                    g.auto_trim = None;
                    g.crop = crop;
                }
            }
        });
        if item(ui, "", "Reset view", "", true) {
            a.push(Action::SetGeometry(None));
        } else if Some(g) != v.geometry {
            a.push(Action::SetGeometry(Some(g)));
        }
    });
}

fn view_menu(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    menu_setup(ui);
    if check(ui, v.fullscreen, "Fullscreen", "F", true) {
        a.push(Action::ToggleFullscreen);
    }
    if check(ui, v.distraction_free, "Distraction-free mode", "", true) {
        a.push(Action::ToggleDistractionFree);
    }
    if check(ui, v.mini, "Mini player", "Ctrl+M", true) {
        a.push(Action::ToggleMini);
    }
    if check(ui, v.on_top, "Always on top", "T", true) {
        a.push(Action::ToggleOnTop);
    }
    if check(ui, v.lock_aspect, "Lock to video shape", "", true) {
        a.push(Action::ToggleLockAspect);
    }
    if item(ui, "", "Fit window to video", "", v.has_media) {
        a.push(Action::FitToVideo);
    }
    submenu(ui, "", &format!("Window size · {}", window_size_label(v.window_height)), |ui| window_size_items(ui, v, a));
    transform_menu(ui, v, a);
    ui.separator();
    if check(ui, v.show_stats, "Statistics", "Tab", true) {
        a.push(Action::ToggleStats);
    }
}

fn help_menu(ui: &mut egui::Ui, a: &mut Vec<Action>) {
    menu_setup(ui);
    if item(ui, ic::KEYBOARD, "Keyboard shortcuts", "F1", true) {
        a.push(Action::Shortcuts);
    }
    if item(ui, ic::INFO, "About Motio", "", true) {
        a.push(Action::About);
    }
}

fn context_menu(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    menu_setup(ui);
    if !v.has_media {
        if item(ui, ic::OPEN, "Open file…", "Ctrl+O", true) {
            a.push(Action::OpenDialog);
        }
        return;
    }
    play_item(ui, v, a);
    if v.seekable && !v.chapters.is_empty() {
        submenu(ui, ic::BOOKMARK, "Chapters", |ui| chapter_items(ui, v, a));
    }
    if item(ui, "", "Screenshot", "Ctrl+S", true) {
        a.push(Action::Screenshot);
    }
    ui.separator();
    if check(ui, v.mini, "Mini player", "Ctrl+M", true) {
        a.push(Action::ToggleMini);
    }
    if check(ui, v.fullscreen, "Fullscreen", "F", true) {
        a.push(Action::ToggleFullscreen);
    }
}

// ---------------------------------------------------------------- Ui

impl Ui {
    pub fn new(window: &Window, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        install_style(&ctx);
        let state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let renderer = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        let logo = ctx.load_texture(
            "motio-mark",
            egui::ColorImage::from_rgba_unmultiplied([128, 128], include_bytes!("../assets/mark128.rgba")),
            egui::TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..egui::TextureOptions::LINEAR },
        );
        Self {
            logo,
            tmdb_logo: None,
            browser: browser::Browser::default(),
            browsing: false,
            in_player: false,
            ctx,
            state,
            renderer,
            prims: vec![],
            textures_free: vec![],
            ppp: window.scale_factor() as f32,
            repaint_after: Duration::ZERO,
            last_activity: Instant::now(),
            toast: None,
            vol_seen: None,
            vol_changed: None,
            vol_drag: false,
            scrub: None,
            sheet: None,
            reveal_playlist: false,
            tab: Tab::Library,
            other_tab: Tab::Video,
            tmdb: tmdb::Editor::default(),
            show_about: false,
            show_keys: false,
            show_url: false,
            url: String::new(),
            folder_notice: None,
            time_input: None,
            thumbs: HashMap::new(),
            previews: vec![],
            preview_want: None,
            last_want: -1.0,
            sub_tex: HashMap::new(),
        }
    }

    /// Feed a window event to egui. Pointer activity reveals hidden controls.
    pub fn on_event(&mut self, window: &Window, event: &winit::event::WindowEvent) {
        use winit::event::WindowEvent as E;
        if matches!(event, E::CursorMoved { .. } | E::MouseInput { .. } | E::MouseWheel { .. }) {
            self.last_activity = Instant::now();
        }
        if self.state.on_window_event(window, event).repaint && !matches!(event, E::RedrawRequested) {
            window.request_redraw();
        }
    }

    /// Short on-screen message.
    pub fn toast(&mut self, text: impl Into<String>) {
        self.toast = Some((text.into(), String::new(), Instant::now()));
    }

    /// On-screen message with a dimmer detail ("Interpolation on", "24 → 60 fps").
    pub fn toast2(&mut self, title: impl Into<String>, detail: impl Into<String>) {
        self.toast = Some((title.into(), detail.into(), Instant::now()));
    }

    /// The Audio tab is on screen (it shows a live spectrum).
    pub fn audio_tab_open(&self) -> bool {
        self.sheet == Some(Sheet::Settings) && self.tab == Tab::Audio
    }

    pub fn toggle_settings(&mut self) {
        self.set_sheet((self.sheet != Some(Sheet::Settings)).then_some(Sheet::Settings));
    }

    fn set_sheet(&mut self, sheet: Option<Sheet>) {
        if sheet != Some(Sheet::Settings) {
            self.tmdb.reset(&self.ctx);
        }
        self.sheet = sheet;
    }

    pub fn show_shortcuts(&mut self) {
        self.show_keys = true;
    }

    pub fn open_url_dialog(&mut self) {
        self.show_url = true;
    }

    pub fn folder_notice(&mut self, reason: &'static str) {
        self.folder_notice = Some(reason);
    }

    pub fn go_to_time(&mut self) {
        self.time_input = Some(String::new());
    }

    /// A text field has the keyboard: the player's shortcuts must stay quiet.
    pub fn wants_keyboard(&self) -> bool {
        self.show_url || self.time_input.is_some()
            || self.tmdb.focused(&self.ctx)
            || (self.browsing && !self.in_player && (self.browser.typing() || self.browser.modal()))
    }

    pub fn browsing(&self) -> bool {
        self.browsing
    }

    pub fn open_library(&mut self) {
        self.set_sheet(None);
        self.browsing = true;
        self.ctx.request_repaint();
    }

    pub fn reset_library(&mut self) {
        self.browser.reset();
        self.open_library();
    }

    /// Home-screen thumbnail for `path` (RGBA).
    pub fn set_thumb(&mut self, path: &str, w: usize, h: usize, rgba: &[u8]) {
        let img = egui::ColorImage::from_rgba_unmultiplied([w, h], rgba);
        let tex = self.ctx.load_texture(format!("thumb:{path}"), img, egui::TextureOptions::LINEAR);
        self.thumbs.insert(path.to_string(), tex);
    }

    pub fn retain_thumbs(&mut self, recent: &[String]) {
        self.thumbs.retain(|p, _| recent.contains(p));
    }

    /// A seek preview frame decoded at `t` seconds.
    pub fn add_preview(&mut self, t: f64, w: usize, h: usize, rgba: &[u8]) {
        let img = egui::ColorImage::from_rgba_unmultiplied([w, h], rgba);
        let tex = self.ctx.load_texture(format!("prev:{t:.3}"), img, egui::TextureOptions::LINEAR);
        match self.previews.binary_search_by(|p| p.0.total_cmp(&t)) {
            Ok(i) => self.previews[i].1 = tex,
            Err(i) => self.previews.insert(i, (t, tex)),
        }
        if self.previews.len() > 160 {
            // keep the spread: drop the entry closest to its neighbour
            let i = (1..self.previews.len() - 1)
                .min_by(|&a, &b| {
                    let gap = |i: usize| self.previews[i + 1].0 - self.previews[i - 1].0;
                    gap(a).total_cmp(&gap(b))
                })
                .unwrap_or(0);
            let _ = self.previews.remove(i);
        }
    }

    pub fn clear_previews(&mut self) {
        self.previews.clear();
        self.preview_want = None;
        self.last_want = -1.0;
    }

    /// The time the user is hovering on the seek bar, if a preview is needed.
    pub fn take_preview_want(&mut self) -> Option<f64> {
        self.preview_want.take()
    }

    /// Frosted regions for the renderer, in physical pixels.
    pub fn blur_regions(&self) -> Vec<[f32; 6]> {
        let k = self.ppp;
        FROST.with(|f| f.borrow().iter().map(|(r, rad, a)| [r.left() * k, r.top() * k, r.width() * k, r.height() * k, rad * k, *a]).collect())
    }

    /// Esc: close the topmost UI layer. Returns false if nothing was open.
    pub fn escape(&mut self) -> bool {
        if egui::Popup::is_any_open(&self.ctx) {
            return true; // egui closes it itself
        }
        if self.folder_notice.take().is_some() {
            return true;
        }
        if self.time_input.take().is_some() {
            return true;
        }
        if self.show_about || self.show_keys || self.show_url {
            self.show_about = false;
            self.show_keys = false;
            self.show_url = false;
            return true;
        }
        if self.sheet.is_some() {
            self.set_sheet(None);
            return true;
        }
        self.browsing && !self.in_player && self.browser.escape()
    }

    /// Run the UI for this frame; returns what the user asked for.
    pub fn run(&mut self, window: &Window, view: &View, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Action> {
        if view.has_media && !self.in_player {
            self.browser.release_art();
        }
        if view.has_media != self.in_player {
            // Remember independent selections on Home/Library and in the player.
            std::mem::swap(&mut self.tab, &mut self.other_tab);
            self.tmdb.reset(&self.ctx);
            self.in_player = view.has_media;
        }
        let mut input = self.state.take_egui_input(window);
        // The player owns the keyboard (Space, arrows, Tab…); egui only gets Esc
        // to close menus, unless a text field is open.
        if !self.wants_keyboard() {
            input.events.retain(|e| !matches!(e, egui::Event::Key { key, .. } if *key != egui::Key::Escape));
        }
        let mut actions = vec![];
        let ctx = self.ctx.clone();
        let mut out = ctx.run_ui(input, |ui| self.build(ui, view, &mut actions));
        self.repaint_after = out.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |v| v.repaint_delay);
        self.state.handle_platform_output(window, out.platform_output);
        self.ppp = out.pixels_per_point;
        self.prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        for (id, deltas) in &out.textures_delta.set {
            for delta in deltas {
                self.renderer.update_texture(device, queue, *id, delta);
            }
        }
        self.textures_free.extend(out.textures_delta.free.iter().copied());
        out.textures_delta.clear();
        actions.retain(|a| match a {
            Action::ShowLibrary => {
                self.open_library();
                false
            }
            Action::LibraryHome => {
                self.browsing = false;
                self.ctx.request_repaint();
                false
            }
            Action::ToggleSettingsPanel => {
                self.toggle_settings();
                false
            }
            Action::TogglePlaylistPanel => {
                self.set_sheet((self.sheet != Some(Sheet::Playlist)).then_some(Sheet::Playlist));
                self.reveal_playlist = self.sheet.is_some();
                false
            }
            Action::About => {
                self.show_about = true;
                false
            }
            Action::MetadataChanged => {
                self.browser.release_art();
                true
            }
            Action::Shortcuts => {
                self.show_keys = true;
                false
            }
            Action::OpenUrlDialog => {
                self.show_url = true;
                false
            }
            _ => true,
        });
        actions
    }

    /// Paint the UI on top of the already-rendered video.
    pub fn paint(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, size: [u32; 2]) {
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: size, pixels_per_point: self.ppp };
        let cmds = self.renderer.update_buffers(device, queue, encoder, &self.prims, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            self.renderer.render(&mut pass.forget_lifetime(), &self.prims, &screen);
        }
        queue.submit(cmds);
        for id in self.textures_free.drain(..) {
            self.renderer.free_texture(&id);
        }
    }

    fn deck_rect(&self, screen: Rect, v: &View) -> Rect {
        let m = if screen.width() < 720.0 { 14.0 } else { 22.0 };
        let right = if self.sheet.is_some() && screen.width() > SHEET_W + 420.0 { screen.right() - SHEET_W - 32.0 } else { screen.right() - m };
        Rect::from_min_max(Pos2::new(screen.left() + m, screen.bottom() - 10.0 - DECK_H), Pos2::new(right, screen.bottom() - 10.0))
            .translate(Vec2::new(0.0, if v.mini { 4.0 } else { 0.0 }))
    }

    fn build(&mut self, ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
        FROST.with(|f| f.borrow_mut().clear());
        let ctx = ui.ctx().clone();
        let screen = ctx.content_rect();
        let fs = v.fullscreen;
        let pointer = ctx.input(|i| i.pointer.hover_pos());
        let popup = egui::Popup::is_any_open(&ctx);
        let idle = self.last_activity.elapsed() > HIDE_AFTER;
        let modal = self.show_about || self.show_keys || self.show_url || self.time_input.is_some() || self.folder_notice.is_some();

        // volume display when the level changes by key or wheel
        let vol = (v.volume, v.muted);
        if self.vol_seen.is_some_and(|s| s != vol) && !self.vol_drag {
            self.vol_changed = Some(Instant::now());
        }
        self.vol_seen = Some(vol);

        if self.sheet == Some(Sheet::Playlist) && (!v.has_media || v.playlist.files.is_empty()) {
            self.sheet = None;
        }
        let deck = self.deck_rect(screen, v);
        let title = Rect::from_min_size(screen.min, Vec2::new(screen.width(), TITLE_H));
        let over_chrome = pointer.is_some_and(|p| title.contains(p) || deck.expand(10.0).contains(p))
            && (!v.distraction_free || ctx.input(|i| i.pointer.any_down()));
        let show = !v.has_media || v.paused || !idle || over_chrome || popup || modal || self.scrub.is_some() || self.sheet.is_some();
        let alpha = ctx.animate_value_with_time(id("chrome"), if show { 1.0 } else { 0.0 }, 0.22);

        if !v.has_media {
            ui.painter().rect_filled(screen, 0.0, HOME_BG);
        }
        self.video_area(ui, v, screen, a);

        if v.has_media && alpha > 0.01 {
            // scrims keep the chrome readable over bright video
            let p = ui.painter();
            p.add(gradient(Rect::from_min_size(screen.min, Vec2::new(screen.width(), 150.0)), black(0.62 * alpha), black(0.0)));
            p.add(gradient(Rect::from_min_max(Pos2::new(screen.left(), screen.bottom() - 220.0), screen.max), black(0.0), black(0.72 * alpha)));
        }
        if !v.has_media {
            if self.browsing {
                self.browser.show(ui, v, screen, a);
            } else {
                self.home(ui, v, screen, a);
            }
        }
        self.browser.preview.end_frame();
        if v.has_media {
            self.subtitles(ui, v, screen, deck, alpha);
        }
        if alpha > 0.01 {
            ui.scope(|ui| {
                ui.set_opacity(alpha);
                self.title_bar(ui, v, title, a);
                if v.has_media {
                    self.control_deck(ui, v, deck, screen, a);
                }
            });
        }
        if v.has_media && !v.distraction_free && !v.mini && intro_active(v) {
            self.skip_intro_button(ui, deck, a);
        }
        if v.has_media && !v.distraction_free && alpha < 0.99 && v.duration > 0.0 {
            // immersive: a hairline of progress
            let p = ui.painter();
            let line = Rect::from_min_max(Pos2::new(screen.left(), screen.bottom() - 3.0), screen.max);
            p.rect_filled(line, 0.0, white(0.18 * (1.0 - alpha)));
            let f = (v.pos / v.duration).clamp(0.0, 1.0) as f32;
            p.rect_filled(line.with_max_x(line.left() + line.width() * f), 0.0, accent(1.0 - alpha));
        }
        if let Some(sheet) = self.sheet {
            self.side_sheet(&ctx, v, screen, a, sheet);
        }
        if v.show_stats && v.has_media {
            stats_card(&ctx, v, screen, alpha);
        }
        self.osd(&ctx, v, screen);
        self.dialogs(&ctx, v, a);
        if !fs && !v.maximized {
            resize_edges(&ctx, screen, a);
        }

        // Hide the cursor over playing video once the mouse rests.
        if v.has_media && !v.paused && idle && !over_chrome && !popup && self.sheet.is_none() && !modal
            && !v.connecting && !v.buffering && v.media_error.is_none()
        {
            ctx.set_cursor_icon(CursorIcon::None);
        }
    }

    /// Subtitles over the video: text with an outline, bitmaps (PGS, VobSub)
    /// placed from their canvas. Both rise above the controls when shown.
    fn subtitles(&mut self, ui: &mut egui::Ui, v: &View, screen: Rect, deck: Rect, chrome: f32) {
        let live: std::collections::HashSet<u64> = v.sub_now.iter().map(|e| e.id).collect();
        self.sub_tex.retain(|k, _| live.contains(&k.0));
        if v.sub_now.is_empty() {
            return;
        }
        let ctx = ui.ctx().clone();
        let p = ui.painter().clone();
        let (vw, vh) = (v.video_size.0.max(1) as f32, v.video_size.1.max(1) as f32);
        let k = (screen.width() / vw).min(screen.height() / vh);
        let vid = Rect::from_center_size(screen.center(), Vec2::new(vw * k, vh * k));
        // how far the controls reach into the picture
        let lift = ((deck.top() - 14.0) - (vid.bottom() - vid.height() * 0.05)).min(0.0).abs() * chrome;

        let st = &v.sub_style;
        // raising the subtitles past the controls' reach needs no extra lift
        let lift = (lift - vid.height() * (st.pos - 0.05)).max(0.0);
        for top in [false, true] {
            let text: Vec<&str> = v.sub_now.iter().filter(|e| e.top == top && e.images.is_empty() && !e.text.is_empty()).map(|e| e.text.as_str()).collect();
            if text.is_empty() {
                continue;
            }
            let size = (vid.height() * 0.058 * st.size).clamp(12.0, 110.0);
            let y = if top {
                (vid.top() + vid.height() * 0.05).max(screen.top() + (TITLE_H + 8.0) * chrome)
            } else {
                vid.bottom() - vid.height() * st.pos - lift
            };
            draw_sub_text(&p, &text.join("\n"), st, size, vid.center().x, y, vid.width() * 0.86, top);
        }

        for e in v.sub_now.iter().filter(|e| !e.images.is_empty()) {
            let (cw, ch) = if e.canvas.0 > 0 && e.canvas.1 > 0 { (e.canvas.0 as f32, e.canvas.1 as f32) } else { (vw, vh) };
            // the canvas spans the picture's width; it may be taller (16:9
            // canvas over a cropped 2.39:1 picture) — then lines are kept inside
            let s = vid.width() / cw;
            let canvas = Rect::from_center_size(vid.center(), Vec2::new(cw * s, ch * s));
            for (i, im) in e.images.iter().enumerate() {
                let tex = self.sub_tex.entry((e.id, i)).or_insert_with(|| {
                    let img = egui::ColorImage::from_rgba_unmultiplied([im.w as usize, im.h as usize], &im.rgba);
                    ctx.load_texture(format!("sub{}_{i}", e.id), img, egui::TextureOptions::LINEAR)
                });
                let size = Vec2::new(im.w as f32, im.h as f32) * s * st.size;
                let at = canvas.min + Vec2::new(im.x as f32 + im.w as f32 / 2.0, im.y as f32 + im.h as f32) * s;
                let mut r = Rect::from_min_size(Pos2::new(at.x - size.x / 2.0, at.y - size.y), size);
                let max_bottom = vid.bottom() - vid.height() * (st.pos - 0.02).max(0.01) - lift;
                if st.pos > 0.06 || r.bottom() > max_bottom {
                    r = r.translate(Vec2::new(0.0, max_bottom - r.bottom()));
                }
                if r.top() < vid.top() {
                    r = r.translate(Vec2::new(0.0, vid.top() - r.top()));
                }
                p.image(tex.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
        }
    }

    // ---- video area: double click = fullscreen, wheel = volume, right
    // click = context menu. A single click does nothing (no accidental
    // pauses); Space or the play button pause.
    fn video_area(&mut self, ui: &mut egui::Ui, v: &View, screen: Rect, a: &mut Vec<Action>) {
        let r = ui.interact(screen, id("video"), Sense::click());
        if v.has_media && r.double_clicked() {
            a.push(Action::ToggleFullscreen);
        }
        if v.has_media && r.contains_pointer() {
            if let Some(step) = wheel_volume_step(ui.ctx()) {
                a.push(Action::VolumeBy(step));
            }
        }
        r.context_menu(|ui| scroll_menu(ui, |ui| context_menu(ui, v, a)));
    }

    // ---- title bar: logo, menus, file name, window buttons. Dragging it
    // moves the window; double click maximizes.
    fn title_bar(&mut self, ui: &mut egui::Ui, v: &View, bar: Rect, a: &mut Vec<Action>) {
        let fs = v.fullscreen;
        let drag = ui.interact(bar, id("titlebar"), Sense::click_and_drag());
        if !fs {
            if drag.double_clicked() {
                a.push(Action::ToggleMaximize);
            } else if drag.drag_started() {
                a.push(Action::DragWindow);
            }
        }
        let p = ui.painter().clone();

        // macOS-style traffic lights at the top right, in the window-button slots.
        let lights: &[(u8, &str)] = if fs {
            &[(2, "Exit fullscreen"), (0, "Close")]
        } else {
            &[(1, "Minimize"), (2, if v.maximized { "Restore" } else { "Maximize" }), (0, "Close")]
        };
        let first_light = bar.right() - 23.0 - (lights.len() - 1) as f32 * 24.0;
        let settings = Rect::from_center_size(Pos2::new(first_light - 40.0, bar.center().y), Vec2::splat(32.0));
        let button = deck_icon(ui, settings, Ico::Sliders, self.sheet == Some(Sheet::Settings), "w_settings");
        button.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Settings"));
        if button.on_hover_text("Settings  Ctrl+P").clicked() {
            a.push(Action::ToggleSettingsPanel);
        }

        let compact = bar.width() < 520.0;
        if !compact {
            let logo = Rect::from_center_size(Pos2::new(bar.left() + 25.0, bar.center().y), Vec2::splat(20.0));
            p.image(self.logo.id(), logo, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        let menus = bar.with_min_x(bar.left() + if compact { 8.0 } else { 44.0 }).with_max_x(settings.left() - 8.0);
        let used_right = ui.scope_builder(UiBuilder::new().max_rect(menus).layout(Layout::left_to_right(Align::Center)), |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.spacing_mut().button_padding = Vec2::new(10.0, 6.0);
                ui.spacing_mut().item_spacing.x = 2.0;
                ui.style_mut().visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, white(0.84));
                let mut entries = |ui: &mut egui::Ui| {
                    ui.menu_button("File", |ui| scroll_menu(ui, |ui| file_menu(ui, v, a)));
                    ui.menu_button("Playback", |ui| scroll_menu(ui, |ui| playback_menu(ui, v, a)));
                    ui.menu_button("View", |ui| scroll_menu(ui, |ui| view_menu(ui, v, a)));
                    ui.menu_button("Help", |ui| help_menu(ui, a)).response.rect.right()
                };
                if compact {
                    ui.menu_button("Menu", entries).response.rect.right()
                } else {
                    entries(ui)
                }
            }).inner
        }).inner;

        // window buttons: red close, yellow minimize, green maximize/fullscreen
        const LIGHT_SALTS: [&str; 3] = ["w_close", "w_min", "w_max"];
        const LIGHT_COLORS: [Color32; 3] = [
            Color32::from_rgb(255, 95, 86),
            Color32::from_rgb(254, 188, 46),
            Color32::from_rgb(40, 200, 64),
        ];
        for (i, &(kind, tip)) in lights.iter().enumerate() {
            let x = first_light + i as f32 * 24.0;
            let rect = Rect::from_center_size(Pos2::new(x, bar.center().y), Vec2::splat(26.0));
            let r = ui.interact(rect, id(LIGHT_SALTS[kind as usize]), Sense::click()).on_hover_text(tip);
            let p = ui.painter();
            let base = LIGHT_COLORS[kind as usize];
            p.circle_filled(rect.center(), 6.5, if r.hovered() { mix(base, Color32::WHITE, 0.14) } else { base });
            if r.hovered() {
                let c = rect.center();
                let st = Stroke::new(1.4, Color32::from_rgba_unmultiplied(45, 25, 20, 190));
                match kind {
                    0 => {
                        p.line_segment([c + Vec2::new(-3.0, -3.0), c + Vec2::new(3.0, 3.0)], st);
                        p.line_segment([c + Vec2::new(3.0, -3.0), c + Vec2::new(-3.0, 3.0)], st);
                    }
                    1 => {
                        p.line_segment([c + Vec2::new(-3.5, 0.0), c + Vec2::new(3.5, 0.0)], st);
                    }
                    _ => {
                        p.line_segment([c + Vec2::new(-3.5, 0.0), c + Vec2::new(3.5, 0.0)], st);
                        p.line_segment([c + Vec2::new(0.0, -3.5), c + Vec2::new(0.0, 3.5)], st);
                    }
                }
            }
            if r.clicked() {
                match kind {
                    0 => a.push(Action::Quit),
                    1 => a.push(Action::Minimize),
                    _ if fs => a.push(Action::ToggleFullscreen),
                    _ => a.push(Action::ToggleMaximize),
                }
            }
        }

        // file name, centred in the free space between menus and the buttons
        let free = bar.with_min_x(used_right + 16.0).with_max_x(settings.left() - 16.0);
        if free.width() > 60.0 {
            let name = if v.has_media { v.name.as_str() } else { "Motio" };
            let g = elided(&p, name, regular(13.0), white(0.66), free.width());
            let x = (bar.center().x - g.size().x / 2.0).clamp(free.left(), (free.right() - g.size().x).max(free.left()));
            p.galley(Pos2::new(x, bar.center().y - g.size().y / 2.0), g, white(0.66));
        }

    }

    /// Always visible while the opening plays, even when the controls are hidden.
    fn skip_intro_button(&mut self, ui: &mut egui::Ui, deck: Rect, a: &mut Vec<Action>) {
        let rect = Rect::from_min_size(Pos2::new(deck.right() - 124.0, deck.top() - 46.0), Vec2::new(122.0, 36.0));
        let r = hit(ui, rect, "skip_intro");
        let hov = ui.ctx().animate_bool_with_time(r.id, r.hovered(), 0.12);
        let p = ui.painter();
        p.rect(rect, CornerRadius::same(18), white(0.13 + 0.07 * hov), Stroke::new(1.0, white(0.2 + 0.1 * hov)), StrokeKind::Inside);
        let fg = Color32::WHITE;
        let g = p.layout_no_wrap("Skip intro".to_string(), medium(13.5), fg);
        let (icon_w, gap) = (16.0, 7.0);
        let left = rect.center().x - (icon_w + gap + g.size().x) / 2.0;
        draw_icon(p, Ico::Skip, Pos2::new(left + icon_w / 2.0, rect.center().y), 16.0, fg);
        place(p, g, left + icon_w + gap, rect.center().y, fg);
        if r.clicked() {
            a.push(Action::SkipIntro);
        }
    }

    // ---- the control deck: one glass row.
    // [−10][play][+30] time [timeline] −remain [fps][enhance] | mute vol captions mini full
    /// Controls over the bottom of the video, no panel: times above a
    /// full-width timeline, then one row of plain icons. Readability comes
    /// from the bottom scrim.
    fn control_deck(&mut self, ui: &mut egui::Ui, v: &View, deck: Rect, screen: Rect, a: &mut Vec<Action>) {
        const B: f32 = 34.0; // icon button hit box
        let p = ui.painter().clone();
        // swallow clicks on the control area so they don't pause the video
        let _ = ui.interact(deck, id("deck_bg"), Sense::click());

        // row 1: times
        let long = v.duration >= 3600.0;
        let shown_pos = self.scrub.unwrap_or(v.pos);
        let ty = deck.top() + 9.0;
        let g_now = p.layout_no_wrap(fmt_time(shown_pos, long), medium(13.0), TEXT);
        let total = if v.duration > 0.0 { fmt_time(v.duration, long) } else { "Live".to_owned() };
        let g_dur = p.layout_no_wrap(total, medium(13.0), white(0.72));
        place(&p, g_now, deck.left() + 2.0, ty, TEXT);
        place(&p, g_dur.clone(), deck.right() - 2.0 - g_dur.size().x, ty, white(0.72));
        let multiple = v.playlist.files.len() > 1;
        if multiple {
            let text = format!("Playlist  {} / {}", v.playlist.index + 1, v.playlist.files.len());
            let g = p.layout_no_wrap(text, medium(12.5), TEXT);
            let rect = Rect::from_center_size(Pos2::new(deck.center().x, ty), Vec2::new(g.size().x + 16.0, 22.0));
            let r = hit(ui, rect, "d_playlist");
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Playlist"));
            let color = if self.sheet == Some(Sheet::Playlist) { ACCENT_TEXT } else if r.hovered() { TEXT } else { white(0.8) };
            place(&p, g, rect.left() + 8.0, ty, color);
            if r.clicked() {
                a.push(Action::TogglePlaylistPanel);
            }
        }

        // row 3: controls (laid out before the timeline so its preview card
        // paints on top)
        let cy = deck.bottom() - B / 2.0;
        let sq = |x: f32| Rect::from_min_size(Pos2::new(x, cy - B / 2.0), Vec2::splat(B));
        let fps_label = if v.interp_on { format!("{:.0} fps", v.settings.target.fps) } else { "Original fps".to_string() };
        let g_fps = p.layout_no_wrap(fps_label, medium(13.5), TEXT);
        let fps_w = 8.0 + g_fps.size().x + 6.0 + 10.0 + 8.0;
        let g_speed = p.layout_no_wrap(fmt_speed(v.speed), medium(13.5), TEXT);
        let speed_w = 8.0 + g_speed.size().x + 8.0;
        let compact = self.sheet.is_some() || v.mini;
        let mut show_pip = self.sheet.is_none();
        let mut show_skip = v.seekable;
        let mut show_fps = !compact;
        let mut show_speed = v.seekable && !v.mini;
        let need = |pip: bool, skip: bool, fps: bool, speed: bool| {
            let transport = if multiple { 3.0 * B } else { B };
            transport + if skip { 2.0 * B } else { 0.0 } + B + 84.0 + if fps { fps_w + 4.0 } else { 0.0 } + if speed { speed_w + 4.0 } else { 0.0 } + 3.0 * B + if pip { B } else { 0.0 }
        };
        if need(show_pip, show_skip, show_fps, show_speed) > deck.width() {
            show_pip = false;
        }
        if need(show_pip, show_skip, show_fps, show_speed) > deck.width() {
            show_speed = false;
        }
        if need(show_pip, show_skip, show_fps, show_speed) > deck.width() {
            show_fps = false;
        }
        if need(show_pip, show_skip, show_fps, show_speed) > deck.width() {
            show_skip = false;
        }

        let neighbour = |ui: &mut egui::Ui, x, step, icon, salt: &str, name: &str| {
            let Some(i) = v.playlist.neighbour(step) else {
                draw_icon(ui.painter(), icon, sq(x).center(), 18.0, white(0.3));
                return false;
            };
            let r = deck_icon(ui, sq(x), icon, false, salt);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
            r.on_hover_ui(|ui| {
                ui.label(format!("{name} · {}", file_name(&v.playlist.files[i])));
            }).clicked()
        };
        let mut x = deck.left() - 8.0;
        if multiple {
            if neighbour(ui, x, -1, Ico::Previous, "d_prev", "Previous file") {
                a.push(Action::Prev);
            }
            x += B;
        }
        let r = hit(ui, sq(x), "d_play");
        let c = if r.hovered() { Color32::WHITE } else { white(0.92) };
        if v.finished {
            draw_icon(&p, Ico::Replay, sq(x).center(), 18.0, c);
        } else {
            play_glyph(&p, sq(x).center(), 17.0, !v.paused, c);
        }
        if r.clicked() {
            a.push(Action::TogglePause);
        }
        x += B;
        if multiple {
            if neighbour(ui, x, 1, Ico::Skip, "d_next", "Next file") {
                a.push(Action::Next);
            }
            x += B;
        }
        if show_skip {
            if deck_icon(ui, sq(x), Ico::Back10, false, "d_back").on_hover_text("Back 10 s").clicked() {
                a.push(Action::SeekBy(-10.0));
            }
            x += B;
            if deck_icon(ui, sq(x), Ico::Fwd30, false, "d_fwd").on_hover_text("Forward 30 s").clicked() {
                a.push(Action::SeekBy(30.0));
            }
            x += B;
        }
        // volume: the rail slides out while the pointer is over the speaker
        let mute = deck_icon(ui, sq(x), volume_ico(v.volume, v.muted), false, "d_mute");
        if mute.clicked() {
            a.push(Action::ToggleMute);
        }
        x += B;
        // At minimum width keep the volume slider clear of the right-hand controls.
        let rail_w = (deck.right() - 3.0 * B - x).clamp(0.0, 76.0);
        let zone = Rect::from_min_max(Pos2::new(x - B, cy - B / 2.0), Pos2::new(x + rail_w + 4.0, cy + B / 2.0));
        let near = ui.rect_contains_pointer(zone) || self.vol_drag;
        let open = ui.ctx().animate_bool_with_time(id("d_vol_open"), near, 0.15);
        if open > 0.01 && rail_w > 12.0 {
            let rail = Rect::from_min_max(Pos2::new(x + 2.0, cy - 10.0), Pos2::new(x + 2.0 + rail_w * open, cy + 10.0));
            let r = ui.interact(rail, id("d_vol"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::PointingHand);
            if let Some(pp) = r.interact_pointer_pos() {
                if r.dragged() || r.clicked() || r.is_pointer_button_down_on() {
                    a.push(Action::SetVolume(((pp.x - rail.left()) / rail_w).clamp(0.0, 1.0)));
                }
            }
            self.vol_drag = r.dragged() || r.is_pointer_button_down_on();
            let level = if v.muted { 0.0 } else { v.volume.min(1.0) };
            let track = Rect::from_min_size(Pos2::new(rail.left(), cy - 1.5), Vec2::new(rail.width(), 3.0));
            p.rect_filled(track, CornerRadius::same(2), white(0.25 * open));
            let fill_w = (rail_w * level).min(rail.width());
            p.rect_filled(track.with_max_x(track.left() + fill_w), CornerRadius::same(2), white(open));
            if open > 0.9 {
                p.circle_filled(Pos2::new(track.left() + fill_w, cy), 5.5, Color32::WHITE);
            }
        } else {
            self.vol_drag = false;
        }
        if ui.rect_contains_pointer(zone) {
            if let Some(step) = wheel_volume_step(ui.ctx()) {
                a.push(Action::VolumeBy(step));
            }
        }

        // right: speed, fps menu, enhance, captions, mini, fullscreen
        let mut rx = deck.right() + 8.0;
        rx -= B;
        if deck_icon(ui, sq(rx), if v.fullscreen { Ico::Unfull } else { Ico::Full }, false, "d_full").on_hover_text("Fullscreen  F").clicked() {
            a.push(Action::ToggleFullscreen);
        }
        if show_pip {
            rx -= B;
            if deck_icon(ui, sq(rx), Ico::Pip, v.mini, "d_mini").on_hover_text("Mini player  Ctrl+M").clicked() {
                a.push(Action::ToggleMini);
            }
        }
        rx -= B;
        let cc_on = v.sub != SubSel::Off;
        let r = deck_icon(ui, sq(rx), Ico::Captions, cc_on, "d_cc").on_hover_text("Subtitles  C");
        egui::Popup::menu(&r).align(egui::RectAlign::TOP_END).gap(10.0).show(|ui| {
            menu_setup(ui);
            menu_heading(ui, "SUBTITLES");
            sub_items(ui, v, a);
            ui.separator();
            sync_item(ui, v, a);
        });
        if let Some(pr) = v.sync_progress {
            // a thin ring of progress around the CC button while syncing
            let c = sq(rx).center();
            p.circle_stroke(c, 15.0, Stroke::new(2.0, white(0.15)));
            let n = 40;
            let pts: Vec<Pos2> = (0..=n)
                .map(|i| {
                    let t = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * pr.max(0.02) * i as f32 / n as f32;
                    c + Vec2::new(t.cos(), t.sin()) * 15.0
                })
                .collect();
            p.add(Shape::line(pts, Stroke::new(2.0, ACCENT)));
            ui.ctx().request_repaint();
        }
        rx -= B;
        let tip = if v.enhance_on { "Enhancement on  E" } else { "Enhancement off  E" };
        if deck_icon(ui, sq(rx), Ico::Sparkle, v.enhance_on, "d_enh").on_hover_text(tip).clicked() {
            a.push(Action::ToggleEnhance);
        }
        if show_fps {
            rx -= fps_w + 4.0;
            let rect = Rect::from_min_size(Pos2::new(rx, cy - 14.0), Vec2::new(fps_w, 28.0));
            let r = ui.interact(rect, id("d_fps"), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
            let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&r));
            if r.hovered() || open {
                p.rect_filled(rect, CornerRadius::same(8), white(0.1));
            }
            let fg = if v.interp_on { TEXT } else { white(0.72) };
            place(&p, g_fps.clone(), rect.left() + 8.0, cy, fg);
            // chevron
            let c = Pos2::new(rect.right() - 8.0 - 5.0, cy + 0.5);
            p.line(vec![c + Vec2::new(-4.0, -2.0), c + Vec2::new(0.0, 2.0), c + Vec2::new(4.0, -2.0)], Stroke::new(1.6, fg));
            egui::Popup::menu(&r).align(egui::RectAlign::TOP_END).gap(10.0).show(|ui| {
                menu_setup(ui);
                if check(ui, v.interp_on, "Frame interpolation", "I", true) {
                    a.push(Action::ToggleInterp);
                }
                ui.separator();
                fps_items(ui, v, a);
            });
        }

        if show_speed {
            rx -= speed_w + 4.0;
            let rect = Rect::from_min_size(Pos2::new(rx, cy - 14.0), Vec2::new(speed_w, 28.0));
            let r = ui.interact(rect, id("d_speed"), Sense::click()).on_hover_cursor(CursorIcon::PointingHand).on_hover_text("Speed  [ ]");
            let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&r));
            if r.hovered() || open {
                p.rect_filled(rect, CornerRadius::same(8), white(0.1));
            }
            let fg = if (v.speed - 1.0).abs() > 1e-3 { ACCENT_TEXT } else { white(0.72) };
            place(&p, g_speed.clone(), rect.left() + 8.0, cy, fg);
            egui::Popup::menu(&r).align(egui::RectAlign::TOP_END).gap(10.0).show(|ui| {
                menu_setup(ui);
                speed_items(ui, v, a);
            });
        }

        // row 2: timeline, full width
        let track = Rect::from_min_max(Pos2::new(deck.left(), deck.top() + 32.0 - 10.0), Pos2::new(deck.right(), deck.top() + 32.0 + 10.0));
        self.seek_bar(ui, v, track, screen, a);
    }

    fn seek_bar(&mut self, ui: &mut egui::Ui, v: &View, track: Rect, screen: Rect, a: &mut Vec<Action>) {
        if !v.seekable || v.duration <= 0.0 {
            self.scrub = None;
            let rail = Rect::from_center_size(track.center(), Vec2::new(track.width(), 3.0));
            ui.painter().rect_filled(rail, 2.0, white(0.2));
            if v.duration > 0.0 {
                ui.painter().rect_filled(rail.with_max_x(rail.left() + rail.width() * (v.pos / v.duration).clamp(0.0, 1.0) as f32), 2.0, ACCENT);
            }
            return;
        }
        let r = ui.interact(track, id("seek"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::PointingHand);
        let dur = v.duration.max(0.001);
        let t_at = |x: f32| (((x - track.left()) / track.width()).clamp(0.0, 1.0) as f64) * dur;
        if let Some(pp) = r.interact_pointer_pos() {
            if r.dragged() || r.is_pointer_button_down_on() {
                self.scrub = Some(t_at(pp.x));
            }
        }
        if r.drag_stopped() || r.clicked() {
            if let Some(pp) = r.interact_pointer_pos() {
                a.push(Action::SeekTo(t_at(pp.x)));
            }
            self.scrub = None;
        } else if !r.dragged() && !r.is_pointer_button_down_on() {
            self.scrub = None;
        }
        let hover_x = r.hover_pos().map(|h| h.x.clamp(track.left(), track.right()));
        let active = hover_x.is_some() || self.scrub.is_some();
        let thick = 4.0 + 2.0 * ui.ctx().animate_bool_with_time(id("seek_h"), active, 0.12);

        let pos = self.scrub.unwrap_or(v.pos).clamp(0.0, dur);
        let fx = |t: f64| track.left() + track.width() * (t / dur) as f32;
        let x_pos = fx(pos);
        let p = ui.painter();
        let cy = track.center().y;

        // chapter segments with 3 px gaps
        let mut bounds: Vec<f64> = v.chapters.iter().map(|c| c.0).filter(|&t| t > 0.5 && t < dur - 0.5).collect();
        bounds.insert(0, 0.0);
        bounds.push(dur);
        for w in bounds.windows(2) {
            let (x0, x1) = (fx(w[0]) + if w[0] > 0.0 { 1.5 } else { 0.0 }, fx(w[1]) - if w[1] < dur { 1.5 } else { 0.0 });
            if x1 <= x0 {
                continue;
            }
            let seg = Rect::from_min_max(Pos2::new(x0, cy - thick / 2.0), Pos2::new(x1, cy + thick / 2.0));
            let cr = CornerRadius::same((thick / 2.0) as u8);
            p.rect_filled(seg, cr, white(0.3));
            if let Some(hx) = hover_x.filter(|&hx| hx > x_pos && self.scrub.is_none()) {
                let h = seg.intersect(Rect::from_min_max(Pos2::new(x_pos, seg.top()), Pos2::new(hx, seg.bottom())));
                if h.width() > 0.0 {
                    p.rect_filled(h, cr, white(0.42));
                }
            }
            let played = seg.intersect(Rect::from_min_max(seg.min, Pos2::new(x_pos, seg.bottom())));
            if played.width() > 0.0 {
                p.rect_filled(played, cr, ACCENT);
            }
        }
        if let Some(marks) = &v.bookmarks {
            for &ms in marks {
                let t = ms as f64 / 1000.0;
                if t < dur {
                    p.circle_filled(Pos2::new(fx(t), cy), 2.5, TEXT);
                }
            }
        }
        let loop_marker = |t: f64| {
            p.vline(fx(t.clamp(0.0, dur)), (cy - 6.0)..=(cy + 6.0), Stroke::new(2.0, ACCENT_2));
        };
        match v.ab_loop {
            crate::AbLoop::Off => {}
            crate::AbLoop::Start(t) => loop_marker(t),
            crate::AbLoop::Active(start, end) => {
                loop_marker(start);
                loop_marker(end);
            }
        }
        // knob
        let knob = 6.0 + if active { 1.5 } else { 0.0 };
        p.circle_filled(Pos2::new(x_pos, cy), knob + 2.0, black(0.55));
        p.circle_filled(Pos2::new(x_pos, cy), knob, ACCENT);

        // hover marker + preview card (frame, time, chapter)
        let bubble_x = if self.scrub.is_some() { Some(x_pos) } else { hover_x };
        if let Some(bx) = bubble_x {
            if self.scrub.is_none() {
                p.rect_filled(Rect::from_center_size(Pos2::new(bx, cy), Vec2::new(2.0, 16.0)), CornerRadius::same(1), Color32::WHITE);
            }
            let t = t_at(bx);
            // ask for an exact frame when the nearest one we have is far off
            let near = self.previews.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()));
            let tol = (dur / 300.0).max(2.0);
            if near.is_none_or(|n| (n.0 - t).abs() > tol) && (t - self.last_want).abs() > tol / 2.0 {
                self.preview_want = Some(t);
                self.last_want = t;
            }
            let lp = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, id("bubble")));
            let gt = lp.layout_no_wrap(fmt_time(t, v.duration >= 3600.0), semibold(13.0), TEXT);
            let chap = chapter_index(&v.chapters, t).map(|i| v.chapters[i].1.clone());
            let img_w = 224.0;
            let img_h = 126.0;
            let w = img_w + 12.0;
            let has_img = near.is_some();
            let h = if has_img { 6.0 + img_h + 34.0 } else { 34.0 };
            let left = (bx - w / 2.0).clamp(screen.left() + 8.0, screen.right() - w - 8.0);
            let rect = Rect::from_min_size(Pos2::new(left, track.top() - 6.0 - h), Vec2::new(if has_img { w } else { gt.size().x + chap.as_ref().map(|_| 160.0).unwrap_or(0.0) + 24.0 }, h));
            glass_rect(&lp, rect, 14);
            let text_cy = rect.bottom() - 17.0;
            if let Some((_, tex)) = near {
                let img = Rect::from_min_size(rect.min + Vec2::new(6.0, 6.0), Vec2::new(img_w, img_h));
                let [tw, th] = tex.resolution();
                let (tw, th) = (tw as f32, th as f32);
                let (want, have) = (img_w / img_h, tw / th);
                let uv = if have > want {
                    let f = want / have;
                    Rect::from_min_max(Pos2::new((1.0 - f) / 2.0, 0.0), Pos2::new((1.0 + f) / 2.0, 1.0))
                } else {
                    let f = have / want;
                    Rect::from_min_max(Pos2::new(0.0, (1.0 - f) / 2.0), Pos2::new(1.0, (1.0 + f) / 2.0))
                };
                lp.rect_filled(img, CornerRadius::same(9), black(0.6));
                lp.add(egui::Shape::Rect(egui::epaint::RectShape::filled(img, CornerRadius::same(9), Color32::WHITE).with_texture(tex.id(), uv)));
            }
            place(&lp, gt.clone(), rect.left() + 10.0, text_cy, TEXT);
            if let Some(c) = chap {
                let max = rect.width() - gt.size().x - 30.0;
                let gc = elided(&lp, &c, regular(12.5), white(0.66), max);
                place(&lp, gc.clone(), rect.right() - 10.0 - gc.size().x, text_cy, white(0.66));
            }
        }
    }

    // ---- on-screen displays: message pill (top centre), volume (right).
    fn osd(&mut self, ctx: &egui::Context, v: &View, screen: Rect) {
        let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, id("osd")));
        if let Some((title, detail, t)) = &self.toast {
            let age = t.elapsed();
            if age > TOAST_FOR {
                self.toast = None;
            } else {
                ctx.request_repaint_after((TOAST_FOR - age).saturating_sub(Duration::from_millis(300)));
                let fade = (1.0 - (age.as_secs_f32() - (TOAST_FOR.as_secs_f32() - 0.3)).max(0.0) / 0.3).clamp(0.0, 1.0);
                let gt = p.layout_no_wrap(title.clone(), semibold(13.5), TEXT.gamma_multiply(fade));
                let gd = (!detail.is_empty()).then(|| p.layout_no_wrap(detail.clone(), regular(13.5), white(0.55 * fade)));
                let w = 16.0 + 8.0 + 10.0 + gt.size().x + gd.as_ref().map(|g| g.size().x + 10.0).unwrap_or(0.0) + 18.0;
                let top = if v.fullscreen { 40.0 } else { TITLE_H + 14.0 };
                let rect = Rect::from_center_size(Pos2::new(screen.center().x, screen.top() + top + 20.0), Vec2::new(w, 40.0));
                frost(rect, 20.0, fade);
                p.add(Shadow { offset: [0, 10], blur: 30, spread: 0, color: black(0.3 * fade) }.as_shape(rect, CornerRadius::same(20)));
                p.rect(rect, CornerRadius::same(20), glass().gamma_multiply(fade), Stroke::new(1.0, white(0.09 * fade)), StrokeKind::Inside);
                p.circle_filled(Pos2::new(rect.left() + 20.0, rect.center().y), 4.0, accent(fade));
                let mut x = rect.left() + 34.0;
                place(&p, gt.clone(), x, rect.center().y, TEXT);
                x += gt.size().x + 10.0;
                if let Some(gd) = gd {
                    place(&p, gd, x, rect.center().y, white(0.55));
                }
            }
        }
        if let Some(t) = self.vol_changed {
            let age = t.elapsed();
            if age > VOL_FOR || !v.has_media || v.distraction_free {
                self.vol_changed = None;
            } else {
                ctx.request_repaint_after((VOL_FOR - age).saturating_sub(Duration::from_millis(250)));
                let fade = (1.0 - (age.as_secs_f32() - (VOL_FOR.as_secs_f32() - 0.25)).max(0.0) / 0.25).clamp(0.0, 1.0);
                let rect = Rect::from_center_size(Pos2::new(screen.right() - 40.0 - 24.0, screen.center().y), Vec2::new(48.0, 196.0));
                frost(rect, 24.0, fade);
                p.rect(rect, CornerRadius::same(24), glass().gamma_multiply(fade), Stroke::new(1.0, white(0.09 * fade)), StrokeKind::Inside);
                let rail = Rect::from_min_max(Pos2::new(rect.center().x - 3.0, rect.top() + 18.0), Pos2::new(rect.center().x + 3.0, rect.bottom() - 40.0));
                p.rect_filled(rail, CornerRadius::same(3), white(0.2 * fade));
                let lvl = if v.muted { 0.0 } else { v.volume.min(1.0) };
                p.rect_filled(rail.with_min_y(rail.bottom() - rail.height() * lvl), CornerRadius::same(3), if v.volume > 1.0 { mix(Color32::WHITE, ACCENT, ((v.volume - 1.0) * 2.0).min(1.0)).gamma_multiply(fade) } else { white(fade) });
                let label = if v.muted { "Mute".to_string() } else { format!("{:.0}", v.volume * 100.0) };
                p.text(Pos2::new(rect.center().x, rect.bottom() - 21.0), Align2::CENTER_CENTER, label, semibold(12.0), white(fade));
            }
        }
    }

    // ---- home: continue watching, recent files, open buttons.
    fn home(&mut self, ui: &mut egui::Ui, v: &View, screen: Rect, a: &mut Vec<Action>) {
        let body = Rect::from_min_max(Pos2::new(screen.left(), screen.top() + TITLE_H), screen.max);
        let side = if body.width() > 1100.0 { 64.0 } else if body.width() > 760.0 { 40.0 } else { 20.0 };
        ui.scope_builder(UiBuilder::new().max_rect(body), |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.add_space(36.0);
                ui.horizontal(|ui| {
                    ui.add_space(side);
                    ui.vertical(|ui| {
                        ui.set_width(body.width() - 2.0 * side);
                        Self::home_body(ui, &v.library, &self.thumbs, a);
                    });
                });
                ui.add_space(32.0);
            });
        });
    }

    fn home_body(ui: &mut egui::Ui, library: &[LibItem], thumbs: &HashMap<String, TextureHandle>, a: &mut Vec<Action>) {
        let width = ui.available_width();
        let cont: Vec<&LibItem> = library.iter().filter(|i| i.resume > 1.0).take(if width > 860.0 { 3 } else { 2 }).collect();

        // header: title + open buttons
        let narrow = width < 950.0;
        let header = |ui: &mut egui::Ui, a: &mut Vec<Action>| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                let (t, s) = if cont.is_empty() {
                    ("motio", "Open a video, or drop one anywhere in this window.")
                } else {
                    ("Continue watching", "Pick up where you left off, or drop a video anywhere in this window.")
                };
                ui.label(RichText::new(t).font(if cont.is_empty() { brand(34.0) } else { semibold(28.0) }).color(TEXT));
                ui.label(RichText::new(s).size(14.0).color(white(0.58)));
            });
            let _ = a;
        };
        let buttons = |ui: &mut egui::Ui, a: &mut Vec<Action>, rtl: bool| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let all = [
                (ic::OPEN, "Open file", true, Action::OpenDialog),
                (ic::FOLDER, "Open folder", false, Action::OpenFolder),
                (ic::LINK, "Open URL", false, Action::OpenUrlDialog),
                (ic::RECENT, "Library", false, Action::ShowLibrary),
            ];
            let order = if rtl { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
            for i in order {
                let (icon, label, primary, act) = &all[i];
                if action_button(ui, icon, label, *primary).clicked() {
                    a.push(act.clone());
                }
            }
        };
        if narrow {
            header(ui, a);
            ui.add_space(16.0);
            ui.horizontal_wrapped(|ui| buttons(ui, a, false));
        } else {
            ui.horizontal(|ui| {
                header(ui, a);
                ui.with_layout(Layout::right_to_left(Align::Max), |ui| buttons(ui, a, true));
            });
        }

        if library.is_empty() {
            ui.add_space(32.0);
            let (_, rect) = ui.allocate_space(Vec2::new(width, 300.0));
            let r = ui.interact(rect, id("empty_open"), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
            r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Open file"));
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(18), white(if r.hovered() { 0.035 } else { 0.02 }));
            p.rect_stroke(rect, CornerRadius::same(18), Stroke::new(1.0, white(0.1)), StrokeKind::Inside);
            draw_icon(p, Ico::Film, rect.center() - Vec2::new(0.0, 36.0), 44.0, white(0.5));
            p.text(rect.center() + Vec2::new(0.0, 16.0), Align2::CENTER_CENTER, "Drop a video here", semibold(17.0), TEXT);
            p.text(rect.center() + Vec2::new(0.0, 42.0), Align2::CENTER_CENTER, "or click to browse  ·  Ctrl+O", regular(13.5), white(0.5));
            if r.clicked() {
                a.push(Action::OpenDialog);
            }
            return;
        }

        if !cont.is_empty() {
            ui.add_space(28.0);
            let n = if width > 860.0 { 3.0 } else { 2.0 };
            let gap = 24.0;
            let cw = (width - gap * (n - 1.0)) / n;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for it in &cont {
                    Self::card(ui, it, thumbs.get(&it.path), cw, a);
                }
            });
        }

        ui.add_space(36.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Recent files").font(semibold(18.0)).color(TEXT));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.add(Button::new(RichText::new("Clear list").size(13.0).color(ACCENT_TEXT)).frame(false)).clicked() {
                    a.push(Action::ClearRecent);
                }
            });
        });
        ui.add_space(8.0);
        let (line, _) = ui.allocate_exact_size(Vec2::new(width, 1.0), Sense::hover());
        ui.painter().rect_filled(line, 0.0, white(0.07));
        for (i, it) in library.iter().enumerate() {
            let (row_id, rect) = ui.allocate_space(Vec2::new(width, 48.0));
            let mut open = rect;
            open.max.x -= 44.0;
            let r = ui.interact(open, row_id, Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
            let remove = Rect::from_center_size(rect.right_center() - Vec2::new(22.0, 0.0), Vec2::splat(34.0));
            let x = hit(ui, remove, &format!("recent_remove_{i}")).on_hover_text("Remove from history");
            x.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Remove {} from history", file_name(&it.path))));
            let p = ui.painter();
            draw_icon(p, Ico::Close, remove.center(), 14.0, white(if x.hovered() { 1.0 } else { 0.55 }));
            if r.hovered() {
                p.rect_filled(open, CornerRadius::same(10), white(0.05));
            }
            if x.clicked() {
                a.push(Action::RemoveRecent(it.path.clone()));
            } else if r.clicked() {
                a.push(Action::Open(it.path.clone()));
            }
            let cy = rect.center().y;
            let wide = width > 900.0;
            // fixed columns from the right
            let fmt_w = if wide { 170.0 } else { 0.0 };
            let dur_w = 80.0;
            let mut rx = open.right() - 14.0;
            if width > 440.0 {
                p.text(Pos2::new(rx, cy), Align2::RIGHT_CENTER, fmt_when(it.opened), regular(13.5), white(0.55));
                rx -= 110.0;
            }
            if wide {
                if let Some(f) = &it.format {
                    p.text(Pos2::new(rx - fmt_w, cy), Align2::LEFT_CENTER, f, regular(13.5), white(0.55));
                }
                rx -= fmt_w;
            }
            let dur = it.duration.map(|d| fmt_time(d, d >= 3600.0)).unwrap_or_else(|| "—".into());
            p.text(Pos2::new(rx - dur_w, cy), Align2::LEFT_CENTER, dur, regular(13.5), white(0.7));
            rx -= dur_w + 16.0;
            // name + folder share the rest
            let lx = rect.left() + 14.0;
            draw_icon(p, Ico::Film, Pos2::new(lx + 9.0, cy), 18.0, white(0.55));
            let avail = rx - (lx + 30.0);
            let (name_w, folder_w) = if wide { (avail * 0.58, avail * 0.42 - 16.0) } else { (avail, 0.0) };
            let g = elided(p, &file_name(&it.path), regular(13.5), TEXT, name_w);
            p.galley(Pos2::new(lx + 30.0, cy - g.size().y / 2.0), g, TEXT);
            if folder_w > 40.0 {
                let g = elided(p, &folder_of(&it.path), regular(13.5), white(0.55), folder_w);
                p.galley(Pos2::new(lx + 30.0 + name_w + 16.0, cy - g.size().y / 2.0), g, white(0.55));
            }
        }
    }

    fn card(ui: &mut egui::Ui, it: &LibItem, thumb: Option<&TextureHandle>, w: f32, a: &mut Vec<Action>) {
        let img_h = w * 9.0 / 16.0;
        let (rect, r) = ui.allocate_exact_size(Vec2::new(w, img_h + 58.0), Sense::click());
        let r = r.on_hover_cursor(CursorIcon::PointingHand);
        let img = Rect::from_min_size(rect.min, Vec2::new(w, img_h));
        let hov = ui.ctx().animate_bool_with_time(id(&format!("card{}", it.path)), r.hovered(), 0.12);
        let p = ui.painter();
        if let Some(tex) = thumb {
            // cover-crop the thumbnail into 16:9
            let [tw, th] = tex.resolution();
            let (tw, th) = (tw as f32, th as f32);
            let want = 16.0 / 9.0;
            let have = tw / th;
            let uv = if have > want {
                let f = want / have;
                Rect::from_min_max(Pos2::new((1.0 - f) / 2.0, 0.0), Pos2::new((1.0 + f) / 2.0, 1.0))
            } else {
                let f = have / want;
                Rect::from_min_max(Pos2::new(0.0, (1.0 - f) / 2.0), Pos2::new(1.0, (1.0 + f) / 2.0))
            };
            egui::Image::new(egui::load::SizedTexture::new(tex.id(), img.size())).uv(uv).corner_radius(14).paint_at(ui, img);
        } else {
            p.rect_filled(img, CornerRadius::same(14), white(0.05));
            draw_icon(p, Ico::Film, img.center(), 32.0, white(0.3));
        }
        let p = ui.painter();
        p.rect_stroke(img, CornerRadius::same(14), Stroke::new(1.0, white(0.08 + 0.12 * hov)), StrokeKind::Inside);
        if hov > 0.01 {
            p.rect_filled(img, CornerRadius::same(14), black(0.25 * hov));
            p.circle_filled(img.center(), 26.0, white(0.95 * hov));
            play_glyph(p, img.center(), 18.0, false, Color32::from_rgb(17, 17, 17).gamma_multiply(hov));
        }
        if let Some(d) = it.duration.filter(|d| *d > 0.0) {
            let bar = Rect::from_min_max(Pos2::new(img.left() + 12.0, img.bottom() - 16.0), Pos2::new(img.right() - 12.0, img.bottom() - 12.0));
            p.rect_filled(bar, CornerRadius::same(2), white(0.28));
            let f = (it.resume / d).clamp(0.0, 1.0) as f32;
            p.rect_filled(bar.with_max_x(bar.left() + bar.width() * f), CornerRadius::same(2), ACCENT);
        }
        let g = elided(p, &pretty_title(&it.path), semibold(15.0), TEXT, w);
        p.galley(Pos2::new(rect.left(), img.bottom() + 12.0), g, TEXT);
        let mut meta = vec![];
        if let Some(d) = it.duration {
            meta.push(format!("{} left", fmt_span(d - it.resume)));
        }
        if let Some(f) = &it.format {
            meta.push(f.split(" · ").next().unwrap_or("").to_string());
        }
        let g = elided(p, &meta.join(" · "), regular(13.0), white(0.58), w);
        p.galley(Pos2::new(rect.left(), img.bottom() + 36.0), g, white(0.58));
        if r.clicked() {
            a.push(Action::Open(it.path.clone()));
        }
    }

    // ---- shared settings and playlist side sheet
    fn side_sheet(&mut self, ctx: &egui::Context, v: &View, screen: Rect, a: &mut Vec<Action>, sheet: Sheet) {
        let w = SHEET_W.min(screen.width() - 32.0);
        let rect = Rect::from_min_max(Pos2::new(screen.right() - 16.0 - w, screen.top() + TITLE_H + 8.0), Pos2::new(screen.right() - 16.0, screen.bottom() - 16.0));
        let mut s = v.settings.clone();
        let mut close = false;
        let mut tab = self.tab;
        frost(rect, 18.0, 1.0);
        egui::Area::new(id("sheet")).fixed_pos(rect.min).order(egui::Order::Middle).show(ctx, |ui| {
            Frame::new()
                .fill(if v.has_media { Color32::from_rgba_unmultiplied(30, 22, 32, 200) } else { pop_fill() })
                .stroke(Stroke::new(1.0, white(0.1)))
                .corner_radius(18)
                .inner_margin(Margin::same(16))
                .shadow(Shadow { offset: [0, 18], blur: 50, spread: 0, color: black(0.5) })
                .show(ui, |ui| {
                    ui.set_width(rect.width() - 32.0);
                    ui.set_height(rect.height() - 32.0);
                    ui.horizontal(|ui| {
                        let title = if sheet == Sheet::Playlist { "Playlist" } else { "Settings" };
                        ui.label(RichText::new(title).font(semibold(16.0)).color(TEXT));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::hover());
                            let resp = hit(ui, r, "sheet_close");
                            resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Close {title}")));
                            draw_icon(ui.painter(), Ico::Close, r.center(), 16.0, white(0.8));
                            if resp.clicked() {
                                close = true;
                            }
                        });
                    });
                    ui.add_space(10.0);
                    if sheet == Sheet::Playlist {
                        playlist_items(ui, &v.playlist, &v.playlist_durations, v.duration, self.reveal_playlist, a);
                        self.reveal_playlist = false;
                        return;
                    }
                    let subs = if v.has_media && ui.available_width() < 308.0 { "Subs" } else { "Subtitles" };
                    let tabs = [(Tab::Video, "Video"), (Tab::Audio, "Audio"), (Tab::Subs, subs), (Tab::Library, "Library"), (Tab::Info, "Info")];
                    let visible = if v.has_media { &tabs[..] } else { &tabs[..4] };
                    if segmented(ui, &mut tab, visible, 28.0) && tab != Tab::Library {
                        self.tmdb.reset(ctx);
                    }
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical().id_salt(tab as u8).auto_shrink([false, false]).show(ui, |ui| {
                        ui.set_width(rect.width() - 32.0);
                        match tab {
                            Tab::Video => video_tab(ui, v, &mut s, a),
                            Tab::Audio => audio_tab(ui, v, a),
                            Tab::Subs => subs_tab(ui, v, a),
                            Tab::Library => self.tmdb.show(ui, a),
                            Tab::Info => info_tab(ui, v),
                        }
                    });
                });
        });
        self.tab = tab;
        if close {
            self.set_sheet(None);
        }
        if s != v.settings {
            a.push(Action::Settings(s));
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context, v: &View, a: &mut Vec<Action>) {
        let frame = Frame::new()
            .fill(pop_fill())
            .stroke(Stroke::new(1.0, white(0.1)))
            .corner_radius(16)
            .inner_margin(Margin::same(24))
            .shadow(Shadow { offset: [0, 16], blur: 48, spread: 0, color: black(0.55) });
        let close_btn = |ui: &mut egui::Ui, label: &str, primary: bool| {
            let fg = if primary { ON_ACCENT } else { TEXT };
            ui.add(Button::new(RichText::new(label).font(semibold(13.0)).color(fg)).fill(if primary { ACCENT } else { white(0.08) }).corner_radius(9).min_size(Vec2::new(88.0, 34.0)))
                .clicked()
        };
        if v.connecting || v.media_error.is_some() {
            let m = egui::Modal::new(id("open_status")).frame(frame).backdrop_color(black(0.45)).show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 76.0).clamp(200.0, 320.0));
                if let Some(message) = &v.media_error {
                    ui.label(RichText::new(message).size(14.0).color(TEXT));
                } else {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new("Connecting…").size(14.0).color(TEXT));
                    });
                }
                ui.add_space(14.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if v.media_error.is_some() && close_btn(ui, "Retry", true) {
                        a.push(Action::RetryOpen);
                    }
                    if close_btn(ui, "Cancel", false) {
                        a.push(Action::CancelOpen);
                    }
                });
            });
            if m.should_close() {
                a.push(Action::CancelOpen);
            }
            return;
        }
        if v.buffering {
            egui::Area::new(id("buffering")).anchor(Align2::CENTER_CENTER, Vec2::ZERO).order(egui::Order::Foreground).show(ctx, |ui| {
                Frame::new().fill(pop_fill()).corner_radius(12).inner_margin(12).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new("Buffering…").color(TEXT));
                        if close_btn(ui, "Cancel", false) {
                            a.push(Action::Close);
                        }
                    });
                });
            });
        }
        if let Some(reason) = self.folder_notice {
            let m = egui::Modal::new(id("folder_notice")).frame(frame).show(ctx, |ui| {
                ui.label(RichText::new(reason).color(TEXT));
                ui.add_space(12.0);
                action_button(ui, ic::FOLDER, "Open folder", true).clicked()
            });
            if m.inner {
                a.push(Action::OpenFolder);
            }
            if m.inner || m.should_close() {
                self.folder_notice = None;
            }
        }
        if self.show_about {
            let mut close = false;
            let m = egui::Modal::new(id("about")).frame(frame).backdrop_color(black(0.45)).show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 56.0).clamp(220.0, 400.0));
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(48.0), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::same(12), ACCENT);
                    let o = rect.center() + Vec2::new(2.0, 0.0);
                    p.add(Shape::convex_polygon(vec![o + Vec2::new(-8.0, -11.0), o + Vec2::new(11.0, 0.0), o + Vec2::new(-8.0, 11.0)], Color32::WHITE, Stroke::NONE));
                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.label(RichText::new("Motio").font(semibold(21.0)).color(TEXT));
                        ui.label(RichText::new(format!("Version {}", env!("CARGO_PKG_VERSION"))).color(dim()));
                    });
                });
                ui.add_space(14.0);
                ui.label(RichText::new("A fast GPU video player with real-time frame interpolation and enhancement.").color(TEXT));
                ui.add_space(12.0);
                for (k, val) in [
                    ("Decoding", "FFmpeg 9.1 (LGPL), Vulkan Video"),
                    ("Interpolation", "RIFE (ONNX Runtime, DirectML); NVIDIA Optical Flow as fallback"),
                    ("Enhancement", "libplacebo"),
                    ("Rendering", "wgpu, egui"),
                    ("GPU", v.gpu.as_str()),
                ] {
                    ui.horizontal(|ui| {
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(104.0, 20.0), Sense::hover());
                        ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, k, regular(13.0), faint());
                        ui.label(RichText::new(val).size(13.0).color(dim()));
                    });
                }
                ui.add_space(10.0);
                let logo = self.tmdb_logo.get_or_insert_with(|| ctx.load_texture(
                    "tmdb", egui::ColorImage::from_rgba_premultiplied([274, 36], include_bytes!("../assets/tmdb.rgba")),
                    egui::TextureOptions::LINEAR,
                ));
                ui.image((logo.id(), Vec2::new(91.33, 12.0)));
                ui.label(RichText::new("This product uses the TMDB API but is not endorsed or certified by TMDB.").size(13.0).color(TEXT));
                ui.add_space(18.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = close_btn(ui, "Close", false));
            });
            if close || m.should_close() {
                self.show_about = false;
            }
        }
        if self.show_keys {
            let mut close = false;
            let m = egui::Modal::new(id("keys")).frame(frame).backdrop_color(black(0.45)).show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 64.0).clamp(240.0, 660.0));
                ui.label(RichText::new("Keyboard shortcuts").font(semibold(18.0)).color(TEXT));
                ui.add_space(14.0);
                let keys: [&[(&str, &str)]; 2] = [
                    &[
                        ("Space", "Play, pause"),
                        ("← →", "Seek 5 seconds"),
                        ("Ctrl+← →", "Seek 30 seconds"),
                        ("Home", "Go to start"),
                        ("S", "Stop"),
                        ("PgUp PgDn / N", "Previous, next file"),
                        (",  /  .", "Previous, next frame"),
                        ("Ctrl+G", "Go to time"),
                        ("↑ ↓", "Volume"),
                        ("M", "Mute"),
                        ("[ ]  Backspace", "Speed, normal speed"),
                        ("C  /  A", "Cycle subtitles / audio"),
                        ("Z  X", "Subtitle delay"),
                        ("Esc", "Leave fullscreen"),
                    ],
                    &[
                        ("I", "Frame interpolation"),
                        ("E", "Enhancement"),
                        ("Ctrl+P", "Settings"),
                        ("F", "Fullscreen"),
                        ("Ctrl+M", "Mini player"),
                        ("T", "Always on top"),
                        ("Tab", "Statistics"),
                        ("B", "Compare with original"),
                        ("L", "Set A, B, clear loop"),
                        ("Ctrl+B", "Add bookmark"),
                        ("Ctrl+S", "Screenshot"),
                        ("Ctrl+O / Ctrl+U", "Open file / URL"),
                        ("1 – 9", "Open recent file"),
                    ],
                ];
                egui::ScrollArea::vertical().max_height((ctx.content_rect().height() - 180.0).max(36.0)).show(ui, |ui| {
                    let column = |col: &mut egui::Ui, list: &[(&str, &str)]| {
                        for (k, d) in list {
                            col.horizontal(|ui| {
                                let (rect, _) = ui.allocate_exact_size(Vec2::new(120.0, 26.0), Sense::hover());
                                let g = ui.painter().layout_no_wrap(k.to_string(), semibold(12.0), TEXT);
                                let kr = Rect::from_min_size(rect.left_center() - Vec2::new(0.0, 11.0), Vec2::new(g.size().x + 14.0, 22.0));
                                ui.painter().rect(kr, CornerRadius::same(6), white(0.08), Stroke::new(1.0, white(0.08)), StrokeKind::Inside);
                                ui.painter().galley(kr.center() - g.size() / 2.0, g, TEXT);
                                ui.label(RichText::new(*d).size(13.0).color(dim()));
                            });
                        }
                    };
                    if ui.available_width() < 590.0 {
                        for list in keys {
                            column(ui, list);
                        }
                    } else {
                        ui.columns(2, |cols| {
                            for (col, list) in cols.iter_mut().zip(keys) {
                                column(col, list);
                            }
                        });
                    }
                });
                ui.add_space(8.0);
                ui.label(RichText::new("Mouse: double-click the video for fullscreen, wheel for volume (5% a notch), right-click for the menu.").size(12.5).color(faint()));
                ui.add_space(16.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = close_btn(ui, "Close", false));
            });
            if close || m.should_close() {
                self.show_keys = false;
            }
        }
        if let Some(input) = &mut self.time_input {
            let mut close = !v.seekable;
            let m = egui::Modal::new(id("go_to_time")).frame(frame).backdrop_color(black(0.45)).show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 64.0).clamp(240.0, 320.0));
                ui.label(RichText::new("Go to time").font(semibold(18.0)).color(TEXT));
                let r = ui.add(egui::TextEdit::singleline(input).hint_text("hh:mm:ss").desired_width(f32::INFINITY).font(mono(15.0)));
                if !r.has_focus() && !r.lost_focus() {
                    r.request_focus();
                }
                let target = parse_time(input, v.duration);
                if !input.is_empty() && target.is_none() {
                    ui.label(RichText::new("Enter a time within the video.").size(12.5).color(ACCENT_TEXT));
                }
                ui.add_space(6.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let go = ui.add_enabled_ui(target.is_some(), |ui| close_btn(ui, "Go", true)).inner;
                    if go || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        if let Some(t) = target {
                            a.push(Action::SeekTo(t));
                            close = true;
                        }
                    }
                    close |= close_btn(ui, "Cancel", false);
                });
            });
            if close || m.should_close() {
                self.time_input = None;
            }
        }
        if self.show_url {
            let mut close = false;
            let mut go = false;
            let m = egui::Modal::new(id("url")).frame(frame).backdrop_color(black(0.45)).show(ctx, |ui| {
                ui.set_width(520.0);
                ui.label(RichText::new("Open URL").font(semibold(18.0)).color(TEXT));
                ui.add_space(4.0);
                ui.label(RichText::new("A direct link to a video or stream (http, https, rtsp, rtmp, HLS).").size(13.0).color(dim()));
                ui.add_space(14.0);
                let te = egui::TextEdit::singleline(&mut self.url)
                    .hint_text("https://…")
                    .desired_width(f32::INFINITY)
                    .margin(Margin::symmetric(12, 9))
                    .font(regular(14.0));
                let r = ui.add(te);
                if !r.has_focus() && !r.lost_focus() {
                    r.request_focus();
                }
                if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    go = true;
                }
                ui.add_space(18.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if close_btn(ui, "Open", true) {
                        go = true;
                    }
                    if close_btn(ui, "Cancel", false) {
                        close = true;
                    }
                });
            });
            if go && !self.url.trim().is_empty() {
                a.push(Action::Open(self.url.trim().to_string()));
                close = true;
            }
            if close || m.should_close() {
                self.show_url = false;
            }
        }
    }
}

// ---------------------------------------------------------------- sheet tabs

/// Rounded card that groups related settings.
fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(12.0);
    Frame::new()
        .fill(white(0.045))
        .stroke(Stroke::new(1.0, white(0.05)))
        .corner_radius(14)
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
}

/// Card heading with an optional switch; returns true when toggled.
fn card_head(ui: &mut egui::Ui, title: &str, sub: &str, live: bool, on: Option<bool>, salt: &str) -> bool {
    let mut toggled = false;
    ui.horizontal(|ui| {
        let label_width = ui.available_width() - if on.is_some() { 40.0 + ui.spacing().item_spacing.x } else { 0.0 };
        ui.vertical(|ui| {
            ui.set_max_width(label_width);
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.label(RichText::new(title).font(semibold(14.0)).color(TEXT));
            if !sub.is_empty() {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if live {
                        ui.label(RichText::new("●").size(9.0).color(ACCENT_TEXT));
                    }
                    ui.add(egui::Label::new(RichText::new(sub).size(12.5).color(white(0.6))).wrap());
                });
            }
        });
        if let Some(on) = on {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| toggled = switch(ui, on, salt).clicked());
        }
    });
    toggled
}

// Reserve space for the label and up to four segmented choices.
const INLINE_ROW_WIDTH: f32 = 312.0;

fn row(ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(10.0);
    if ui.available_width() < INLINE_ROW_WIDTH {
        ui.label(RichText::new(label).font(regular(13.0)).color(white(0.66)));
        add(ui);
        return;
    }
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(92.0, 34.0), Sense::hover());
        ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, label, regular(13.0), white(0.66));
        ui.vertical(|ui| add(ui));
    });
}

/// Full-width dropdown with a raised look.
fn dropdown(ui: &mut egui::Ui, salt: &str, text: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.scope(|ui| {
        let w = &mut ui.style_mut().visuals.widgets;
        w.inactive.weak_bg_fill = white(0.06);
        w.inactive.bg_stroke = Stroke::new(1.0, white(0.09));
        w.hovered.weak_bg_fill = white(0.1);
        w.hovered.bg_stroke = Stroke::new(1.0, white(0.14));
        w.open.weak_bg_fill = white(0.1);
        w.open.bg_stroke = Stroke::new(1.0, accent(0.6));
        ui.spacing_mut().interact_size.y = 34.0;
        ui.spacing_mut().button_padding = Vec2::new(12.0, 8.0);
        egui::ComboBox::from_id_salt(salt).width(ui.available_width()).truncate().selected_text(RichText::new(text).color(TEXT)).show_ui(ui, |ui| {
            menu_setup(ui);
            add(ui)
        })
        .response
        .on_hover_cursor(CursorIcon::PointingHand);
    });
}

fn video_tab(ui: &mut egui::Ui, v: &View, s: &mut VideoSettings, a: &mut Vec<Action>) {
    card(ui, |ui| {
        let (sub, live) = if v.interp_on && v.interp_active {
            (format!("{:.3} → {:.0} fps · {}", v.src_fps, v.out_fps, v.interp_engine), true)
        } else if v.interp_on && v.has_media {
            (if v.motion_reason.is_empty() { "Preparing interpolation" } else { v.motion_reason }.to_string(), false)
        } else {
            (String::new(), false)
        };
        if card_head(ui, "Frame interpolation", &sub, live, Some(v.interp_on), "sw_interp") {
            a.push(Action::ToggleInterp);
        }
        ui.add_enabled_ui(v.interp_on, |ui| {
            row(ui, "Target", |ui| {
                let text = if v.fps_auto { format!("Match display · {:.0} Hz", v.display_fps) } else { format!("{:.0} fps", s.target.fps) };
                dropdown(ui, "target_fps", &text, |ui| fps_items(ui, v, a));
            });
            let narrow = ui.available_width() < INLINE_ROW_WIDTH;
            row(ui, "Quality", |ui| {
                if narrow {
                    let current = QUALITY.iter().find(|(q, _)| *q == s.quality).unwrap().1;
                    dropdown(ui, "motion_quality", current, |ui| {
                        for &(q, label) in QUALITY {
                            if check(ui, s.quality == q, label, "", true) {
                                s.quality = q;
                            }
                        }
                    });
                } else {
                    segmented(ui, &mut s.quality, QUALITY, 28.0);
                }
            });
        });
    });
    card(ui, |ui| {
        let (sub, live) = match v.enhanced {
            _ if v.compare => ("Original picture".to_string(), false),
            Some((w, h)) => (format!("Scaled to {w}×{h}"), true),
            None => (String::new(), false),
        };
        if card_head(ui, "Enhancement", &sub, live, Some(v.enhance_on), "sw_enh") {
            a.push(Action::ToggleEnhance);
        }
        ui.add_enabled_ui(v.enhance_on, |ui| {
            row(ui, "Upscaler", |ui| {
                let mut val = s.upscaler;
                dropdown(ui, "upscaler", label_of(UPSCALERS, s.upscaler), |ui| {
                    for &(k, l) in UPSCALERS {
                        if check(ui, val == k, l, "", true) {
                            val = k;
                        }
                    }
                });
                s.upscaler = val;
            });
            row(ui, "Downscaler", |ui| {
                let mut val = s.downscaler;
                dropdown(ui, "downscaler", label_of(DOWNSCALERS, s.downscaler), |ui| {
                    for &(k, l) in DOWNSCALERS {
                        if check(ui, val == k, l, "", true) {
                            val = k;
                        }
                    }
                });
                s.downscaler = val;
            });
            row(ui, "Sharpen", |ui| {
                segmented(ui, &mut s.sharpen, DEBAND, 28.0);
            });
            row(ui, "Debanding", |ui| {
                segmented(ui, &mut s.deband, DEBAND, 28.0);
            });
        });
        row(ui, "Deinterlace", |ui| {
            segmented(ui, &mut s.deinterlace, &[(None, "Auto"), (Some(true), "On"), (Some(false), "Off")], 28.0);
        });
        if v.has_media && (v.enhance_on || !s.color_neutral()) && ui.selectable_label(v.compare, "Compare with original  ·  B").clicked() {
            a.push(Action::ToggleCompare);
        }
    });
    card(ui, |ui| {
        if card_head(ui, "Ambient light", "", false, Some(v.ambient), "sw_ambient") {
            a.push(Action::ToggleAmbient);
        }
    });
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Picture").font(semibold(14.0)).color(TEXT));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let neutral = s.picture_name() == NATURAL.name;
                let b = Button::new(RichText::new("Reset").size(12.5).color(if neutral { faint() } else { ACCENT_TEXT })).frame(false);
                if ui.add_enabled(!neutral, b).clicked() {
                    s.set_picture(NATURAL);
                }
            });
        });
        ui.add_space(4.0);
        row(ui, "Preset", |ui| {
            let cur = s.picture_name();
            dropdown(ui, "picture_preset", cur, |ui| picture_presets(ui, cur, a));
        });
        slider(ui, "Brightness", &mut s.brightness, -0.5..=0.5, 0.0, &|x| format!("{:+.0}", x * 100.0));
        slider(ui, "Contrast", &mut s.contrast, 0.5..=1.5, 1.0, &|x| format!("{:.0}%", x * 100.0));
        slider(ui, "Saturation", &mut s.saturation, 0.0..=2.0, 1.0, &|x| format!("{:.0}%", x * 100.0));
        slider(ui, "Gamma", &mut s.gamma, 0.5..=2.0, 1.0, &|x| format!("{x:.2}"));
        slider(ui, "Hue", &mut s.hue, -180.0..=180.0, 0.0, &|x| format!("{x:+.0}°"));
    });
    ui.add_space(12.0);
    ui.horizontal(|ui| {
        if ui.add(Button::new(RichText::new("Reset all to defaults").size(13.0).color(ACCENT_TEXT)).frame(false)).clicked() {
            let mut d = VideoSettings::new(s.target.clone());
            d.quality = FrucQuality::Auto;
            *s = d;
            if v.ambient {
                a.push(Action::ToggleAmbient);
            }
        }
    });
    ui.add_space(4.0);
}

fn language_row(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>, subtitles: bool) {
    let current = if subtitles { v.languages.subtitles } else { v.languages.audio };
    let modes: &[&str] = if subtitles { &["Automatic", "Off", "Forced only"] } else { &["Automatic"] };
    row(ui, "Language", |ui| {
        dropdown(ui, if subtitles { "sub_language" } else { "audio_language" }, current, |ui| {
            for &name in modes.iter().chain(crate::subs::LANGUAGES) {
                if check(ui, current == name, name, "", true) {
                    let mut languages = v.languages;
                    if subtitles {
                        languages.subtitles = name;
                    } else {
                        languages.audio = name;
                    }
                    a.push(Action::Languages(languages));
                }
            }
        });
    });
}

fn audio_tab(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    // live spectrum
    card(ui, |ui| {
        let live = v.has_audio && !v.paused;
        let status = if v.has_media && v.audio_tracks.is_empty() { "No audio track" } else { "" };
        card_head(ui, "Spectrum", status, live, None, "");
        ui.add_space(8.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 64.0), Sense::hover());
        spectrum_curve(ui.painter(), rect, &v.spectrum);
    });
    card(ui, |ui| {
        if card_head(ui, "Sound", if v.muted { "Muted" } else { "" }, false, Some(!v.muted), "sw_mute") {
            a.push(Action::ToggleMute);
        }
        row(ui, "Output", |ui| {
            let name = if v.output.1.is_empty() { "Select device" } else { &v.output.1 };
            dropdown(ui, "dd_audio_output", name, |ui| output_items(ui, v, a));
        });
        if v.output.1.is_empty() {
            ui.horizontal(|ui| {
                ui.label("No audio output");
                if ui.button("Retry").clicked() {
                    a.push(Action::SelectOutput(String::new()));
                }
            });
        }
        row(ui, "Audio delay", |ui| {
            ui.horizontal(|ui| {
                let mut ms = v.audio_delay_ms;
                if ui.add(egui::DragValue::new(&mut ms).speed(5).range(-2000..=2000).suffix(" ms")).changed() {
                    a.push(Action::AudioDelay(ms));
                }
                if ui.add_enabled(ms != 0, Button::new("Reset").frame(false)).clicked() {
                    a.push(Action::AudioDelay(0));
                }
            });
        });
        ui.add_space(4.0);
        let mut vol = v.volume;
        slider(ui, "Volume", &mut vol, 0.0..=2.0, 1.0, &|x| format!("{:.0}%", x * 100.0));
        if (vol - v.volume).abs() > 1e-4 {
            a.push(Action::SetVolume(vol));
        }
        language_row(ui, v, a, false);
        if v.audio_tracks.len() > 1 {
            row(ui, "Track", |ui| {
                let cur = v.audio_tracks.iter().find(|t| Some(t.0) == v.audio_track).map(|t| t.1.as_str()).unwrap_or("—");
                dropdown(ui, "dd_atrack", cur, |ui| audio_tracks(ui, v, a));
            });
        }
    });
    let mut d = v.dsp.clone();
    card(ui, |ui| {
        row(ui, "Profile", |ui| {
            dropdown(ui, "dd_audio_profile", d.profile(), |ui| audio_profiles(ui, &d, a));
        });
        if !d.is_neutral() {
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Bypass audio effects").size(13.0).color(white(0.66)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if switch(ui, v.dsp_bypass, "sw_dsp_bypass").clicked() {
                        a.push(Action::ToggleDspBypass);
                    }
                });
            });
        }
    });
    card(ui, |ui| {
        let preset = dsp::preset_name(&d.eq);
        card_head(ui, "Equalizer", "", false, None, "");
        row(ui, "Preset", |ui| {
            dropdown(ui, "dd_eq", preset, |ui| eq_presets(ui, &d, a));
        });
        ui.add_space(12.0);
        eq_sliders(ui, &mut d.eq);
        slider(ui, "Bass boost", &mut d.bass, 0.0..=12.0, 0.0, &|x| if x < 0.05 { "Off".into() } else { format!("+{x:.1} dB") });
    });
    card(ui, |ui| {
        card_head(ui, "Effects", "", false, None, "");
        slider(ui, "Dialogue", &mut d.dialogue, 0.0..=1.0, 0.0, &|x| if x < 0.01 { "Off".into() } else { format!("{:.0}%", x * 100.0) });
        slider(ui, "3D surround", &mut d.surround, 0.0..=1.0, 0.0, &|x| if x < 0.01 { "Off".into() } else { format!("{:.0}%", x * 100.0) });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Night mode").size(13.0).color(white(0.66)));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if switch(ui, d.night, "sw_night").clicked() {
                    d.night = !d.night;
                }
            });
        });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Volume leveler").size(13.0).color(white(0.66)));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if switch(ui, d.leveler, "sw_lev").clicked() {
                    d.leveler = !d.leveler;
                }
            });
        });
        if !d.is_neutral() {
            ui.add_space(12.0);
            if ui.button(RichText::new("Reset all audio effects").size(13.0)).clicked() {
                d = DspParams::default();
            }
        }
    });
    if d != v.dsp {
        a.push(Action::Dsp(d));
    }
}

/// Ten vertical gain sliders (−12..12 dB); double click resets a band.
fn eq_sliders(ui: &mut egui::Ui, eq: &mut [f32; 10]) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 150.0), Sense::hover());
    let p = ui.painter().clone();
    let col = w / 10.0;
    let (top, bottom) = (rect.top() + 14.0, rect.bottom() - 22.0);
    let zero = (top + bottom) / 2.0;
    p.line_segment([Pos2::new(rect.left(), zero), Pos2::new(rect.right(), zero)], Stroke::new(1.0, white(0.08)));
    let mut pts = vec![];
    for (i, g) in eq.iter_mut().enumerate() {
        let cx = rect.left() + col * (i as f32 + 0.5);
        let rail = Rect::from_min_max(Pos2::new(cx - col / 2.0, top - 8.0), Pos2::new(cx + col / 2.0, bottom + 8.0));
        let r = ui.interact(rail, id(&format!("eq{i}")), Sense::click_and_drag()).on_hover_cursor(CursorIcon::PointingHand);
        if r.double_clicked() {
            *g = 0.0;
        } else if let Some(pp) = r.interact_pointer_pos().filter(|_| r.dragged() || r.is_pointer_button_down_on()) {
            let f = ((pp.y - top) / (bottom - top)).clamp(0.0, 1.0);
            let mut x = 12.0 - 24.0 * f;
            if x.abs() < 0.4 {
                x = 0.0;
            }
            *g = (x * 2.0).round() / 2.0;
        }
        let y = zero - (*g / 12.0) * (bottom - top) / 2.0;
        p.line_segment([Pos2::new(cx, top), Pos2::new(cx, bottom)], Stroke::new(3.0, white(0.12)));
        p.line_segment([Pos2::new(cx, zero), Pos2::new(cx, y)], Stroke::new(3.0, if g.abs() > 0.05 { ACCENT } else { white(0.12) }));
        let hov = r.hovered() || r.dragged();
        p.circle_filled(Pos2::new(cx, y), if hov { 6.5 } else { 5.5 }, Color32::WHITE);
        if hov && g.abs() > 0.05 {
            p.text(Pos2::new(cx, top - 10.0), Align2::CENTER_CENTER, format!("{:+.1}", g), regular(10.5), TEXT);
        }
        let f = dsp::EQ_BANDS[i];
        let label = if f >= 1000.0 { format!("{}k", f / 1000.0) } else { format!("{f:.0}") };
        p.text(Pos2::new(cx, rect.bottom() - 6.0), Align2::CENTER_CENTER, label, regular(10.5), white(0.5));
        pts.push(Pos2::new(cx, y));
    }
    p.add(Shape::line(pts, Stroke::new(1.0, accent(0.35))));
}

fn subs_tab(ui: &mut egui::Ui, v: &View, a: &mut Vec<Action>) {
    card(ui, |ui| {
        card_head(ui, "Track", if v.has_media && v.sub_tracks.is_empty() { "No subtitles in this file" } else { "" }, false, None, "");
        language_row(ui, v, a, true);
        if !v.has_media {
            return;
        }
        if !v.sub_tracks.is_empty() {
            row(ui, "Subtitles", |ui| {
                let cur = if v.sub == SubSel::Off { "Off" } else { v.sub_tracks.iter().find(|t| t.0 == v.sub).map(|t| t.1.as_str()).unwrap_or("—") };
                dropdown(ui, "dd_sub", cur, |ui| subtitle_tracks(ui, v, a));
            });
        }
        ui.add_space(8.0);
        if action_button(ui, ic::OPEN, "Load subtitle file…", false).clicked() {
            a.push(Action::LoadSubFile);
        }
    });
    if v.has_media && (v.sub != SubSel::Off || v.sync_progress.is_some() || v.synced.is_some()) {
        card(ui, |ui| {
            card_head(ui, "Timing", "", false, None, "");
            let mut d = v.sub_delay as f32;
            slider(ui, "Delay", &mut d, -10.0..=10.0, 0.0, &|x| format!("{x:+.1} s"));
            if (d as f64 - v.sub_delay).abs() > 0.04 {
                a.push(Action::SubDelay((d as f64 * 10.0).round() / 10.0));
            }
            if v.sync_progress.is_some() || v.sub_can_sync {
                ui.add_space(8.0);
            }
            match v.sync_progress {
                Some(pr) => {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 6.0), Sense::hover());
                    ui.painter().rect_filled(rect, CornerRadius::same(3), white(0.1));
                    ui.painter().add(h_gradient(rect.with_max_x(rect.left() + rect.width() * pr.max(0.02)), CornerRadius::same(3), ACCENT, ACCENT_2));
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("Listening… {:.0}%", pr * 100.0)).size(12.5).color(TEXT));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("Cancel").clicked() {
                                a.push(Action::CancelSync);
                            }
                        });
                    });
                    ui.ctx().request_repaint();
                }
                None => {
                    if v.sub_can_sync && action_button(ui, ic::REFRESH, "Sync to audio", true).clicked() {
                        a.push(Action::SyncSubs);
                    }
                }
            }
            if let Some(res) = &v.synced {
                ui.add_space(8.0);
                ui.label(RichText::new(format!("✓ {res}")).size(12.5).color(GOOD));
                ui.add_space(4.0);
                if ui.button("Undo sync").clicked() {
                    a.push(Action::UndoSync);
                }
            }
        });
    }
    card(ui, |ui| {
        let mut st = v.sub_style.clone();
        card_head(ui, "Style", "", false, None, "");
        // live preview
        ui.add_space(10.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 86.0), Sense::hover());
        let p = ui.painter();
        p.add(gradient(rect, Color32::from_rgb(58, 70, 92), Color32::from_rgb(24, 22, 30)));
        p.rect_stroke(rect, CornerRadius::same(10), Stroke::new(1.0, white(0.08)), StrokeKind::Inside);
        let size = (18.0 * st.size).clamp(10.0, 40.0);
        draw_sub_text(&p.with_clip_rect(rect), "Contoh subtitle\nSubtitle example", &st, size, rect.center().x, rect.bottom() - 8.0 - 40.0 * (st.pos - 0.05).max(0.0), rect.width() - 20.0, false);
        row(ui, "Font", |ui| {
            let cur = SUB_FONTS.iter().find(|f| f.0 == st.font).map(|f| f.1).unwrap_or("Outfit");
            dropdown(ui, "dd_subfont", cur, |ui| {
                for &(key, label, _) in SUB_FONTS {
                    if !sub_font_ready(key) {
                        continue;
                    }
                    let r = ui.add(egui::Button::selectable(st.font == key, RichText::new(label).font(sub_font(key, 15.0))));
                    if r.clicked() {
                        st.font = key.to_string();
                    }
                }
            });
        });
        slider(ui, "Size", &mut st.size, 0.5..=2.5, 1.0, &|x| format!("{:.0}%", x * 100.0));
        slider(ui, "Position", &mut st.pos, 0.0..=0.45, 0.05, &|x| format!("{:.0}%", x * 100.0));
        row(ui, "Colour", |ui| {
            let mut c = st.color;
            segmented(ui, &mut c, &[(0u8, "White"), (1, "Yellow"), (2, "Gray"), (3, "Cyan")], 30.0);
            st.color = c;
        });
        row(ui, "Background", |ui| {
            let mut b = st.boxed;
            segmented(ui, &mut b, &[(false, "Outline"), (true, "Box")], 30.0);
            st.boxed = b;
        });
        if st != SubStyle::default() {
            ui.add_space(10.0);
            if ui.button(RichText::new("Reset style").size(13.0)).clicked() {
                st = SubStyle::default();
            }
        }
        if st != v.sub_style {
            a.push(Action::SubStyle(st));
        }
    });
    card(ui, |ui| {
        card_head(ui, "Filter", "", false, None, "");
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Hide adverts and credits").size(13.0).color(white(0.66)));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if switch(ui, v.hide_ads, "sw_ads").clicked() {
                    a.push(Action::ToggleHideAds);
                }
            });
        });
    });
}

/// Subtitle text centred horizontally and anchored to the top or bottom margin.
fn draw_sub_text(p: &Painter, text: &str, st: &SubStyle, size: f32, cx: f32, y: f32, wrap: f32, top: bool) {
    let color = SUB_COLORS.get(st.color as usize).map(|c| c.1).unwrap_or(Color32::WHITE);
    let mut job = LayoutJob::simple(text.to_string(), sub_font(&st.font, size), color, wrap);
    job.halign = Align::Center;
    let g = p.layout_job(job);
    let pos = Pos2::new(cx, if top { y } else { y - g.size().y });
    if st.boxed {
        // one box per line, hugging the text
        for row in &g.rows {
            let r = row.rect().translate(pos.to_vec2()).expand2(Vec2::new(size * 0.35, size * 0.08));
            p.rect_filled(r, CornerRadius::same((size * 0.18) as u8), black(0.62));
        }
    } else {
        let o = (size * 0.07).max(1.2);
        p.galley_with_override_text_color(pos + Vec2::new(0.0, o * 1.8), g.clone(), black(0.35));
        for i in 0..12 {
            let t = std::f32::consts::TAU * i as f32 / 12.0;
            p.galley_with_override_text_color(pos + Vec2::new(t.cos(), t.sin()) * o, g.clone(), black(0.85));
        }
    }
    p.galley(pos, g, color);
}

/// The spectrum as one soft curve: a thin line in the mark's gradient over
/// a fill that fades to nothing. Calm enough to sit beside the controls.
fn spectrum_curve(p: &Painter, rect: Rect, levels: &[f32]) {
    let n = levels.len();
    p.line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, white(0.07)));
    if n < 4 {
        return;
    }
    // light smoothing across bands, then Catmull-Rom between them
    let lv: Vec<f32> = (0..n)
        .map(|i| {
            let a = levels[i.saturating_sub(1)];
            let c = levels[(i + 1).min(n - 1)];
            (a + 2.0 * levels[i] + c) / 4.0
        })
        .collect();
    let at = |t: f32| -> f32 {
        let x = t * (n - 1) as f32;
        let i = (x.floor() as isize).clamp(0, n as isize - 2) as usize;
        let f = x - i as f32;
        let g = |k: isize| lv[(i as isize + k).clamp(0, n as isize - 1) as usize];
        let (p0, p1, p2, p3) = (g(-1), g(0), g(1), g(2));
        let v = 0.5 * (2.0 * p1 + (-p0 + p2) * f + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f * f + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f * f * f);
        v.clamp(0.0, 1.0)
    };
    let color = |t: f32| {
        if t < 0.5 {
            mix(Color32::from_rgb(247, 64, 102), ACCENT_2, t * 2.0)
        } else {
            mix(ACCENT_2, Color32::from_rgb(255, 192, 59), (t - 0.5) * 2.0)
        }
    };
    let steps = (rect.width() / 3.0).max(8.0) as usize;
    let h = rect.height() - 4.0;
    let mut mesh = Mesh::default();
    let mut line = vec![];
    for k in 0..=steps {
        let t = k as f32 / steps as f32;
        let x = rect.left() + rect.width() * t;
        let y = rect.bottom() - 1.0 - at(t) * h;
        let c = color(t);
        let base = mesh.vertices.len() as u32;
        mesh.vertices.push(Vertex { pos: Pos2::new(x, y), uv: WHITE_UV, color: c.gamma_multiply(0.28) });
        mesh.vertices.push(Vertex { pos: Pos2::new(x, rect.bottom()), uv: WHITE_UV, color: Color32::TRANSPARENT });
        if k > 0 {
            mesh.add_triangle(base - 2, base - 1, base);
            mesh.add_triangle(base - 1, base + 1, base);
        }
        line.push((Pos2::new(x, y), c));
    }
    p.add(Shape::mesh(mesh));
    for w in line.windows(2) {
        p.line_segment([w[0].0, w[1].0], Stroke::new(1.6, w[0].1.gamma_multiply(0.9)));
    }
}

fn info_tab(ui: &mut egui::Ui, v: &View) {
    card(ui, |ui| {
        if v.info.is_empty() {
            ui.label(RichText::new("No file open.").size(13.0).color(dim()));
        }
        for (k, val) in &v.info {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::new(92.0, 22.0), Sense::hover());
                ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, k, regular(13.0), white(0.55));
                ui.add(egui::Label::new(RichText::new(val).size(13.0).color(TEXT)).wrap());
            });
            ui.add_space(4.0);
        }
    });
}

/// Labelled slider with its value on the right; double click resets.
fn slider(ui: &mut egui::Ui, label: &str, val: &mut f32, range: std::ops::RangeInclusive<f32>, default: f32, fmt: &dyn Fn(f32) -> String) {
    ui.add_space(8.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 24.0), Sense::hover());
    let p = ui.painter().clone();
    p.text(rect.left_center(), Align2::LEFT_CENTER, label, regular(13.0), white(0.66));
    let rail = Rect::from_min_max(Pos2::new(rect.left() + 102.0, rect.top()), Pos2::new(rect.right() - 54.0, rect.bottom()));
    let r = ui.interact(rail, id(&format!("slider{label}")), Sense::click_and_drag()).on_hover_cursor(CursorIcon::PointingHand);
    let (lo, hi) = (*range.start(), *range.end());
    if r.double_clicked() {
        *val = default;
    } else if let Some(pp) = r.interact_pointer_pos().filter(|_| r.dragged() || r.is_pointer_button_down_on()) {
        let f = ((pp.x - rail.left()) / rail.width()).clamp(0.0, 1.0);
        let mut x = lo + (hi - lo) * f;
        if (x - default).abs() < (hi - lo) * 0.015 {
            x = default; // gentle snap to neutral
        }
        *val = x;
    }
    let f = ((*val - lo) / (hi - lo)).clamp(0.0, 1.0);
    let track = Rect::from_center_size(rail.center(), Vec2::new(rail.width(), 4.0));
    p.rect_filled(track, CornerRadius::same(2), white(0.18));
    let kx = track.left() + track.width() * f;
    p.rect_filled(track.with_max_x(kx), CornerRadius::same(2), ACCENT);
    let hov = r.hovered() || r.dragged();
    p.circle_filled(Pos2::new(kx, track.center().y), if hov { 8.0 } else { 7.0 }, Color32::WHITE);
    let changed = (*val - default).abs() > 1e-4;
    p.text(Pos2::new(rect.right(), rect.center().y), Align2::RIGHT_CENTER, fmt(*val), regular(12.5), if changed { TEXT } else { faint() });
}

fn stats_card(ctx: &egui::Context, v: &View, screen: Rect, chrome: f32) {
    let top = if v.fullscreen && chrome < 0.5 { 24.0 } else { TITLE_H + 16.0 };
    let r = egui::Area::new(id("stats")).fixed_pos(screen.min + Vec2::new(24.0, top)).order(egui::Order::Middle).interactable(false).show(ctx, |ui| {
        Frame::new()
            .fill(Color32::from_rgba_unmultiplied(26, 20, 28, 190))
            .stroke(Stroke::new(1.0, white(0.1)))
            .corner_radius(12)
            .inner_margin(Margin::symmetric(16, 14))
            .shadow(Shadow { offset: [0, 12], blur: 36, spread: 0, color: black(0.4) })
            .show(ui, |ui| {
                ui.set_width(372.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Statistics").font(semibold(13.0)).color(TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(RichText::new("Tab").size(12.0).color(faint())));
                });
                ui.add_space(6.0);
                for (k, val) in &v.stats {
                    ui.horizontal(|ui| {
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(86.0, 19.0), Sense::hover());
                        ui.painter().text(rect.left_center(), Align2::LEFT_CENTER, k, mono(12.5), white(0.5));
                        let col = if k == "Display" && val.contains(" 0 dropped") { GOOD } else { Color32::from_rgb(232, 232, 236) };
                        ui.label(RichText::new(val).font(mono(12.5)).color(col));
                    });
                }
                // frame-time graph
                ui.add_space(8.0);
                let (rect, _) = ui.allocate_exact_size(Vec2::new(372.0, 28.0), Sense::hover());
                let p = ui.painter();
                let n = 60usize;
                let bw = rect.width() / n as f32;
                // the interval frames should arrive at: the shown rate, not the display's
                let shown = v.out_fps;
                let budget = if shown > 1.0 { (1000.0 / shown.min(v.display_fps.max(1.0) as _)) as f32 } else { v.frame_budget_ms.max(1.0) };
                let ft = &v.frame_times;
                let start = ft.len().saturating_sub(n);
                for (i, &ms) in ft[start..].iter().enumerate() {
                    let h = (ms / (budget * 2.5) * rect.height()).clamp(2.0, rect.height());
                    let x = rect.left() + (n - (ft.len() - start) + i) as f32 * bw;
                    let bar = Rect::from_min_max(Pos2::new(x, rect.bottom() - h), Pos2::new(x + bw - 1.5, rect.bottom()));
                    p.rect_filled(bar, CornerRadius::same(1), if ms > budget * 1.5 { WARN } else { white(0.5) });
                }
                ui.add_space(4.0);
                let avg = if ft.is_empty() { 0.0 } else { ft[start..].iter().sum::<f32>() / (ft.len() - start) as f32 };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("frame time {avg:.1} ms")).font(mono(12.0)).color(white(0.5)));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(RichText::new(&v.gpu).font(mono(12.0)).color(white(0.5))));
                });
            });
    });
    frost(r.response.rect, 12.0, 1.0);
}

/// Undecorated window: resize from a 6 px border.
fn resize_edges(ctx: &egui::Context, screen: Rect, a: &mut Vec<Action>) {
    let Some(p) = ctx.input(|i| i.pointer.hover_pos()) else { return };
    let m = 6.0;
    let (l, r, t, b) = (p.x < screen.left() + m, p.x > screen.right() - m, p.y < screen.top() + m, p.y > screen.bottom() - m);
    use ResizeDirection as D;
    let (dir, icon) = match (l, r, t, b) {
        (true, _, true, _) => (D::NorthWest, CursorIcon::ResizeNorthWest),
        (_, true, true, _) => (D::NorthEast, CursorIcon::ResizeNorthEast),
        (true, _, _, true) => (D::SouthWest, CursorIcon::ResizeSouthWest),
        (_, true, _, true) => (D::SouthEast, CursorIcon::ResizeSouthEast),
        (true, ..) => (D::West, CursorIcon::ResizeWest),
        (_, true, ..) => (D::East, CursorIcon::ResizeEast),
        (_, _, true, _) => (D::North, CursorIcon::ResizeNorth),
        (_, _, _, true) => (D::South, CursorIcon::ResizeSouth),
        _ => return,
    };
    ctx.set_cursor_icon(icon);
    if ctx.input(|i| i.pointer.primary_pressed()) {
        a.push(Action::Resize(dir));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_entry_accepts_seconds_and_clock_times_in_range() {
        assert_eq!(parse_time("90", 100.0), Some(90.0));
        assert_eq!(parse_time("1:30.25", 100.0), Some(90.25));
        assert_eq!(parse_time("1:02:03", 4000.0), Some(3723.0));
        for text in ["", "-1", "1:60", "1:60:00", "1:2:3:4", "NaN", "2:00", "01::00"] {
            assert_eq!(parse_time(text, 120.0), None);
        }
    }

    #[test]
    fn presets_apply_on_click_even_when_already_selected() {
        fn choose(menu: bool, target: &str, items: impl Fn(&mut egui::Ui, &mut Vec<Action>)) -> Vec<Action> {
            let ctx = egui::Context::default();
            install_fonts(&ctx);
            install_style(&ctx);
            let run = |events, label: &str| {
                let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 600.0));
                let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
                let mut actions = Vec::new();
                let mut out = ctx.run_ui(input, |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        if menu {
                            ui.menu_button("Presets", |ui| {
                                menu_setup(ui);
                                items(ui, &mut actions);
                            });
                        } else {
                            dropdown(ui, "preset", "Presets", |ui| items(ui, &mut actions));
                        }
                    });
                });
                out.textures_delta.clear();
                let pos = out.shapes.iter().find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.job.text == label => Some(t.pos + t.galley.size() * 0.5),
                    _ => None,
                });
                (actions, pos)
            };
            let click = |label: &str| {
                let pos = run(vec![], label).1.unwrap_or_else(|| panic!("Missing preset control: {label}"));
                let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
                run(vec![egui::Event::PointerMoved(pos), button(true)], "");
                run(vec![button(false)], "").0
            };
            click("Presets");
            click(target)
        }

        let (profile_name, profile) = &dsp::PROFILES[1];
        let (eq_name, gains) = &dsp::PRESETS[1];
        let custom = DspParams { eq: *gains, bass: 4.0, night: true, ..Default::default() };
        for menu in [false, true] {
            let picture = choose(menu, "Vivid", |ui, a| picture_presets(ui, "Vivid", a));
            assert!(matches!(picture.as_slice(), [Action::PicturePreset(p)] if p.name == "Vivid"));
            let audio = choose(menu, profile_name, |ui, a| audio_profiles(ui, profile, a));
            assert!(matches!(audio.as_slice(), [Action::Dsp(p)] if p == profile));
            let eq = choose(menu, eq_name, |ui, a| eq_presets(ui, &custom, a));
            assert!(matches!(eq.as_slice(), [Action::Dsp(p)] if p == &custom));
        }
        let reset = choose(false, "Original", |ui, a| audio_profiles(ui, &custom, a));
        assert!(matches!(reset.as_slice(), [Action::Dsp(p)] if p.is_neutral()));
    }

    #[test]
    fn playlist_reveals_current_and_probes_visible_rows() {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        let mut list = crate::playlist::Playlist::new((0..100).map(|i| format!("Episode {i}.mp4")).collect());
        list.index = 50;
        let durations = HashMap::from([(list.files[49].clone(), 0.0), (list.files[51].clone(), 82.0)]);
        let run = |events, reveal| {
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(280.0, 240.0));
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let mut actions = Vec::new();
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| playlist_items(ui, &list, &durations, 3723.0, reveal, &mut actions));
            });
            out.textures_delta.clear();
            if reveal {
                for label in ["Episode 50.mp4", "1:02:03", "1:22", "—"] {
                    assert!(out.shapes.iter().any(|s| matches!(&s.shape, Shape::Text(t) if t.galley.job.text == label)), "{label}");
                }
            }
            actions
        };
        let probes = run(vec![], true);
        assert!(probes.iter().any(|a| matches!(a, Action::ProbeDuration(p) if p == &list.files[52])));
        assert!(probes.iter().all(|a| matches!(a, Action::ProbeDuration(p) if p != &list.files[50] && !durations.contains_key(p) && p != &list.files[0])));
        let click = |target| {
            let pos = ctx.read_response(id(target)).unwrap().rect.center();
            let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            run(vec![egui::Event::PointerMoved(pos), button(true)], false);
            let mut actions = run(vec![button(false)], false);
            actions.retain(|a| !matches!(a, Action::ProbeDuration(_)));
            actions
        };
        assert!(matches!(click("playlist_open_51").as_slice(), [Action::OpenItem(51)]));
        assert!(matches!(click("playlist_remove_51").as_slice(), [Action::RemoveItem(51)]));
    }

    #[test]
    fn empty_home_opens_files_and_removal_does_not_start_playback() {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        let thumbs = HashMap::new();
        let click = |library: &[LibItem], target: &str| {
            let run = |events| {
                let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 700.0));
                let mut actions = Vec::new();
                let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
                let mut out = ctx.run_ui(input, |ui| {
                    egui::CentralPanel::default().show(ui, |ui| Ui::home_body(ui, library, &thumbs, &mut actions));
                });
                out.textures_delta.clear();
                actions
            };
            run(vec![]);
            let pos = ctx.read_response(id(target)).unwrap().rect.center();
            let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            run(vec![egui::Event::PointerMoved(pos), button(true)]);
            run(vec![button(false)])
        };
        let mut items = vec![];
        assert!(matches!(click(&items, "empty_open").as_slice(), [Action::OpenDialog]));
        items.push(LibItem { path: "episode.mp4".into(), opened: 1, resume: 40.0, duration: Some(80.0), format: None });
        assert!(matches!(click(&items, "recent_remove_0").as_slice(), [Action::RemoveRecent(path)] if path == "episode.mp4"));
        items.clear();
        assert!(matches!(click(&items, "empty_open").as_slice(), [Action::OpenDialog]));
    }

    /// Drive the EQ sliders headlessly: press near the top of the 62 Hz rail
    /// and drag; the band must follow.
    #[test]
    fn eq_slider_follows_drag() {
        let ctx = egui::Context::default();
        let mut eq = [0.0f32; 10];
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0));
        let run = |events: Vec<egui::Event>, eq: &mut [f32; 10]| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| eq_sliders(ui, eq));
            });
            out.textures_delta.clear();
        };
        run(vec![], &mut eq);
        // panel margin 8, 10 columns over the available width
        let x = 8.0 + (400.0 - 16.0) / 10.0 * 1.5;
        let top = 8.0 + 14.0 + 10.0;
        let pos = Pos2::new(x, top);
        run(vec![egui::Event::PointerMoved(pos)], &mut eq);
        run(
            vec![egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() }],
            &mut eq,
        );
        run(vec![egui::Event::PointerMoved(pos + Vec2::new(0.0, 2.0))], &mut eq);
        println!("eq after drag: {eq:?}");
        assert!(eq[1] > 8.0, "62 Hz band did not move: {eq:?}");
    }

    /// One wheel notch up over the video = +5 % volume; a single click on
    /// the video asks for nothing (no pause).
    #[test]
    fn wheel_is_volume_click_is_nothing() {
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0));
        let mut steps = vec![];
        let mut run = |events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                if let Some(s) = wheel_volume_step(ui.ctx()) {
                    steps.push(s);
                }
            });
            out.textures_delta.clear();
        };
        run(vec![egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: Vec2::new(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: Default::default(),
        }]);
        run(vec![]);
        assert_eq!(steps.len(), 1);
        assert!((steps[0] - 0.05).abs() < 1e-6, "{steps:?}");
    }
}
