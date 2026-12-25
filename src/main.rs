//! Motio — a fast GPU video player with real-time frame interpolation.
//!
//! Window: the video fills a custom Windows-11-style frame; a slim title bar
//! (menus) and a one-row control deck float over it and hide during playback.
//! Video settings live in a side sheet (Ctrl+P); the home screen offers
//! "Continue watching". Help → Keyboard shortcuts (F1) lists every key.
//! Drag a video file onto the window to open it.

// Release builds are a GUI app: no console window behind the player.
// (`--sync-test` reattaches to the console it was started from.)
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod aspect;
mod audio;
mod clock;
mod dsp;
mod config;
mod intro;
mod media;
mod probe;
mod render;
mod shot;
mod subs;
mod sync;
mod ui;

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Fullscreen, Icon, Window, WindowId, WindowLevel};

use audio::AudioOut;
use clock::Clock;
use config::Config;
use media::{Cmd, Media, TargetFps, VideoFrame, VideoSettings};
use probe::{Previewer, Probe, Prober};
use render::Renderer;
use subs::SubEvent;
use ui::SubSel;

static SYNC_T0: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);

const VIDEO_EXTS: &[&str] = &[
    "mp4", "mkv", "avi", "mov", "webm", "m4v", "ts", "m2ts", "mts", "wmv", "flv", "mpg", "mpeg", "3gp", "ogv", "vob", "hevc", "264",
];

struct Args {
    path: Option<String>,
    sub: Option<String>,
    start: Option<f64>,
    fps: Option<u32>,
    interpolate: Option<bool>,
    enhance: Option<bool>,
}

fn parse_args() -> Args {
    let mut a = Args { path: None, sub: None, start: None, fps: None, interpolate: None, enhance: None };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--fps" => a.fps = it.next().and_then(|v| v.parse().ok()),
            "--sub" => a.sub = it.next(),
            "--start" => a.start = it.next().and_then(|v| v.parse().ok()),
            "--no-interp" => a.interpolate = Some(false),
            "--no-enhance" => a.enhance = Some(false),
            _ => a.path = Some(s),
        }
    }
    a
}

const SPEEDS: &[f64] = &[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0];

fn step_speed(cur: f64, dir: i32) -> f64 {
    if dir > 0 {
        SPEEDS.iter().copied().find(|&s| s > cur + 1e-3).unwrap_or(cur)
    } else {
        SPEEDS.iter().rev().copied().find(|&s| s < cur - 1e-3).unwrap_or(cur)
    }
}

fn fmt_speed(s: f64) -> String {
    format!("{}×", format!("{s:.2}").trim_end_matches('0').trim_end_matches('.'))
}

fn is_video(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| VIDEO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

struct Session {
    media: Media,
    clock: Arc<Clock>,
    queue: VecDeque<VideoFrame>,
    epoch: u64,
    name: String,
    last_pts: f64,
    /// Target of a seek whose first frame is not on screen yet, so rapid
    /// repeated seeks (holding →) accumulate instead of restarting from the
    /// old position each time.
    pending_seek: Option<f64>,
    /// The frame on screen (for screenshots).
    shown: Option<VideoFrame>,
    /// Time of the interpolated frame a decoded stand-in was asked for (see
    /// `tick`).
    still_for: Option<f64>,
    audio_track: Option<usize>,
    sub: SubSel,
    /// Subtitle files found next to the video or loaded by hand.
    externals: Vec<String>,
    /// Seconds added to subtitle times (+ = later).
    sub_delay: f64,
    /// Subtitle events before auto-sync, for undo.
    sub_orig: Option<Vec<SubEvent>>,
    /// Result of the last auto-sync, for the UI.
    synced: Option<String>,
    /// When the end of the file was reached (for auto-next).
    ended: Option<Instant>,
    /// Stopped at the end; the play button offers replay.
    finished: bool,
    /// Detected opening (chapter metadata or repeated audio across episodes).
    intro: Option<intro::Intro>,
}

/// Audio intro detection running in the background.
struct IntroJob {
    path: String,
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<Result<Option<intro::Intro>, String>>,
}

/// Auto-sync running in the background.
struct SyncJob {
    progress: Arc<AtomicU32>,
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<Result<sync::Fit, String>>,
    /// The subtitle events it started from.
    orig: Vec<SubEvent>,
}

#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    shown: u32,
    dropped: u32,
    fps: f32,
    drop_rate: u32,
}

struct App {
    audio: Option<AudioOut>,
    renderer: Option<Renderer>,
    session: Option<Session>,
    ui: Option<ui::Ui>,
    initial_path: Option<String>,
    interpolate: bool,
    enhance: bool,
    settings: VideoSettings,
    /// Interpolation target follows the display refresh rate.
    fps_auto: bool,
    display: TargetFps,
    volume: f32,
    muted: bool,
    on_top: bool,
    /// Window follows the video's aspect ratio when resized.
    lock_aspect: bool,
    show_stats: bool,
    recent: Vec<String>,
    /// Per file: (last opened, unix seconds; resume position).
    history: HashMap<String, (u64, f64)>,
    prober: Prober,
    previewer: Previewer,
    /// Facts about recent files (thumbnails go straight to the UI).
    probes: HashMap<String, Probe>,
    /// Probe requests sent: path → position the thumbnail was taken at.
    probe_asked: HashMap<String, f64>,
    /// Intervals between presented frames, ms.
    frame_times: VecDeque<f32>,
    last_frame: Option<Instant>,
    /// Mini player: the window geometry and on-top state to restore.
    mini: Option<(PhysicalPosition<i32>, PhysicalSize<u32>, bool)>,
    /// Current file and the playable files next to it (for PgUp / PgDn).
    current: Option<String>,
    siblings: Vec<String>,
    /// Last resize event; the filter graph is resized once it settles.
    pending_resize: Option<Instant>,
    video_rect: (u32, u32, u32, u32),
    stats: Stats,
    /// Statistics card rows (refreshed twice a second).
    stats_rows: Vec<(String, String)>,
    /// MOTIO_TITLE_STATS=1 puts the stats in the window title (handy for tests).
    title_stats: bool,
    modifiers: ModifiersState,
    quit: bool,
    speed: f64,
    dsp: dsp::DspParams,
    autoplay: bool,
    sub_style: ui::SubStyle,
    hide_ads: bool,
    /// Show the original picture (enhancement off) for comparison.
    compare: bool,
    spectrum: dsp::Spectrum,
    tap: Vec<f32>,
    last_spectrum: Option<Instant>,
    last_audio_log: Option<Instant>,
    sync: Option<SyncJob>,
    intro_job: Option<IntroJob>,
    /// Window height in physical pixels, 0 = the video's native size.
    window_height: u32,
    /// External subtitle files decoded in the background: (path, events).
    sub_tx: mpsc::Sender<(String, Result<Vec<SubEvent>, String>)>,
    sub_rx: mpsc::Receiver<(String, Result<Vec<SubEvent>, String>)>,
    /// Subtitle file to load with the first file (--sub).
    initial_sub: Option<String>,
    /// Where to start the first file (--start seconds).
    initial_start: Option<f64>,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl App {
    fn toast(&mut self, msg: impl Into<String>) {
        if let Some(u) = self.ui.as_mut() {
            u.toast(msg);
        }
    }

    fn toast2(&mut self, title: impl Into<String>, detail: impl Into<String>) {
        if let Some(u) = self.ui.as_mut() {
            u.toast2(title, detail);
        }
    }

    /// Ask the background prober for a file's facts and thumbnail (at the
    /// resume position), unless that was already asked for.
    fn request_probe(&mut self, path: &str) {
        if path.contains("://") {
            return;
        }
        let at = self.history.get(path).map(|h| h.1).unwrap_or(0.0);
        if self.probe_asked.get(path).is_some_and(|&a| (a - at).abs() < 1.0) {
            return;
        }
        self.probe_asked.insert(path.to_string(), at);
        self.prober.request(path, at);
    }

    /// Store where the current file was left, for "Continue watching".
    fn remember_position(&mut self) {
        let (Some(s), Some(path)) = (self.session.as_ref(), self.current.clone()) else { return };
        let d = s.media.info.duration;
        let pos = s.pending_seek.unwrap_or(s.last_pts);
        let keep = pos > 10.0 && (d <= 0.0 || pos < d - 20.0);
        let e = self.history.entry(path.clone()).or_insert((now_unix(), 0.0));
        e.1 = if keep { pos } else { 0.0 };
        self.request_probe(&path);
    }

    /// The monitor's exact refresh rate (59.94 Hz stays 59.94, so there is no
    /// periodic dropped/repeated frame).
    fn display_target(&self) -> TargetFps {
        let mhz = self
            .renderer
            .as_ref()
            .and_then(|r| r.window.current_monitor())
            .and_then(|m| m.refresh_rate_millihertz())
            .filter(|&m| m >= 30_000)
            .unwrap_or(60_000);
        let expr = if mhz % 1000 == 0 { (mhz / 1000).to_string() } else { format!("{mhz}/1000") };
        TargetFps { fps: mhz as f64 / 1000.0, expr }
    }

    fn push_settings(&mut self) {
        if let Some(s) = &self.session {
            s.media.set_settings(&self.settings);
        }
    }

    /// Tell the decoder the on-screen video size so libplacebo scales to it.
    fn apply_output_size(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let (_, _, aw, ah) = self.video_rect;
        if aw < 2 || ah < 2 {
            return;
        }
        let (w, h) = render::fit((aw, ah), (s.media.info.width, s.media.info.height));
        s.media.set_output_size(w, h);
    }

    fn open(&mut self, path: &str) {
        self.cancel_intro();
        self.remember_position();
        self.session = None; // stops the old decode thread
        if let Some(r) = self.renderer.as_mut() {
            r.clear();
        }
        if let Some(a) = &self.audio {
            a.shared.flush_and_wait();
            a.shared.paused.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let clock = Arc::new(Clock::new(self.audio.as_ref().map(|a| a.shared.clone())));
        match Media::open(path, self.settings.clone(), self.interpolate, self.enhance, self.speed, clock.clone(), self.audio.as_ref()) {
            Ok(media) => {
                let info = media.info.clone();
                log::info!(
                    "opened {path}: {}x{} @ {:.3} fps, {:.1}s, audio={} → target {:.3} fps",
                    info.width, info.height, info.fps, info.duration, info.has_audio, self.settings.target.fps
                );
                if let Some(r) = &self.renderer {
                    fit_window(&r.window, info.width, info.height, self.window_height);
                }
                let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string());
                let externals = subs::find_external(path);
                let chapter_intro = intro::from_chapters(&info.chapters, info.duration);
                let can_audio_intro = info.has_audio && !path.contains("://");
                self.session = Some(Session {
                    media,
                    clock,
                    queue: VecDeque::new(),
                    epoch: 0,
                    name,
                    last_pts: 0.0,
                    pending_seek: None,
                    shown: None,
                    still_for: None,
                    audio_track: info.audio_index,
                    sub: SubSel::Off,
                    externals: externals.clone(),
                    sub_delay: 0.0,
                    sub_orig: None,
                    synced: None,
                    ended: None,
                    finished: false,
                    intro: chapter_intro,
                });
                if let Some(j) = self.sync.take() {
                    j.cancel.store(true, Ordering::Relaxed);
                }
                self.compare = false;
                self.dsp_apply();
                if let Some(sub) = self.initial_sub.take() {
                    if let Some(s) = self.session.as_mut() {
                        s.externals.push(sub.clone());
                    }
                    self.set_sub(SubSel::External(sub));
                } else if let Some(first) = externals.first() {
                    self.set_sub(SubSel::External(first.clone()));
                }
                self.current = Some(path.to_string());
                self.siblings = siblings(path);
                if can_audio_intro && chapter_intro.is_none() {
                    self.start_intro_job(path);
                }
                self.recent.retain(|r| !r.eq_ignore_ascii_case(path));
                self.recent.insert(0, path.to_string());
                self.recent.truncate(10);
                let resume = self.history.get(path).map(|h| h.1).unwrap_or(0.0);
                self.history.insert(path.to_string(), (now_unix(), resume));
                self.save_config();
                self.apply_output_size();
                self.request_probe(path);
                self.previewer.open(path);
                if let Some(u) = self.ui.as_mut() {
                    u.clear_previews();
                }
                if resume > 5.0 && (info.duration <= 0.0 || resume < info.duration - 20.0) {
                    self.seek_to(resume);
                    self.toast2("Resumed", ui::fmt_time(resume, info.duration >= 3600.0));
                }
            }
            Err(e) => {
                log::error!("{e:#}");
                self.toast("Cannot open this file");
            }
        }
    }

    fn close(&mut self) {
        if let Some(j) = self.sync.take() {
            j.cancel.store(true, Ordering::Relaxed);
        }
        self.cancel_intro();
        self.remember_position();
        self.save_config();
        self.previewer.close();
        if let Some(u) = self.ui.as_mut() {
            u.clear_previews();
        }
        self.session = None;
        self.current = None;
        self.siblings.clear();
        if let Some(r) = self.renderer.as_mut() {
            r.clear();
            r.window.set_title("Motio");
        }
        if let Some(a) = &self.audio {
            a.shared.flush_and_wait();
        }
    }

    fn cancel_intro(&mut self) {
        if let Some(j) = self.intro_job.take() {
            j.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Decode the audio of this file and its siblings in the background.
    fn start_intro_job(&mut self, path: &str) {
        let sibs: Vec<String> = self.siblings.iter().filter(|p| !intro::same_file(p, path)).cloned().collect();
        if sibs.is_empty() {
            return;
        }
        let owned = path.to_string();
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let (c, p) = (cancel.clone(), owned.clone());
        let spawned = std::thread::Builder::new().name("motio-intro".into()).spawn(move || {
            let _ = tx.send(intro::detect(&p, &sibs, &c));
        });
        match spawned {
            Ok(_) => self.intro_job = Some(IntroJob { path: owned, cancel, rx }),
            Err(e) => log::warn!("intro detector: {e}"),
        }
    }

    fn skip_intro(&mut self) {
        let Some(end) = self.session.as_ref().and_then(|s| s.intro).map(|i| i.end) else { return };
        self.seek_to(end);
        self.toast("Intro skipped");
    }

    fn set_window_height(&mut self, height: u32) {
        if !matches!(height, 0 | 720 | 1080 | 1440 | 2160) {
            return;
        }
        self.window_height = height;
        self.save_config();
        if self.mini.is_some() {
            self.toggle_mini();
        }
        let Some(r) = self.renderer.as_ref() else { return };
        let Some(s) = self.session.as_ref() else { return };
        let w = &r.window;
        if w.fullscreen().is_some() {
            w.set_fullscreen(None);
        }
        if w.is_maximized() {
            w.set_maximized(false);
        }
        fit_window(w, s.media.info.width, s.media.info.height, height);
        self.toast2("Window size", ui::window_size_label(height));
    }

    fn open_dialog(&mut self) {
        let mut d = rfd::FileDialog::new()
            .set_title("Open video")
            .add_filter("Video files", VIDEO_EXTS)
            .add_filter("All files", &["*"]);
        if let Some(dir) = self.current.as_deref().and_then(|c| Path::new(c).parent()) {
            d = d.set_directory(dir);
        }
        if let Some(r) = &self.renderer {
            d = d.set_parent(&*r.window);
        }
        if let Some(p) = d.pick_file() {
            self.open(&p.to_string_lossy());
        }
    }

    fn open_folder(&mut self) {
        let mut d = rfd::FileDialog::new().set_title("Open folder");
        if let Some(dir) = self.current.as_deref().and_then(|c| Path::new(c).parent()) {
            d = d.set_directory(dir);
        }
        if let Some(r) = &self.renderer {
            d = d.set_parent(&*r.window);
        }
        let Some(dir) = d.pick_folder() else { return };
        let mut files: Vec<String> = std::fs::read_dir(&dir)
            .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_file() && is_video(p)).map(|p| p.to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        files.sort_by_key(|f| f.to_lowercase());
        match files.first() {
            Some(f) => {
                let f = f.clone();
                self.open(&f);
            }
            None => self.toast("No videos in this folder"),
        }
    }

    /// Small always-on-top window in the screen corner; again to restore.
    fn toggle_mini(&mut self) {
        let Some(r) = self.renderer.as_ref() else { return };
        let w = &r.window;
        if w.fullscreen().is_some() {
            w.set_fullscreen(None);
        }
        if let Some((pos, size, top)) = self.mini.take() {
            w.set_min_inner_size(Some(LogicalSize::new(320.0, 180.0)));
            let _ = w.request_inner_size(size);
            w.set_outer_position(pos);
            if !top {
                self.on_top = false;
                w.set_window_level(WindowLevel::Normal);
            }
        } else {
            if w.is_maximized() {
                w.set_maximized(false);
            }
            self.mini = Some((w.outer_position().unwrap_or_default(), w.inner_size(), self.on_top));
            let dpi = w.scale_factor();
            let (vw, vh) = self.session.as_ref().map(|s| (s.media.info.width.max(1) as f64, s.media.info.height.max(1) as f64)).unwrap_or((16.0, 9.0));
            let mw = 480.0 * dpi;
            let mh = (mw * vh / vw).clamp(220.0 * dpi, 480.0 * dpi);
            w.set_min_inner_size(Some(LogicalSize::new(320.0, 180.0)));
            let _ = w.request_inner_size(PhysicalSize::new(mw as u32, mh as u32));
            if let Some(m) = w.current_monitor() {
                let (mp, ms) = (m.position(), m.size());
                let x = mp.x + ms.width as i32 - mw as i32 - (24.0 * dpi) as i32;
                let y = mp.y + ms.height as i32 - mh as i32 - (72.0 * dpi) as i32;
                w.set_outer_position(PhysicalPosition::new(x, y));
            }
            self.on_top = true;
            w.set_window_level(WindowLevel::AlwaysOnTop);
        }
    }

    fn sibling(&self, step: isize) -> Option<String> {
        let cur = self.current.as_ref()?;
        let i = self.siblings.iter().position(|s| s == cur)? as isize + step;
        self.siblings.get(usize::try_from(i).ok()?).cloned()
    }

    fn open_sibling(&mut self, step: isize) {
        if let Some(p) = self.sibling(step) {
            self.open(&p);
        }
    }

    fn seek_by(&mut self, delta: f64) {
        let Some(s) = self.session.as_ref() else { return };
        let now = s.pending_seek.or_else(|| s.clock.now()).unwrap_or(s.last_pts);
        self.seek_to(now + delta);
        self.toast(format!("{}{:.0} s", if delta < 0.0 { "−" } else { "+" }, delta.abs()));
    }

    fn seek_to(&mut self, t: f64) {
        let Some(s) = self.session.as_mut() else { return };
        let mut t = t.max(0.0);
        if s.media.info.duration > 0.0 {
            t = t.min((s.media.info.duration - 0.5).max(0.0));
        }
        s.media.send(Cmd::Seek(t));
        s.epoch += 1;
        s.queue.clear();
        s.pending_seek = Some(t);
        s.finished = false;
    }

    fn stop(&mut self) {
        if let Some(s) = &self.session {
            s.clock.set_paused(true);
        }
        self.seek_to(0.0);
    }

    fn toggle_interp(&mut self) {
        self.interpolate = !self.interpolate;
        if let Some(s) = self.session.as_mut() {
            s.media.send(Cmd::SetInterpolation(self.interpolate));
            s.epoch += 1;
            s.queue.clear();
        }
        if self.interpolate {
            let src = self.session.as_ref().map(|s| s.media.info.fps).unwrap_or(0.0);
            let detail = if src > 0.0 { format!("{src:.3} → {:.0} fps", self.settings.target.fps) } else { format!("{:.0} fps", self.settings.target.fps) };
            self.toast2("Interpolation on", detail);
        } else {
            self.toast("Interpolation off");
        }
    }

    fn toggle_enhance(&mut self) {
        self.enhance = !self.enhance;
        if let Some(s) = &self.session {
            s.media.set_enhance(self.enhance);
        }
        if self.enhance {
            self.toast2("Enhancement on", ui::label_of(ui::UPSCALERS, self.settings.upscaler));
        } else {
            self.toast("Enhancement off");
        }
    }

    fn set_target_fps(&mut self, fps: Option<u32>) {
        match fps {
            None => {
                self.fps_auto = true;
                self.settings.target = self.display.clone();
            }
            Some(f) => {
                self.fps_auto = false;
                self.settings.target = TargetFps { fps: f as f64, expr: f.to_string() };
            }
        }
        self.push_settings();
        self.toast(format!("Interpolate to {:.2} fps", self.settings.target.fps).replace(".00", ""));
    }

    fn toggle_pause(&mut self) {
        if self.session.as_ref().is_some_and(|s| s.finished) {
            self.seek_to(0.0);
            if let Some(s) = &self.session {
                s.clock.set_paused(false);
            }
            return;
        }
        if let Some(s) = &self.session {
            s.clock.set_paused(!s.clock.paused());
        }
    }

    fn apply_volume(&self) {
        if let Some(a) = &self.audio {
            a.shared.set_volume(if self.muted { 0.0 } else { self.volume });
        }
    }

    fn set_volume(&mut self, v: f32) {
        self.volume = v.clamp(0.0, 2.0);
        self.muted = false;
        self.apply_volume();
    }

    fn volume_by(&mut self, d: f32) {
        self.set_volume(self.volume + d); // the UI shows the level
    }

    fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        self.apply_volume();
    }

    fn toggle_fullscreen(&self) {
        if let Some(r) = &self.renderer {
            let w = &r.window;
            w.set_fullscreen(if w.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) });
        }
    }

    /// The video's aspect ratio, when the window should follow it now.
    fn locked_aspect(&self) -> Option<f64> {
        let r = self.renderer.as_ref()?;
        let s = self.session.as_ref()?;
        if !self.lock_aspect || r.window.fullscreen().is_some() || r.window.is_maximized() {
            return None;
        }
        let (w, h) = (s.media.info.width, s.media.info.height);
        (w > 0 && h > 0).then(|| w as f64 / h as f64)
    }

    fn toggle_lock_aspect(&mut self) {
        self.lock_aspect = !self.lock_aspect;
        if self.lock_aspect {
            self.snap_to_aspect();
        }
        self.save_config();
        self.toast(if self.lock_aspect { "Window locked to video shape" } else { "Window shape free" });
    }

    /// Trim the window to the video's shape now (keeps the width, or the
    /// height if the screen is too short), so no black bars remain.
    fn snap_to_aspect(&mut self) {
        let Some(r) = self.renderer.as_ref() else { return };
        let Some(s) = self.session.as_ref() else { return };
        let w = &r.window;
        if w.fullscreen().is_some() {
            w.set_fullscreen(None);
        }
        if w.is_maximized() {
            w.set_maximized(false);
        }
        let (vw, vh) = (s.media.info.width.max(1) as f64, s.media.info.height.max(1) as f64);
        let a = vw / vh;
        let cur = w.inner_size();
        let max_h = w.current_monitor().map(|m| m.size().height as f64 * 0.92).unwrap_or(f64::MAX);
        let (mut nw, mut nh) = (cur.width as f64, cur.width as f64 / a);
        if nh > max_h {
            nh = max_h;
            nw = nh * a;
        }
        let _ = w.request_inner_size(PhysicalSize::new(nw.round() as u32, nh.round() as u32));
    }

    fn toggle_on_top(&mut self) {
        self.on_top = !self.on_top;
        if let Some(r) = &self.renderer {
            r.window.set_window_level(if self.on_top { WindowLevel::AlwaysOnTop } else { WindowLevel::Normal });
        }
        self.toast(if self.on_top { "Always on top" } else { "Always on top off" });
    }

    fn save_config(&self) {
        Config {
            volume: self.volume,
            muted: self.muted,
            interpolate: self.interpolate,
            enhance: self.enhance,
            fps: if self.fps_auto { None } else { Some(self.settings.target.fps.round() as u32) },
            quality: self.settings.quality,
            upscaler: self.settings.upscaler,
            downscaler: self.settings.downscaler,
            deband: self.settings.deband,
            sharpen: self.settings.sharpen,
            picture: [self.settings.brightness, self.settings.contrast, self.settings.saturation, self.settings.gamma, self.settings.hue],
            recent: self.recent.clone(),
            history: self.history.clone(),
            dsp: self.dsp.clone(),
            autoplay: self.autoplay,
            lock_aspect: self.lock_aspect,
            sub_style: self.sub_style.clone(),
            hide_ads: self.hide_ads,
            window_height: self.window_height,
        }
        .save();
    }

    fn view(&self) -> ui::View {
        let (fullscreen, maximized, gpu) = match &self.renderer {
            Some(r) => (r.window.fullscreen().is_some(), r.window.is_maximized(), r.adapter_name.clone()),
            None => (false, false, String::new()),
        };
        let mut v = ui::View {
            has_media: false,
            name: String::new(),
            pos: 0.0,
            duration: 0.0,
            paused: false,
            finished: false,
            volume: self.volume,
            muted: self.muted,
            has_audio: false,
            interp_on: self.interpolate,
            interp_active: false,
            interp_engine: "",
            src_fps: 0.0,
            out_fps: 0.0,
            display_fps: self.display.fps,
            enhance_on: self.enhance,
            enhanced: None,
            settings: self.settings.clone(),
            fps_auto: self.fps_auto,
            fullscreen,
            maximized,
            on_top: self.on_top,
            lock_aspect: self.lock_aspect,
            mini: self.mini.is_some(),
            show_stats: self.show_stats,
            stats: if self.show_stats { self.stats_rows.clone() } else { vec![] },
            frame_times: if self.show_stats { self.frame_times.iter().copied().collect() } else { vec![] },
            frame_budget_ms: (1000.0 / self.display.fps.max(1.0)) as f32,
            info: vec![],
            chapters: vec![],
            library: self
                .recent
                .iter()
                .map(|p| {
                    let (opened, resume) = self.history.get(p).copied().unwrap_or((0, 0.0));
                    let pr = self.probes.get(p);
                    ui::LibItem { path: p.clone(), opened, resume, duration: pr.map(|x| x.duration).filter(|d| *d > 0.0), format: pr.map(|x| x.format()) }
                })
                .collect(),
            has_prev: self.sibling(-1).is_some(),
            has_next: self.sibling(1).is_some(),
            gpu,
            speed: self.speed,
            audio_tracks: vec![],
            audio_track: None,
            sub_tracks: vec![],
            sub: SubSel::Off,
            sub_delay: 0.0,
            sub_style: self.sub_style.clone(),
            hide_ads: self.hide_ads,
            sub_now: vec![],
            video_size: (0, 0),
            sub_can_sync: false,
            sync_progress: self.sync.as_ref().map(|j| j.progress.load(Ordering::Relaxed) as f32 / 1000.0),
            synced: None,
            dsp: self.dsp.clone(),
            spectrum: self.spectrum.levels.clone(),
            autoplay: self.autoplay,
            compare: self.compare,
            intro: None,
            window_height: self.window_height,
        };
        if let Some(s) = &self.session {
            let st = s.media.status.lock().unwrap().clone();
            v.has_media = true;
            v.name = s.name.clone();
            v.pos = s.pending_seek.unwrap_or(s.last_pts);
            v.duration = s.media.info.duration;
            v.paused = s.clock.paused();
            v.finished = s.finished;
            v.has_audio = s.media.info.has_audio;
            v.interp_active = st.interpolating;
            v.interp_engine = st.engine;
            v.src_fps = s.media.info.fps;
            v.out_fps = if st.interpolating { st.out_fps } else { s.media.info.fps };
            v.enhanced = st.enhanced;
            let i = &s.media.info;
            v.chapters = i.chapters.clone();
            v.video_size = (i.width, i.height);
            v.intro = s.intro.map(|x| (x.start, x.end));
            v.audio_tracks = i.audio_tracks.clone();
            v.audio_track = s.audio_track;
            v.sub_tracks = i.sub_tracks.iter().map(|(idx, l)| (SubSel::Embedded(*idx), l.clone())).collect();
            for e in &s.externals {
                let p = self.current.as_deref().unwrap_or("");
                v.sub_tracks.push((SubSel::External(e.clone()), subs::external_label(p, e)));
            }
            v.sub = s.sub.clone();
            v.sub_delay = s.sub_delay;
            v.synced = s.synced.clone();
            {
                let store = s.media.subs.lock().unwrap();
                v.sub_can_sync = store.complete && !store.events.is_empty() && i.has_audio;
                let t = v.pos - s.sub_delay;
                v.sub_now = store.at(t).filter(|e| !(self.hide_ads && e.ad)).cloned().collect();
            }
            let mut info = vec![
                ("Name".to_string(), s.name.clone()),
                ("Video".to_string(), format!("{} · {}×{}", i.codec, i.width, i.height)),
                ("Frame rate".to_string(), format!("{:.3} fps", i.fps)),
                ("Duration".to_string(), ui::fmt_time(i.duration, true)),
            ];
            if let Some(h) = i.hdr {
                info.push(("HDR".to_string(), format!("{h} · tone-mapped to SDR")));
            }
            info.push(("Audio".to_string(), if i.audio.is_empty() { "None".to_string() } else { i.audio.clone() }));
            if !i.chapters.is_empty() {
                info.push(("Chapters".to_string(), i.chapters.len().to_string()));
            }
            if let Some(x) = s.intro {
                let long = i.duration >= 3600.0;
                info.push(("Intro".to_string(), format!("{} – {}", ui::fmt_time(x.start, long), ui::fmt_time(x.end, long))));
            }
            if let Some(dir) = self.current.as_deref().and_then(|c| Path::new(c).parent()) {
                info.push(("Folder".to_string(), dir.to_string_lossy().into_owned()));
            }
            v.info = info;
        }
        v
    }

    fn apply(&mut self, action: ui::Action) {
        use ui::Action as A;
        match action {
            A::OpenDialog => self.open_dialog(),
            A::OpenFolder => self.open_folder(),
            A::ToggleMini => self.toggle_mini(),
            A::ToggleLockAspect => self.toggle_lock_aspect(),
            A::FitToVideo => self.snap_to_aspect(),
            A::Open(p) => self.open(&p),
            A::ClearRecent => {
                self.recent.clear();
                self.save_config();
            }
            A::Close => self.close(),
            A::Quit => self.quit = true,
            A::TogglePause => self.toggle_pause(),
            A::Stop => self.stop(),
            A::SeekTo(t) => self.seek_to(t),
            A::SeekBy(d) => self.seek_by(d),
            A::Prev => self.open_sibling(-1),
            A::Next => self.open_sibling(1),
            A::ToggleInterp => self.toggle_interp(),
            A::ToggleEnhance => self.toggle_enhance(),
            A::TargetFps(f) => self.set_target_fps(f),
            A::Settings(s) => {
                self.settings = s;
                self.push_settings();
            }
            A::SetVolume(v) => self.set_volume(v),
            A::VolumeBy(d) => self.volume_by(d),
            A::ToggleMute => self.toggle_mute(),
            A::ToggleFullscreen => self.toggle_fullscreen(),
            A::ToggleOnTop => self.toggle_on_top(),
            A::ToggleStats => self.show_stats = !self.show_stats,
            A::Minimize => {
                if let Some(r) = &self.renderer {
                    r.window.set_minimized(true);
                }
            }
            A::ToggleMaximize => {
                if let Some(r) = &self.renderer {
                    r.window.set_maximized(!r.window.is_maximized());
                }
            }
            A::DragWindow => {
                if let Some(r) = &self.renderer {
                    let _ = r.window.drag_window();
                }
            }
            A::Resize(d) => {
                if let Some(r) = &self.renderer {
                    let _ = r.window.drag_resize_window(d);
                }
            }
            A::SetSpeed(sp) => self.set_speed(sp),
            A::SetAudioTrack(i) => self.set_audio_track(i),
            A::SetSub(sel) => self.set_sub(sel),
            A::LoadSubFile => self.load_sub_dialog(),
            A::SubDelay(d) => self.set_sub_delay(d),
            A::SubStyle(st) => {
                self.sub_style = st;
                self.save_config();
            }
            A::ToggleHideAds => {
                self.hide_ads = !self.hide_ads;
                self.save_config();
            }
            A::SyncSubs => self.start_sync(),
            A::CancelSync => {
                if let Some(j) = self.sync.take() {
                    j.cancel.store(true, Ordering::Relaxed);
                    self.toast("Sync cancelled");
                }
            }
            A::UndoSync => self.undo_sync(),
            A::Dsp(p) => {
                self.dsp = p;
                self.dsp_apply();
                self.save_config();
            }
            A::ToggleAutoplay => {
                self.autoplay = !self.autoplay;
                self.save_config();
                self.toast(if self.autoplay { "Auto-play next file on" } else { "Auto-play next file off" });
            }
            A::ToggleCompare => self.toggle_compare(),
            A::Screenshot => self.screenshot(),
            A::SkipIntro => self.skip_intro(),
            A::SetWindowHeight(h) => self.set_window_height(h),
            A::ToggleSettingsPanel | A::About | A::Shortcuts | A::OpenUrlDialog => {} // handled by the UI
        }
    }

    fn on_key(&mut self, key: Key) {
        let ctrl = self.modifiers.control_key();
        // A text field (Open URL) has the keyboard: only Esc reaches the player.
        if self.ui.as_ref().is_some_and(|u| u.wants_keyboard()) {
            if key == Key::Named(NamedKey::Escape) {
                if let Some(u) = self.ui.as_mut() {
                    u.escape();
                }
            }
            return;
        }
        match key.as_ref() {
            Key::Named(NamedKey::Space) => self.toggle_pause(),
            Key::Named(NamedKey::Tab) => self.show_stats = !self.show_stats,
            Key::Named(NamedKey::ArrowLeft) => self.seek_by(if ctrl { -30.0 } else { -5.0 }),
            Key::Named(NamedKey::ArrowRight) => self.seek_by(if ctrl { 30.0 } else { 5.0 }),
            Key::Named(NamedKey::ArrowUp) => self.volume_by(0.05),
            Key::Named(NamedKey::ArrowDown) => self.volume_by(-0.05),
            Key::Named(NamedKey::Home) => self.seek_to(0.0),
            Key::Named(NamedKey::Backspace) => self.set_speed(1.0),
            Key::Named(NamedKey::PageUp) => self.open_sibling(-1),
            Key::Named(NamedKey::PageDown) => self.open_sibling(1),
            Key::Named(NamedKey::F1) => {
                if let Some(u) = self.ui.as_mut() {
                    u.show_shortcuts();
                }
            }
            Key::Named(NamedKey::F11) => self.toggle_fullscreen(),
            Key::Named(NamedKey::Escape) => {
                let handled = self.ui.as_mut().is_some_and(|u| u.escape());
                let fs = self.renderer.as_ref().is_some_and(|r| r.window.fullscreen().is_some());
                if !handled && fs {
                    self.toggle_fullscreen();
                }
            }
            Key::Character(c) => {
                let c = c.to_ascii_lowercase();
                match (ctrl, c.as_str()) {
                    (true, "o") => self.open_dialog(),
                    (true, "w") => self.close(),
                    (true, "m") => self.toggle_mini(),
                    (true, "u") => {
                        if let Some(u) = self.ui.as_mut() {
                            u.open_url_dialog();
                        }
                    }
                    (true, "q") => self.quit = true,
                    (true, "s") => self.screenshot(),
                    (true, "p") => {
                        if let Some(u) = self.ui.as_mut() {
                            u.toggle_settings();
                        }
                    }
                    (false, "f") => self.toggle_fullscreen(),
                    (false, "i") => self.toggle_interp(),
                    (false, "e") => self.toggle_enhance(),
                    (false, "m") => self.toggle_mute(),
                    (false, "t") => self.toggle_on_top(),
                    (false, "s") => self.stop(),
                    (false, "c") => self.cycle_sub(),
                    (false, "a") => self.cycle_audio(),
                    (false, "b") => self.toggle_compare(),
                    (false, "z") => self.set_sub_delay(self.session.as_ref().map(|s| s.sub_delay).unwrap_or(0.0) - 0.1),
                    (false, "x") => self.set_sub_delay(self.session.as_ref().map(|s| s.sub_delay).unwrap_or(0.0) + 0.1),
                    (false, "[") => self.set_speed(step_speed(self.speed, -1)),
                    (false, "]") => self.set_speed(step_speed(self.speed, 1)),
                    (false, "n") => self.open_sibling(1),
                    (false, d) if d.len() == 1 && ("1"..="9").contains(&d) => {
                        let i = d.parse::<usize>().unwrap() - 1;
                        if let Some(p) = self.recent.get(i).cloned() {
                            self.open(&p);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Send a command that makes the decoder re-seek, and drop queued frames.
    fn reseek(&mut self, cmd: Cmd) {
        if let Some(s) = self.session.as_mut() {
            s.media.send(cmd);
            s.epoch += 1;
            s.queue.clear();
        }
    }

    fn set_speed(&mut self, sp: f64) {
        let sp = (sp * 100.0).round() / 100.0;
        let sp = sp.clamp(0.25, 4.0);
        if (sp - self.speed).abs() < 1e-3 {
            return;
        }
        self.speed = sp;
        self.reseek(Cmd::SetSpeed(sp));
        let note = if sp < 1.0 && self.interpolate { "smooth slow motion" } else { "" };
        self.toast2(format!("Speed {}", fmt_speed(sp)), note);
    }

    fn set_audio_track(&mut self, i: usize) {
        let Some(s) = self.session.as_mut() else { return };
        if s.audio_track == Some(i) {
            return;
        }
        s.audio_track = Some(i);
        let label = s.media.info.audio_tracks.iter().find(|t| t.0 == i).map(|t| t.1.clone()).unwrap_or_default();
        self.reseek(Cmd::SetAudioTrack(i));
        self.toast2("Audio", label);
    }

    fn cycle_audio(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let t = &s.media.info.audio_tracks;
        if t.len() < 2 {
            self.toast("Only one audio track");
            return;
        }
        let cur = t.iter().position(|x| Some(x.0) == s.audio_track).unwrap_or(0);
        let next = t[(cur + 1) % t.len()].0;
        self.set_audio_track(next);
    }

    fn cycle_sub(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let mut all = vec![SubSel::Off];
        all.extend(s.media.info.sub_tracks.iter().map(|t| SubSel::Embedded(t.0)));
        all.extend(s.externals.iter().cloned().map(SubSel::External));
        let cur = all.iter().position(|x| *x == s.sub).unwrap_or(0);
        let next = all[(cur + 1) % all.len()].clone();
        self.set_sub(next);
    }

    /// Pick a subtitle track: embedded ones are decoded as the file plays,
    /// external files are read whole in the background.
    fn set_sub(&mut self, sel: SubSel) {
        let Some(s) = self.session.as_mut() else { return };
        if let Some(j) = self.sync.take() {
            j.cancel.store(true, Ordering::Relaxed);
        }
        let was_embedded = matches!(s.sub, SubSel::Embedded(_));
        s.sub = sel.clone();
        s.sub_orig = None;
        s.synced = None;
        s.sub_delay = 0.0;
        s.media.subs.lock().unwrap().clear();
        let label = match &sel {
            SubSel::Off => "Off".to_string(),
            SubSel::Embedded(i) => s.media.info.sub_tracks.iter().find(|t| t.0 == *i).map(|t| t.1.clone()).unwrap_or_default(),
            SubSel::External(p) => subs::external_label(self.current.as_deref().unwrap_or(""), p),
        };
        match sel {
            SubSel::Off => {
                if was_embedded {
                    s.media.send(Cmd::SetSubTrack(None));
                }
            }
            SubSel::Embedded(i) => {
                s.media.subs.lock().unwrap().label = label.clone();
                self.reseek(Cmd::SetSubTrack(Some(i)));
            }
            SubSel::External(path) => {
                if was_embedded {
                    s.media.send(Cmd::SetSubTrack(None));
                }
                let tx = self.sub_tx.clone();
                std::thread::Builder::new()
                    .name("motio-subs".into())
                    .spawn(move || {
                        let r = subs::load_file(&path).map_err(|e| format!("{e:#}"));
                        let _ = tx.send((path, r));
                    })
                    .ok();
            }
        }
        self.toast2("Subtitles", label);
    }

    fn load_sub_dialog(&mut self) {
        if self.session.is_none() {
            return;
        }
        let mut d = rfd::FileDialog::new().set_title("Load subtitles").add_filter("Subtitles", &["srt", "ass", "ssa", "vtt", "sub"]);
        if let Some(dir) = self.current.as_deref().and_then(|c| Path::new(c).parent()) {
            d = d.set_directory(dir);
        }
        if let Some(r) = &self.renderer {
            d = d.set_parent(&*r.window);
        }
        let Some(p) = d.pick_file() else { return };
        let p = p.to_string_lossy().into_owned();
        if let Some(s) = self.session.as_mut() {
            if !s.externals.contains(&p) {
                s.externals.push(p.clone());
            }
        }
        self.set_sub(SubSel::External(p));
    }

    fn set_sub_delay(&mut self, d: f64) {
        let Some(s) = self.session.as_mut() else { return };
        s.sub_delay = (d * 100.0).round() / 100.0;
        let d = s.sub_delay;
        self.toast2("Subtitle delay", format!("{}{:.2} s", if d > 0.0 { "+" } else { "" }, d));
    }

    /// Auto-sync, started by the user: line the subtitle file up with the
    /// speech in the current audio track.
    fn start_sync(&mut self) {
        if self.sync.is_some() {
            return;
        }
        let (Some(s), Some(path)) = (self.session.as_ref(), self.current.clone()) else { return };
        let orig = match &s.sub_orig {
            Some(o) => Some(o.clone()),
            None => {
                let st = s.media.subs.lock().unwrap();
                st.complete.then(|| st.events.clone())
            }
        };
        let stream = s.audio_track;
        let Some(orig) = orig else {
            self.toast2("Can't sync", "load a subtitle file first");
            return;
        };
        let progress = Arc::new(AtomicU32::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let (p2, c2, events) = (progress.clone(), cancel.clone(), orig.clone());
        std::thread::Builder::new()
            .name("motio-sync".into())
            .spawn(move || {
                let t0 = Instant::now();
                let r = sync::speech_map(&path, stream, &p2, &c2)
                    .and_then(|map| sync::fit(&events, &map))
                    .map_err(|e| format!("{e:#}"));
                log::info!("subtitle sync took {:.1}s", t0.elapsed().as_secs_f64());
                let _ = tx.send(r);
            })
            .ok();
        self.sync = Some(SyncJob { progress, cancel, rx, orig });
        self.toast2("Syncing subtitles", "listening for speech…");
    }

    fn undo_sync(&mut self) {
        let Some(s) = self.session.as_mut() else { return };
        let Some(orig) = s.sub_orig.take() else { return };
        let mut st = s.media.subs.lock().unwrap();
        let label = st.label.clone();
        st.replace(orig, label, true);
        drop(st);
        s.synced = None;
        self.toast("Original subtitle timing");
    }

    fn toggle_compare(&mut self) {
        if self.session.is_none() || !self.enhance {
            self.toast2("Compare", "turn enhancement on first");
            return;
        }
        self.compare = !self.compare;
        if let Some(s) = &self.session {
            s.media.set_enhance(!self.compare);
        }
        self.toast(if self.compare { "Original picture" } else { "Enhanced picture" });
    }

    fn dsp_apply(&self) {
        if let Some(a) = &self.audio {
            a.shared.set_dsp(&self.dsp);
        }
    }

    fn screenshot(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let Some(f) = s.shown.as_ref() else { return };
        let f = f.nearest_real(); // an in-between has no picture of its own to save
        let still = shot::Still { width: f.width, height: f.height, y: f.y.to_vec(), uv: f.uv.to_vec(), full_range: f.full_range, bt709: f.bt709 };
        let stem = Path::new(&s.name).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| "Motio".into());
        let t = ui::fmt_time(s.last_pts, true).replace(':', ".");
        let mut path = shot::folder().join(format!("{stem} {t}.png"));
        let mut n = 2;
        while path.exists() {
            path = shot::folder().join(format!("{stem} {t} ({n}).png"));
            n += 1;
        }
        let (w, h) = (f.width, f.height);
        std::thread::Builder::new()
            .name("motio-shot".into())
            .spawn(move || {
                if let Err(e) = shot::save_png(&still, &path) {
                    log::error!("screenshot: {e:#}");
                } else {
                    log::info!("screenshot saved: {}", path.display());
                }
            })
            .ok();
        self.toast2("Screenshot saved", format!("{w}×{h} · Pictures\\Motio"));
    }

    /// Per frame: background results (subtitle files, sync), the visualizer,
    /// and auto-next at the end of a file.
    fn housekeeping(&mut self) {
        // effects diagnostics: is what the user set reaching the sound card?
        if let Some(au) = &self.audio {
            let now = Instant::now();
            if self.last_audio_log.is_none_or(|t| now.duration_since(t) > Duration::from_secs(3)) {
                self.last_audio_log = Some(now);
                let (asked, applied, lin, lout) = au.shared.dsp_status();
                if lin > 1e-4 {
                    log::debug!(target: "motio::audio", "effects gen {asked} (applied {applied}); level {:.1} dB -> {:.1} dB", 20.0 * lin.log10(), 20.0 * lout.max(1e-9).log10());
                }
            }
        }
        while let Ok((path, res)) = self.sub_rx.try_recv() {
            let Some(s) = self.session.as_mut() else { continue };
            if s.sub != SubSel::External(path.clone()) {
                continue;
            }
            match res {
                Ok(ev) => {
                    let label = subs::external_label(self.current.as_deref().unwrap_or(""), &path);
                    let ads = ev.iter().filter(|e| e.ad).count();
                    log::info!("subtitles {path}: {} lines, {ads} look like adverts", ev.len());
                    s.media.subs.lock().unwrap().replace(ev, label, true);
                }
                Err(e) => {
                    log::error!("subtitles {path}: {e}");
                    s.sub = SubSel::Off;
                    self.toast2("Can't read subtitles", Path::new(&path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
                }
            }
        }

        let intro_done = match &self.intro_job {
            Some(j) => match j.rx.try_recv() {
                Ok(r) => Some(Some(r)),
                Err(mpsc::TryRecvError::Disconnected) => Some(None),
                Err(mpsc::TryRecvError::Empty) => None,
            },
            None => None,
        };
        if let Some(done) = intro_done {
            let job = self.intro_job.take().unwrap();
            if self.current.as_deref() == Some(job.path.as_str()) {
                match done {
                    Some(Ok(Some(i))) => {
                        log::info!("intro detected: {:.1}–{:.1} s", i.start, i.end);
                        if let Some(s) = self.session.as_mut() {
                            s.intro = Some(i);
                        }
                    }
                    Some(Ok(None)) => log::debug!("intro: no repeated opening found"),
                    Some(Err(e)) if e == "cancelled" => {}
                    Some(Err(e)) => log::warn!("intro detection failed: {e}"),
                    None => log::warn!("intro detector stopped unexpectedly"),
                }
            }
        }

        if let Some(job) = &self.sync {
            if let Ok(res) = job.rx.try_recv() {
                let job = self.sync.take().unwrap();
                match res {
                    Ok(fit) => {
                        log::info!(
                            "sync: scale {:.5}, offset {:+.2}s, {} pieces, match {:.0}% (before {:.0}%)",
                            fit.scale, fit.offset, fit.pieces, fit.match_rate * 100.0, fit.before * 100.0
                        );
                        let gain = fit.match_rate - fit.before;
                        if fit.match_rate < 0.42 {
                            self.toast2("Couldn't sync", "no clear match with the speech");
                        } else if gain < 0.02 && fit.offset.abs() < 0.5 && (fit.scale - 1.0).abs() < 1e-4 {
                            self.toast2("Already in sync", format!("{:.0}% of lines on speech", fit.match_rate * 100.0));
                        } else if let Some(s) = self.session.as_mut() {
                            let mut st = s.media.subs.lock().unwrap();
                            let label = st.label.clone();
                            st.replace(fit.events, label, true);
                            drop(st);
                            s.sub_orig = Some(job.orig);
                            s.sub_delay = 0.0;
                            let mut what = format!("{}{:.2} s", if fit.offset >= 0.0 { "+" } else { "−" }, fit.offset.abs());
                            if (fit.scale - 1.0).abs() > 1e-4 {
                                what += " · frame rate fixed";
                            }
                            if fit.pieces > 0 {
                                what += &format!(" · {} timing jump{} fixed", fit.pieces, if fit.pieces == 1 { "" } else { "s" });
                            }
                            let detail = format!("{what} · {:.0}% → {:.0}% on speech", fit.before * 100.0, fit.match_rate * 100.0);
                            s.synced = Some(detail.clone());
                            self.toast2("Subtitles synced", detail);
                        }
                    }
                    Err(e) if e == "cancelled" => {}
                    Err(e) => {
                        log::warn!("sync failed: {e}");
                        self.toast2("Couldn't sync", e);
                    }
                }
            }
        }

        let viz_wanted = self.ui.as_ref().is_some_and(|u| u.audio_tab_open());
        if viz_wanted {
            if let Some(a) = &self.audio {
                let now = Instant::now();
                let dt = self.last_spectrum.map(|t| now.duration_since(t).as_secs_f32()).unwrap_or(0.016).min(0.1);
                self.last_spectrum = Some(now);
                let paused = self.session.as_ref().is_none_or(|s| s.clock.paused());
                if paused {
                    self.tap.clear();
                    self.tap.resize(dsp::Spectrum::N, 0.0);
                } else {
                    a.shared.read_tap(&mut self.tap);
                }
                self.spectrum.update(&self.tap, a.shared.rate, dt);
            }
        }

        // auto-next: the decoder hit the end and the last frame is out
        let next = self.sibling(1);
        if let Some(s) = self.session.as_mut() {
            let eof = s.media.status.lock().unwrap().eof;
            let d = s.media.info.duration;
            let done = eof && s.queue.is_empty() && s.pending_seek.is_none() && (d <= 0.0 || s.last_pts >= d - 1.5);
            if !done || s.clock.paused() {
                s.ended = None;
            } else {
                let since = *s.ended.get_or_insert_with(Instant::now);
                if since.elapsed() > Duration::from_millis(1200) {
                    s.ended = None;
                    match next {
                        Some(n) if self.autoplay => {
                            let name = Path::new(&n).file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
                            self.open(&n);
                            self.toast2("Up next", name);
                        }
                        _ => {
                            s.clock.set_paused(true);
                            s.finished = true;
                        }
                    }
                }
            }
        }
    }

    /// Pick the frame due now and upload it.
    fn tick(&mut self) {
        let (Some(r), Some(s)) = (self.renderer.as_mut(), self.session.as_mut()) else { return };

        while s.queue.len() < 8 {
            match s.media.frames.try_recv() {
                Ok(f) if f.epoch < s.epoch => {}
                Ok(f) => {
                    if f.epoch > s.epoch {
                        s.epoch = f.epoch;
                        s.queue.clear();
                    }
                    if f.epoch == s.epoch {
                        s.pending_seek = None;
                    }
                    s.queue.push_back(f);
                }
                Err(_) => break,
            }
        }

        match s.clock.now() {
            None => {
                // Nothing playing yet (start, after seek, or paused after seek):
                // show the first available frame right away.
                if let Some(f) = s.queue.front() {
                    if !s.clock.is_audio() {
                        s.clock.anchor(f.pts);
                    }
                    if s.clock.is_audio() || s.clock.paused() {
                        let f = s.queue.pop_front().unwrap();
                        s.last_pts = f.pts;
                        r.upload(&f);
                        s.shown = Some(f);
                        self.stats.shown += 1;
                    }
                }
            }
            Some(t) => {
                let mut pick: Option<VideoFrame> = None;
                while s.queue.front().is_some_and(|f| f.pts <= t + 0.004) {
                    if pick.is_some() {
                        self.stats.dropped += 1;
                    }
                    pick = s.queue.pop_front();
                }
                log::trace!(
                    target: "motio::sync",
                    "{:.6} {:.6} {:?}",
                    SYNC_T0.elapsed().as_secs_f64(),
                    t,
                    pick.as_ref().map(|f| f.pts)
                );
                if let Some(f) = pick {
                    s.last_pts = f.pts;
                    r.upload(&f);
                    s.shown = Some(f);
                    self.stats.shown += 1;
                    let now = Instant::now();
                    if let Some(ms) = self.last_frame.map(|l| now.duration_since(l).as_secs_f32() * 1000.0).filter(|&ms| ms < 250.0) {
                        self.frame_times.push_back(ms);
                        if self.frame_times.len() > 120 {
                            self.frame_times.pop_front();
                        }
                    }
                    self.last_frame = Some(now);
                }
            }
        }

        // Paused on an interpolated frame: put the decoded picture next to it
        // on screen instead, so a pause (and a screenshot) never shows
        // something the interpolator made up.
        if s.clock.paused() {
            // paused on an in-between: show the decoded picture nearest to it
            if let Some(real) = s.shown.as_ref().filter(|f| f.warp.is_some()).map(|f| f.nearest_real()) {
                r.upload(&real);
                s.shown = Some(real);
            }
            if let Some(f) = s.shown.as_ref().filter(|f| f.synthetic) {
                if s.still_for != Some(f.pts) {
                    s.still_for = Some(f.pts);
                    s.media.request_still(f.pts);
                }
            }
            while let Ok(still) = s.media.stills.try_recv() {
                // the nearest picture is at most half a source interval away
                let near = 0.6 / s.media.info.fps.max(1.0);
                if still.epoch == s.epoch && s.shown.as_ref().is_some_and(|f| f.synthetic && (f.pts - still.pts).abs() <= near) {
                    r.upload(&still);
                    s.shown = Some(still);
                }
            }
        } else {
            s.still_for = None;
        }
    }

    /// Twice a second: refresh statistics and the window (taskbar) title.
    fn update_stats(&mut self) {
        let now = Instant::now();
        let since = *self.stats.since.get_or_insert(now);
        let dt = now.duration_since(since);
        if dt < Duration::from_millis(500) {
            return;
        }
        self.stats.fps = self.stats.shown as f32 / dt.as_secs_f32();
        self.stats.drop_rate = self.stats.dropped;
        self.stats.shown = 0;
        self.stats.dropped = 0;
        self.stats.since = Some(now);

        let (Some(r), Some(s)) = (self.renderer.as_ref(), self.session.as_ref()) else { return };
        let st = s.media.status.lock().unwrap().clone();
        let i = &s.media.info;
        let mode = if st.interpolating {
            format!("{:.3} → {:.2} fps ({}, {:?})", i.fps, st.out_fps, st.engine, self.settings.quality)
        } else {
            format!("{:.3} fps (no interpolation)", i.fps)
        };
        let enh = match st.enhanced {
            Some((w, h)) => format!("{w}x{h} {} + deband {}", self.settings.upscaler, self.settings.deband),
            None => "off".to_string(),
        };
        let _ = &enh;
        let hdr = match i.hdr {
            Some(h) if st.enhanced.is_some() || self.enhance => format!("{h} → SDR (libplacebo tone-mapping)"),
            Some(h) => format!("{h}"),
            None => "SDR".to_string(),
        };
        self.stats_rows = vec![
            ("Video".into(), format!("{} · {}×{} · {}", i.codec, i.width, i.height, if st.hw_decode { "Vulkan" } else { "software" })),
            ("Color".into(), hdr),
            (
                "Output".into(),
                match st.enhanced {
                    Some((w, h)) => format!("{w}×{h} · {}", ui::label_of(ui::UPSCALERS, &self.settings.upscaler)),
                    None => "native size · bilinear".to_string(),
                },
            ),
            (
                "Motion".into(),
                if st.interpolating { format!("{:.3} → {:.3} fps · {} · {:?}", i.fps, st.out_fps, st.engine, self.settings.quality) } else { format!("{:.3} fps · interpolation off", i.fps) },
            ),
            ("Audio".into(), if i.audio.is_empty() { "none (wall clock)".to_string() } else { format!("{} (master clock)", i.audio) }),
            ("Display".into(), format!("{:.0} fps shown · {} dropped", self.stats.fps, self.stats.drop_rate)),
        ];
        if !self.title_stats {
            r.window.set_title(&format!("{} — Motio", s.name));
            return;
        }
        let fmt_t = |t: f64| format!("{}:{:02}", (t / 60.0) as u64, (t % 60.0) as u64);
        r.window.set_title(&format!(
            "Motio — {} | {}x{} | {} | {} | {} | shown {:.0} fps, {} dropped | {} / {} | vol {:.0}%{}",
            s.name,
            i.width,
            i.height,
            mode,
            enh,
            if st.hw_decode { "Vulkan HW decode" } else { "SW decode" },
            self.stats.fps,
            self.stats.drop_rate,
            fmt_t(s.last_pts),
            fmt_t(i.duration),
            if self.muted { 0.0 } else { self.volume * 100.0 },
            if s.clock.paused() { " | ⏸" } else { "" },
        ));
    }
}

/// Playable files in the same folder, sorted by name.
fn siblings(path: &str) -> Vec<String> {
    let Some(dir) = Path::new(path).parent() else { return vec![] };
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_file() && is_video(p))
                .map(|p| p.to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    v.sort_by_key(|s| s.to_lowercase());
    // make sure the open file matches its entry exactly
    if let Some(e) = v.iter_mut().find(|s| s.eq_ignore_ascii_case(path)) {
        *e = path.to_string();
    }
    v
}

/// Size the window to the video's native pixels, or to the chosen window
/// height, capped to the monitor so it always stays on screen.
fn fit_window(w: &Window, vw: u32, vh: u32, window_height: u32) {
    if w.fullscreen().is_some() || w.is_maximized() || vw == 0 || vh == 0 {
        return;
    }
    let dpi = w.scale_factor();
    let (mw, mh) = w.current_monitor().map(|m| (m.size().width as f64, m.size().height as f64)).unwrap_or((1920.0, 1080.0));
    let preset = if matches!(window_height, 720 | 1080 | 1440 | 2160) { window_height } else { 0 };
    let (mut width, mut height) = if preset == 0 {
        (vw as f64, vh as f64)
    } else {
        let h = preset as f64;
        (h * vw as f64 / vh as f64, h)
    };
    let fit = (mw * 0.92 / width).min(mh * 0.92 / height).min(1.0);
    width *= fit;
    height *= fit;
    // The window still has to be usable at small native sizes.
    let min_w = 320.0 * dpi;
    let min_h = 180.0 * dpi;
    if width < min_w {
        width = min_w.min(mw * 0.92);
    }
    if height < min_h {
        height = min_h.min(mh * 0.92);
    }
    let _ = w.request_inner_size(PhysicalSize::new(width.round() as u32, height.round() as u32));
}

/// Window and taskbar icon: the Motio mark, embedded so the exe stands alone.
fn app_icon() -> Option<Icon> {
    Icon::from_rgba(include_bytes!("../assets/mark64.rgba").to_vec(), 64, 64).ok()
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.renderer.is_some() {
            return;
        }
        let icon = app_icon();
        let mut attrs = Window::default_attributes()
            .with_title("Motio")
            .with_decorations(false)
            .with_inner_size(LogicalSize::new(1120.0, 700.0))
            .with_min_inner_size(LogicalSize::new(320.0, 180.0))
            .with_window_icon(icon.clone());
        #[cfg(windows)]
        {
            use winit::platform::windows::WindowAttributesExtWindows;
            attrs = attrs.with_undecorated_shadow(true).with_taskbar_icon(icon);
        }
        let window = Arc::new(el.create_window(attrs).expect("create window"));
        aspect::install(&window);
        match Renderer::new(window.clone()) {
            Ok(r) => {
                self.ui = Some(ui::Ui::new(&window, r.device(), r.format()));
                self.renderer = Some(r);
            }
            Err(e) => {
                log::error!("renderer: {e:#}");
                el.exit();
                return;
            }
        }
        self.display = self.display_target();
        log::info!("display refresh: {:.3} Hz", self.display.fps);
        if self.fps_auto {
            self.settings.target = self.display.clone();
        }
        if let Some(p) = self.initial_path.take() {
            self.open(&p);
            if let Some(t) = self.initial_start.take() {
                self.seek_to(t);
            }
        }
        window.request_redraw();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let (Some(u), Some(r)) = (self.ui.as_mut(), self.renderer.as_ref()) {
            u.on_event(&r.window, &event);
        }
        match event {
            WindowEvent::CloseRequested => self.quit = true,
            WindowEvent::Resized(sz) => {
                if let Some(r) = self.renderer.as_mut() {
                    r.resize(sz.width, sz.height);
                }
                self.pending_resize = Some(Instant::now());
            }
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            WindowEvent::DroppedFile(path) => {
                let p = path.to_string_lossy().into_owned();
                self.open(&p);
            }
            WindowEvent::KeyboardInput { event, is_synthetic: false, .. } if event.state == ElementState::Pressed => {
                self.on_key(event.logical_key.clone());
            }
            WindowEvent::RedrawRequested => {
                // Results from the background prober: facts and thumbnails.
                while let Ok((path, res)) = self.prober.rx.try_recv() {
                    if let Some(mut pr) = res {
                        if let (Some(u), Some((w, h, px))) = (self.ui.as_mut(), pr.thumb.take()) {
                            u.set_thumb(&path, w, h, &px);
                        }
                        self.probes.insert(path, pr);
                    }
                }
                // Seek-bar previews for the open file.
                while let Ok((gen, t, w, h, px)) = self.previewer.rx.try_recv() {
                    if gen == self.previewer.generation {
                        if let Some(u) = self.ui.as_mut() {
                            u.add_preview(t, w, h, &px);
                        }
                    }
                }
                aspect::set(self.locked_aspect());
                // The video fills the window; the UI floats over it.
                if let Some(r) = self.renderer.as_mut() {
                    let size = r.window.inner_size();
                    let rect = (0, 0, size.width.max(1), size.height.max(1));
                    r.set_video_rect(rect);
                    if rect != self.video_rect {
                        self.video_rect = rect;
                        self.pending_resize = Some(Instant::now());
                    }
                }
                // Rebuilding the filter graph costs a frame or two, so wait until
                // a resize (or fullscreen switch) has settled.
                if self.pending_resize.is_some_and(|t| t.elapsed() > Duration::from_millis(200)) {
                    self.pending_resize = None;
                    self.apply_output_size();
                }
                self.tick();
                self.update_stats();
                self.housekeeping();
                let view = self.view();
                let actions = match (self.ui.as_mut(), self.renderer.as_ref()) {
                    (Some(u), Some(r)) => u.run(&r.window, &view, r.device(), r.queue()),
                    _ => vec![],
                };
                for a in actions {
                    self.apply(a);
                }
                if let Some(t) = self.ui.as_mut().and_then(|u| u.take_preview_want()) {
                    self.previewer.want(t);
                }
                if let Some(r) = self.renderer.as_mut() {
                    r.render(self.ui.as_mut()); // blocks on vsync → paced at the display refresh rate
                    r.window.request_redraw();
                }
            }
            _ => {}
        }
        if self.quit {
            el.exit();
        }
    }
}

/// Command-line runs of the GUI-subsystem exe: write to the terminal that
/// started us, if any. Stdout/stderr redirected to a file keep working as is.
#[cfg(windows)]
fn attach_parent_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(pid: u32) -> i32;
    }
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}
#[cfg(not(windows))]
fn attach_parent_console() {}

fn main() -> Result<()> {
    if std::env::args().nth(1).is_some_and(|a| a.starts_with("--sync-test")) {
        attach_parent_console();
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    media::init()?;
    // `motio --sync-test <video> <subtitles>`: run auto-sync without a window
    let raw: Vec<String> = std::env::args().collect();
    if raw.get(1).map(String::as_str) == Some("--sync-test") && raw.len() >= 4 {
        let (video, sub) = (&raw[2], &raw[3]);
        let ev = subs::load_file(sub)?;
        let ads: Vec<&str> = ev.iter().filter(|e| e.ad).map(|e| e.text.as_str()).collect();
        println!("{} lines, adverts: {ads:?}", ev.len());
        let t0 = Instant::now();
        let (p, c) = (AtomicU32::new(0), AtomicBool::new(false));
        let map = sync::speech_map(video, None, &p, &c)?;
        let known = map.iter().filter(|&&x| x != 0).count();
        let speech = map.iter().filter(|&&x| x > 0).count();
        println!("speech map {:.1}s: {:.0}% analysed, {:.0}% of it speech", t0.elapsed().as_secs_f64(), known as f64 * 100.0 / map.len().max(1) as f64, speech as f64 * 100.0 / known.max(1) as f64);
        let t1 = Instant::now();
        let fit = sync::fit(&ev, &map)?;
        println!(
            "fit {:.2}s: scale {:.5} offset {:+.3}s pieces {} match {:.1}% (before {:.1}%)",
            t1.elapsed().as_secs_f64(), fit.scale, fit.offset, fit.pieces, fit.match_rate * 100.0, fit.before * 100.0
        );
        for (a, b) in ev.iter().zip(&fit.events).filter(|(a, _)| !a.ad).step_by(ev.len() / 12 + 1) {
            println!("  {:>9.3} → {:>9.3}  ({:+.3})  {}", a.start, b.start, b.start - a.start, a.text.lines().next().unwrap_or(""));
        }
        if let Some(t) = raw.get(4).and_then(|t| t.parse::<f64>().ok()) {
            for (a, b) in ev.iter().zip(&fit.events).filter(|(a, _)| (a.start - t).abs() < 90.0) {
                println!("  @ {:>9.3} → {:>9.3}  ({:+.3})", a.start, b.start, b.start - a.start);
            }
        }
        return Ok(());
    }
    let args = parse_args();
    let cfg = Config::load();
    let audio = match AudioOut::new() {
        Ok(a) => Some(a),
        Err(e) => {
            log::warn!("audio disabled: {e:#}");
            None
        }
    };
    let el = EventLoop::new()?;
    el.set_control_flow(ControlFlow::Wait);

    let fps = args.fps.or(cfg.fps);
    let target = fps.map(|f| TargetFps { fps: f as f64, expr: f.to_string() }).unwrap_or(TargetFps { fps: 60.0, expr: "60".into() });
    let mut settings = VideoSettings::new(target.clone());
    settings.quality = cfg.quality;
    settings.upscaler = cfg.upscaler;
    settings.downscaler = cfg.downscaler;
    settings.deband = cfg.deband;
    settings.sharpen = cfg.sharpen;
    [settings.brightness, settings.contrast, settings.saturation, settings.gamma, settings.hue] = cfg.picture;

    let (sub_tx, sub_rx) = mpsc::channel();
    let mut app = App {
        audio,
        renderer: None,
        session: None,
        ui: None,
        initial_path: args.path,
        interpolate: args.interpolate.unwrap_or(cfg.interpolate),
        enhance: args.enhance.unwrap_or(cfg.enhance),
        settings,
        fps_auto: fps.is_none(),
        display: target,
        volume: cfg.volume,
        muted: cfg.muted,
        on_top: false,
        show_stats: false,
        recent: cfg.recent,
        history: cfg.history,
        prober: Prober::new(),
        previewer: Previewer::new(),
        probes: HashMap::new(),
        probe_asked: HashMap::new(),
        frame_times: VecDeque::new(),
        last_frame: None,
        mini: None,
        current: None,
        siblings: vec![],
        pending_resize: None,
        video_rect: (0, 0, 0, 0),
        stats: Stats::default(),
        stats_rows: vec![],
        title_stats: std::env::var("MOTIO_TITLE_STATS").is_ok_and(|v| v == "1"),
        modifiers: ModifiersState::empty(),
        quit: false,
        speed: 1.0,
        dsp: cfg.dsp,
        autoplay: cfg.autoplay,
        lock_aspect: cfg.lock_aspect,
        sub_style: cfg.sub_style,
        hide_ads: cfg.hide_ads,
        compare: false,
        spectrum: dsp::Spectrum::new(48),
        tap: Vec::with_capacity(audio::TAP),
        last_spectrum: None,
        last_audio_log: None,
        sync: None,
        intro_job: None,
        window_height: cfg.window_height,
        sub_tx,
        sub_rx,
        initial_sub: args.sub,
        initial_start: args.start,
    };
    app.dsp_apply();
    app.apply_volume();
    for p in app.recent.clone() {
        app.request_probe(&p);
    }
    el.run_app(&mut app)?;
    app.remember_position();
    app.save_config();
    // drop the session (decode thread) before audio
    app.session = None;
    Ok(())
}
