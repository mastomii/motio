//! Motio — a fast GPU video player with real-time frame interpolation.
//!
//! Window: the video fills a custom Windows-11-style frame; a slim title bar
//! (menus) and a one-row control deck float over it and hide during playback.
//! Settings live in a side sheet (Ctrl+P). The home screen offers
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
mod geometry;
mod intro;
mod library;
mod media;
mod playlist;
mod prefs;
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

#[derive(Clone, Copy, Default, Debug, PartialEq)]
enum AbLoop {
    #[default]
    Off,
    Start(f64),
    Active(f64, f64),
}

impl AbLoop {
    fn advance(self, at: f64) -> Self {
        match self {
            Self::Off => Self::Start(at),
            Self::Start(a) if at > a => Self::Active(a, at),
            _ => Self::Off,
        }
    }
}

#[test]
fn loop_requires_an_end_after_its_start_and_clears() {
    let start = AbLoop::Off.advance(5.0);
    assert_eq!(start.advance(3.0), AbLoop::Off);
    assert_eq!(start.advance(5.0), AbLoop::Off);
    assert_eq!(start.advance(6.0), AbLoop::Active(5.0, 6.0));
    assert_eq!(start.advance(6.0).advance(5.5), AbLoop::Off);
}

/// Only pre-open the ordinary playlist successor. Remote URLs must not
/// connect until selected, and a looping file needs no second input.
fn preload_path(playlist: &playlist::Playlist, autoplay: bool) -> Option<&str> {
    if !autoplay || playlist.repeat == playlist::Repeat::One {
        return None;
    }
    let path = &playlist.files[playlist.neighbour(1)?];
    (!path.contains("://")).then_some(path)
}

#[test]
fn preload_obeys_playlist_changes_and_never_connects_to_urls() {
    let mut list = playlist::Playlist::new(vec!["one.mkv".into(), "two.mkv".into(), "https://example.invalid".into()]);
    assert_eq!(preload_path(&list, false), None);
    assert_eq!(preload_path(&list, true), Some("two.mkv"));
    list.repeat = playlist::Repeat::One;
    assert_eq!(preload_path(&list, true), None);
    list.repeat = playlist::Repeat::All;
    list.remove(1);
    assert_eq!(preload_path(&list, true), None);
    list.index = 1;
    assert_eq!(preload_path(&list, true), Some("one.mkv"));
}

struct Session {
    media: Media,
    geometry: geometry::Geometry,
    bars: geometry::Bars,
    clock: Arc<Clock>,
    queue: VecDeque<VideoFrame>,
    epoch: u64,
    name: String,
    last_pts: f64,
    ab_loop: AbLoop,
    /// Target of a seek whose first frame is not on screen yet, so rapid
    /// repeated seeks (holding →) accumulate instead of restarting from the
    /// old position each time.
    pending_seek: Option<f64>,
    /// The frame on screen (for screenshots).
    shown: Option<VideoFrame>,
    /// Defer nonessential reads until the first picture has been displayed.
    pending_extras: bool,
    /// Time of the interpolated frame a decoded stand-in was asked for (see
    /// `tick`).
    still_for: Option<f64>,
    audio_track: Option<usize>,
    requested_sub: Option<usize>,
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
    /// One upcoming container, without a decoder, audio sink or GPU buffers.
    preload: Option<media::Opening>,
    /// Stopped at the end; the play button offers replay.
    finished: bool,
    /// Detected opening (chapter metadata or repeated audio across episodes).
    intro: Option<intro::Intro>,
}

impl Session {
    fn can_sync(&self, store: &subs::SubStore) -> bool {
        let info = &self.media.info;
        info.has_audio && self.requested_sub.is_none() && match self.sub {
            SubSel::Embedded(i) => info.seekable && info.sub_tracks.iter().any(|t| t.0 == i && t.2.text_sub),
            SubSel::External(_) => store.complete && !store.events.is_empty(),
            SubSel::Off => false,
        }
    }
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
    rx: mpsc::Receiver<Result<(sync::Fit, Vec<SubEvent>), String>>,
}

#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    shown: u32,
    dropped: u32,
    fps: f32,
    drop_rate: u32,
    dropped_total: u64,
}

struct App {
    audio: Option<AudioOut>,
    renderer: Option<Renderer>,
    session: Option<Session>,
    ui: Option<ui::Ui>,
    initial_path: Option<String>,
    opening: Option<media::Opening>,
    /// Failed source, message and optional chapter position for Retry.
    media_error: Option<(String, String, Option<f64>)>,
    interpolate: bool,
    enhance: bool,
    ambient: bool,
    settings: VideoSettings,
    /// Interpolation target follows the display refresh rate.
    fps_auto: bool,
    display: TargetFps,
    volume: f32,
    muted: bool,
    output_device: String,
    audio_delay_ms: i32,
    on_top: bool,
    /// Window follows the video's aspect ratio when resized.
    lock_aspect: bool,
    auto_crop: bool,
    show_stats: bool,
    catalog: library::Catalog,
    watchlist: Arc<std::collections::BTreeSet<String>>,
    recent: Vec<String>,
    bookmarks: HashMap<String, Vec<u64>>,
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
    playlist: playlist::Playlist,
    dropped: Vec<std::path::PathBuf>,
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
    dsp_bypass: bool,
    autoplay: bool,
    distraction_free: bool,
    sub_style: ui::SubStyle,
    languages: subs::Languages,
    series: prefs::Profiles,
    active_series: Option<prefs::Active>,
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
    /// Where to start the next file (--start seconds or a library chapter).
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

    // Routine playback updates may be hidden. Errors and explicit actions
    // (e.g. saving a screenshot) still use the regular toast path.
    fn playback_notice(&mut self, title: &str, detail: impl Into<String>) {
        if !self.distraction_free || self.session.is_none() {
            self.toast2(title, detail);
        }
    }

    /// Home is the only screen that needs facts and thumbnails for recent files.
    fn request_home_probes(&mut self) {
        for path in &self.recent {
            if path.contains("://") {
                continue;
            }
            let at = self.history.get(path).map(|h| h.1).unwrap_or(0.0);
            if self.probe_asked.get(path).is_some_and(|&a| (a - at).abs() < 1.0) {
                continue;
            }
            self.probe_asked.insert(path.clone(), at);
            self.prober.request(path, at);
        }
    }

    /// Store where the current file was left, for "Continue watching".
    fn remember_position(&mut self) {
        let (Some(s), Some(path)) = (self.session.as_ref(), self.current.clone()) else { return };
        let d = s.media.info.duration;
        let pos = s.pending_seek.unwrap_or(s.last_pts);
        let keep = pos > 10.0 && (d <= 0.0 || pos < d - 20.0);
        // Clearing history during playback also forgets the current file.
        let Some((_, resume)) = self.history.get_mut(&path) else { return };
        *resume = if keep { pos } else { 0.0 };
    }

    fn prune_library(&mut self) {
        config::prune_history(&self.recent, &mut self.history);
        self.probes.retain(|p, _| self.recent.contains(p));
        self.probe_asked.retain(|p, _| self.recent.contains(p));
        if let Some(ui) = self.ui.as_mut() {
            ui.retain_thumbs(&self.recent);
        }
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
            // Keep the user's profile intact. The plain graph still runs the
            // colour controls for HDR conversion, so send it neutral values.
            let mut effective = self.settings.clone();
            if self.compare {
                effective.set_picture(media::NATURAL);
            }
            s.media.set_settings(&effective);
            s.media.set_enhance(self.enhance && !self.compare);
            // A paused decoder has already rendered the picture on screen.
            // Refresh its source frame, including when paused on a RIFE warp.
            if s.media.info.seekable && s.clock.paused() && !s.finished {
                if let Some(t) = s.pending_seek.or_else(|| s.shown.as_ref().map(|f| f.pts)) {
                    self.seek_to(t);
                }
            }
        }
    }

    /// Tell the decoder the on-screen video size so libplacebo scales to it.
    fn apply_output_size(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let (_, _, aw, ah) = self.video_rect;
        if aw < 2 || ah < 2 {
            return;
        }
        let (w, h) = s.geometry.output_size((aw, ah));
        s.media.set_output_size(w, h);
    }

    fn open(&mut self, path: &str) {
        if let Some(s) = &mut self.session {
            s.preload = None;
        }
        self.opening = None;
        self.media_error = None;
        let path = playlist::normalize(path);
        if path.contains("://") {
            match media::Opening::start(&path) {
                Ok(job) => self.opening = Some(job),
                Err(e) => self.open_failed(&path, e),
            }
        } else {
            match media::Input::local(&path) {
                Ok(input) => self.open_input(&path, input),
                Err(e) => self.open_failed(&path, e),
            }
        }
    }

    fn open_failed(&mut self, path: &str, e: anyhow::Error) {
        log::error!("cannot open media: {e:#}");
        let kind = if path.contains("://") { "stream" } else { "file" };
        self.media_error = Some((path.to_string(), format!("Cannot open {kind}: {e}"), self.initial_start.take()));
        self.initial_sub = None;
    }

    fn open_input(&mut self, path: &str, mut input: media::Input) {
        self.cancel_intro();
        self.remember_position();
        let resources = self.session.as_mut().and_then(|s| s.media.resources.take());
        self.session = None; // stops the old decode thread
        if let Some(r) = self.renderer.as_mut() {
            r.clear();
        }
        if let Some(a) = &self.audio {
            a.shared.flush_and_wait();
            a.shared.paused.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let clock = Arc::new(Clock::new(self.audio.as_ref().map(|a| a.shared.clone())));
        let externals = input.externals.take().unwrap_or_else(|| subs::find_external(path));
        self.enter_series(path);
        let profile = self.active_series.as_ref().and_then(|s| self.series.get(&s.key));
        let external = prefs::Choice::sidecar(profile.and_then(|s| s.subtitles.as_ref()), path, &externals, self.languages.subtitles);
        let mut languages = self.languages;
        if external.is_some() || self.initial_sub.is_some() {
            languages.subtitles = "Off";
        }
        let resume = self.history.get(path).map(|h| h.1).unwrap_or(0.0);
        match Media::open(
            input, resources, self.settings.clone(), self.interpolate, self.enhance, self.speed, clock.clone(),
            self.audio.as_ref(), profile, languages, self.initial_start, resume,
        ) {
            Ok(media) => {
                self.speed = clock.speed();
                self.stats = Stats::default();
                self.stats_rows.clear();
                self.frame_times.clear();
                self.last_frame = None;
                let info = media.info.clone();
                // A show may switch from embedded translations to sidecars.
                let external = if info.sub_index.is_none() && external.is_none() && profile.is_some() {
                    subs::preferred_external(path, &externals, languages.subtitles)
                } else {
                    external
                };
                log::info!(
                    "opened {path}: {}x{} @ {:.3} fps, {:.1}s, audio={} → target {:.3} fps",
                    info.width, info.height, info.fps, info.duration, info.has_audio, self.settings.target.fps
                );
                let mut geometry = info.geometry;
                geometry.auto_trim = self.auto_crop.then_some((0, 0));
                if let Some(r) = &mut self.renderer {
                    r.set_geometry(geometry);
                    if self.mini.is_none() {
                        let (w, h) = info.geometry.size();
                        fit_window(&r.window, w, h, self.window_height);
                    }
                }
                let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string());
                let chapter_intro = intro::from_chapters(&info.chapters, info.duration);
                self.session = Some(Session {
                    media,
                    geometry,
                    bars: geometry::Bars::default(),
                    clock,
                    queue: VecDeque::new(),
                    epoch: 0,
                    name,
                    last_pts: 0.0,
                    ab_loop: AbLoop::Off,
                    pending_seek: info.initial_seek,
                    shown: None,
                    pending_extras: !path.contains("://"),
                    still_for: None,
                    audio_track: info.audio_index,
                    requested_sub: None,
                    sub: info.sub_index.map(SubSel::Embedded).unwrap_or(SubSel::Off),
                    externals,
                    sub_delay: 0.0,
                    sub_orig: None,
                    synced: None,
                    ended: None,
                    preload: None,
                    finished: false,
                    intro: chapter_intro,
                });
                if let Some(j) = self.sync.take() {
                    j.cancel.store(true, Ordering::Relaxed);
                }
                self.compare = false;
                self.dsp_apply();
                self.current = Some(path.to_string());
                if let Some(sub) = self.initial_sub.take().or(external) {
                    if let Some(s) = self.session.as_mut() {
                        if !s.externals.contains(&sub) {
                            s.externals.push(sub.clone());
                        }
                    }
                    self.set_sub(SubSel::External(sub));
                }
                self.playlist.select(path);
                self.recent.retain(|r| !r.eq_ignore_ascii_case(path));
                self.recent.insert(0, path.to_string());
                self.recent.truncate(10);
                self.history.insert(path.to_string(), (now_unix(), resume));
                self.prune_library();
                self.save_config();
                self.apply_output_size();
                self.previewer.close();
                if let Some(u) = self.ui.as_mut() {
                    u.clear_previews();
                }
                if self.initial_start.take().is_some() {
                    if !info.seekable {
                        self.toast("This stream cannot seek");
                    }
                } else if info.initial_seek.is_some() {
                    self.playback_notice("Resumed", ui::fmt_time(resume, info.duration >= 3600.0));
                }
            }
            Err(e) => {
                self.leave_series();
                self.current = None;
                self.open_failed(path, e);
            }
        }
    }

    fn close(&mut self) {
        self.opening = None;
        self.media_error = None;
        if let Some(j) = self.sync.take() {
            j.cancel.store(true, Ordering::Relaxed);
        }
        self.cancel_intro();
        self.remember_position();
        self.leave_series();
        self.save_config();
        self.previewer.close();
        if let Some(u) = self.ui.as_mut() {
            u.clear_previews();
        }
        self.session = None;
        self.current = None;
        self.playlist = playlist::Playlist::default();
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
        let sibs: Vec<String> = self.playlist.files.iter().filter(|p| p.as_str() != path).take(4).cloned().collect();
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
        let (vw, vh) = s.geometry.size();
        fit_window(w, vw, vh, height);
        self.toast2("Window size", ui::window_size_label(height));
    }

    fn open_dialog(&mut self, append: bool) {
        let mut d = rfd::FileDialog::new()
            .set_title(if append { "Add to playlist" } else { "Open video" })
            .add_filter("Video files", VIDEO_EXTS)
            .add_filter("All files", &["*"]);
        if let Some(dir) = self.current.as_deref().and_then(|c| Path::new(c).parent()) {
            d = d.set_directory(dir);
        }
        if let Some(r) = &self.renderer {
            d = d.set_parent(&*r.window);
        }
        if let Some(paths) = d.pick_files() {
            if append && self.session.is_some() {
                self.playlist.append(paths.iter().map(|p| playlist::normalize(&p.to_string_lossy())));
            } else {
                self.open_paths(paths);
            }
        }
    }

    fn pick_folder(&self, title: &str) -> Option<std::path::PathBuf> {
        let mut d = rfd::FileDialog::new().set_title(title);
        if let Some(dir) = self.current.as_deref().and_then(|c| Path::new(c).parent()) {
            d = d.set_directory(dir);
        }
        if let Some(r) = &self.renderer {
            d = d.set_parent(&*r.window);
        }
        d.pick_folder()
    }

    fn library_changed(&mut self) {
        if let Some(u) = self.ui.as_mut() {
            u.reset_library();
        }
        self.save_config();
    }

    fn open_paths(&mut self, paths: Vec<std::path::PathBuf>) {
        let mut files = Vec::new();
        let mut subtitles = Vec::new();
        let mut folder = false;
        for p in paths {
            if p.is_dir() {
                folder = true;
                match playlist::folder(&p) {
                    Ok(videos) => files.extend(videos),
                    Err(e) => {
                        log::warn!("Cannot read {}: {e}", p.display());
                        if let Some(ui) = &mut self.ui {
                            ui.folder_notice("Cannot read this folder.");
                        }
                        return;
                    }
                }
            } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(e.to_ascii_lowercase().as_str(), "srt" | "ass" | "ssa" | "vtt" | "sub")
            }) {
                subtitles.push(p.to_string_lossy().into_owned());
            } else {
                files.push(playlist::normalize(&p.to_string_lossy()));
            }
        }
        if folder && files.is_empty() {
            if let Some(ui) = &mut self.ui {
                ui.folder_notice("No videos in this folder.");
            }
            return;
        }
        if let Some(first) = files.first().cloned() {
            // Explicit selections keep their order. One loose video discovers its neighbours.
            let previous = self.playlist.clone();
            if folder || files.len() > 1 {
                let mut seen = std::collections::HashSet::new();
                files.retain(|p| seen.insert(p.to_lowercase()));
                self.playlist = playlist::Playlist::new(files);
            } else {
                self.playlist = playlist::Playlist::default();
            }
            self.open(&first);
            if self.session.is_none() || self.current.as_deref() != Some(first.as_str()) {
                self.playlist = previous;
                return;
            }
        }
        if !subtitles.is_empty() && self.session.is_none() {
            self.toast("Open a video before loading subtitles");
        } else if let Some(s) = &mut self.session {
            for path in &subtitles {
                if !s.externals.contains(path) {
                    s.externals.push(path.clone());
                }
            }
            if let Some(first) = subtitles.into_iter().next() {
                self.set_sub(SubSel::External(first));
            }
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
            let (vw, vh) = self.session.as_ref().map(|s| s.geometry.size()).unwrap_or((16, 9));
            let mw = 480.0 * dpi;
            let mh = (mw * vh as f64 / vw as f64).clamp(220.0 * dpi, 480.0 * dpi);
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

    fn open_item(&mut self, index: usize) {
        let Some(path) = self.playlist.files.get(index).cloned() else { return };
        if index == self.playlist.index && self.session.is_some() {
            self.seek_to(0.0);
        } else if !path.contains("://") && !Path::new(&path).is_file() {
            self.playlist.remove(index);
            self.toast("File no longer available");
        } else {
            self.open(&path);
        }
    }

    fn open_sibling(&mut self, step: isize) {
        if let Some(i) = self.playlist.neighbour(step) {
            self.open_item(i);
        }
    }

    fn seek_by(&mut self, delta: f64) {
        let Some(s) = self.session.as_ref() else { return };
        if !s.media.info.seekable {
            self.toast("This stream cannot seek");
            return;
        }
        let now = s.pending_seek.or_else(|| s.clock.now()).unwrap_or(s.last_pts);
        self.seek_to(now + delta);
        if !self.distraction_free {
            self.toast(format!("{}{:.0} s", if delta < 0.0 { "−" } else { "+" }, delta.abs()));
        }
    }

    fn seek_to(&mut self, t: f64) {
        let Some(s) = self.session.as_mut() else { return };
        if !s.media.info.seekable {
            self.toast("This stream cannot seek");
            return;
        }
        if matches!(s.ab_loop, AbLoop::Active(a, b) if t < a || t > b) {
            s.ab_loop = AbLoop::Off;
        }
        let t = media::seek_target(t, s.media.info.duration, s.media.info.fps);
        if s.media.send(Cmd::Seek(t)) {
            s.pending_seek = Some(t);
            s.finished = false;
        } else {
            self.toast("Decoder stopped");
        }
    }

    fn step_frame(&mut self, forward: bool) {
        let Some(s) = self.session.as_ref().filter(|s| s.media.info.seekable) else { return };
        s.clock.set_paused(true);
        let t = s.media.adjacent_frame(s.pending_seek.unwrap_or(s.last_pts), forward);
        self.seek_to(t);
    }

    fn cycle_loop(&mut self) {
        let Some(s) = self.session.as_mut().filter(|s| s.media.info.seekable) else { return };
        s.ab_loop = s.ab_loop.advance(s.pending_seek.unwrap_or(s.last_pts));
        let label = match s.ab_loop {
            AbLoop::Off => "A–B loop off".to_string(),
            AbLoop::Start(a) => format!("Loop start · {}", ui::fmt_time(a, false)),
            AbLoop::Active(a, b) => format!("Loop · {} – {}", ui::fmt_time(a, false), ui::fmt_time(b, false)),
        };
        self.toast(label);
    }

    fn bookmark(&mut self, remove: Option<u64>) {
        let Some(s) = self.session.as_ref().filter(|s| s.media.info.seekable) else { return };
        let Some(file) = self.current.as_ref().filter(|p| !p.contains("://")) else { return };
        let ms = remove.unwrap_or_else(|| (s.pending_seek.unwrap_or(s.last_pts) * 1000.0).round() as u64);
        let times = self.bookmarks.entry(file.clone()).or_default();
        let message = match times.binary_search(&ms) {
            Ok(i) if remove.is_some() => {
                times.remove(i);
                "Bookmark removed"
            }
            Err(i) if remove.is_none() => {
                times.insert(i, ms);
                "Bookmark added"
            }
            _ => return,
        };
        self.save_config();
        self.toast(message);
    }

    fn stop(&mut self) {
        if self.session.as_ref().is_some_and(|s| !s.media.info.seekable) {
            self.close();
            return;
        }
        if let Some(s) = &mut self.session {
            s.ab_loop = AbLoop::Off;
            s.clock.set_paused(true);
        }
        self.seek_to(0.0);
    }

    fn toggle_interp(&mut self) {
        self.interpolate = !self.interpolate;
        self.reseek(Cmd::SetInterpolation(self.interpolate));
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
        self.remember_picture();
        self.compare = false;
        self.push_settings();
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
            if self.session.as_ref().is_some_and(|s| !s.media.info.seekable) {
                if let Some(path) = self.current.clone() {
                    self.open(&path);
                }
                return;
            }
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
        let (w, h) = s.geometry.size();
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
        let (vw, vh) = s.geometry.size();
        let a = vw as f64 / vh as f64;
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
        let active = self.active_series.as_ref();
        let picture = active.map(|s| s.picture.clone()).unwrap_or_else(|| prefs::Picture::from(&self.settings, self.enhance));
        Config {
            volume: self.volume,
            muted: self.muted,
            output_device: self.output_device.clone(),
            audio_delay_ms: self.audio_delay_ms,
            interpolate: self.interpolate,
            enhance: picture.enhance,
            ambient: self.ambient,
            fps: if self.fps_auto { None } else { Some(self.settings.target.fps.round() as u32) },
            quality: self.settings.quality,
            deinterlace: self.settings.deinterlace,
            upscaler: self.settings.upscaler,
            downscaler: self.settings.downscaler,
            deband: picture.deband,
            sharpen: picture.sharpen,
            picture: picture.color,
            sources: self.catalog.sources.as_ref().clone(),
            watchlist: self.watchlist.clone(),
            source_index: self.catalog.index,
            recent: self.recent.clone(),
            history: self.history.clone(),
            bookmarks: self.bookmarks.clone(),
            dsp: active.map_or(&self.dsp, |s| &s.dsp).clone(),
            autoplay: self.autoplay,
            distraction_free: self.distraction_free,
            lock_aspect: self.lock_aspect,
            auto_crop: self.auto_crop,
            sub_style: self.sub_style.clone(),
            languages: active.map_or(self.languages, |s| s.languages),
            series: self.series.clone(),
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
            seekable: false,
            connecting: self.opening.is_some(),
            buffering: false,
            media_error: self.media_error.as_ref().map(|(_, message, _)| message.clone()),
            name: String::new(),
            pos: 0.0,
            duration: 0.0,
            paused: false,
            finished: false,
            volume: self.volume,
            muted: self.muted,
            output: self.audio.as_ref().map(|a| (a.output_id.clone(), a.output_name.clone())).unwrap_or_default(),
            audio_delay_ms: self.audio_delay_ms,
            has_audio: false,
            interp_on: self.interpolate,
            interp_active: false,
            interp_engine: "",
            motion_reason: "",
            src_fps: 0.0,
            out_fps: 0.0,
            display_fps: self.display.fps,
            enhance_on: self.enhance,
            ambient: self.ambient,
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
            ab_loop: AbLoop::Off,
            bookmarks: self.current.as_ref().filter(|p| !p.contains("://")).map(|p| self.bookmarks.get(p).cloned().unwrap_or_default()),
            sources: self.catalog.sources.clone(),
            source_index: self.catalog.index,
            catalog: self.catalog.state.clone(),
            watchlist: self.watchlist.clone(),
            library: self
                .recent
                .iter()
                .map(|p| {
                    let (opened, resume) = self.history.get(p).copied().unwrap_or((0, 0.0));
                    let pr = self.probes.get(p);
                    ui::LibItem { path: p.clone(), opened, resume, duration: pr.map(|x| x.duration).filter(|d| *d > 0.0), format: pr.map(|x| x.format()) }
                })
                .collect(),
            playlist: self.playlist.clone(),
            playlist_durations: self.prober.durations.clone(),
            gpu,
            speed: self.speed,
            audio_tracks: vec![],
            audio_track: None,
            sub_tracks: vec![],
            sub: SubSel::Off,
            sub_delay: 0.0,
            sub_style: self.sub_style.clone(),
            languages: self.languages,
            hide_ads: self.hide_ads,
            sub_now: vec![],
            video_size: (0, 0),
            geometry: self.session.as_ref().map(|s| s.geometry),
            sub_can_sync: false,
            sync_progress: self.sync.as_ref().map(|j| j.progress.load(Ordering::Relaxed) as f32 / 1000.0),
            synced: None,
            dsp: self.dsp.clone(),
            dsp_bypass: self.dsp_bypass,
            spectrum: self.spectrum.levels.clone(),
            autoplay: self.autoplay,
            distraction_free: self.distraction_free,
            compare: self.compare,
            intro: None,
            window_height: self.window_height,
        };
        if let Some(s) = &self.session {
            let st = s.media.status.lock().unwrap().clone();
            v.has_media = true;
            v.seekable = s.media.info.seekable;
            v.buffering = !s.clock.paused() && s.queue.is_empty() && s.media.frames.is_empty() && s.media.buffering();
            v.name = s.name.clone();
            v.pos = if (s.finished || s.ended.is_some()) && s.media.info.duration > 0.0 {
                s.media.info.duration
            } else if st.video_eof && s.queue.is_empty() && s.media.frames.is_empty() && s.clock.is_audio() {
                // Keep the timeline and subtitles advancing over an audio-only tail.
                s.clock.now().unwrap_or(s.last_pts).max(s.last_pts)
            } else {
                s.pending_seek.unwrap_or(s.last_pts)
            };
            v.ab_loop = s.ab_loop;
            v.duration = s.media.info.duration;
            v.paused = s.clock.paused();
            v.finished = s.finished;
            v.has_audio = s.media.info.has_audio;
            v.interp_active = st.interpolating;
            v.interp_engine = st.engine;
            v.motion_reason = st.motion_reason;
            v.src_fps = s.media.info.fps;
            v.out_fps = st.out_fps;
            v.enhanced = st.enhanced;
            let i = &s.media.info;
            v.chapters = i.chapters.clone();
            v.video_size = s.geometry.size();
            v.intro = s.intro.map(|x| (x.start, x.end));
            v.audio_tracks = i.audio_tracks.iter().map(|(idx, l, _)| (*idx, l.clone())).collect();
            v.audio_track = s.audio_track;
            v.sub_tracks = i.sub_tracks.iter().map(|(idx, l, _)| (SubSel::Embedded(*idx), l.clone())).collect();
            for e in &s.externals {
                let p = self.current.as_deref().unwrap_or("");
                v.sub_tracks.push((SubSel::External(e.clone()), subs::external_label(p, e)));
            }
            v.sub = s.sub.clone();
            v.sub_delay = s.sub_delay;
            v.synced = s.synced.clone();
            {
                let store = s.media.subs.lock().unwrap();
                v.sub_can_sync = s.can_sync(&store);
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
                info.push(("HDR".to_string(), st.tone_mapper.map_or_else(|| h.to_string(), |m| format!("{h} → SDR ({m})"))));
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
            A::OpenDialog => self.open_dialog(false),
            A::AppendFiles => self.open_dialog(true),
            A::RemoveItem(i) => self.playlist.remove(i),
            A::ProbeDuration(path) => self.prober.request_duration(path),
            A::OpenFolder => {
                if let Some(dir) = self.pick_folder("Open folder") {
                    self.open_paths(vec![dir]);
                }
            }
            A::CreateLibrary(kind) => {
                let title = match kind {
                    library::Kind::Movies => "Choose movies folder",
                    library::Kind::Shows => "Choose series or TV shows folder",
                };
                if let Some(folder) = self.pick_folder(title) {
                    self.catalog.add(playlist::normalize(&folder.to_string_lossy()), kind);
                    self.library_changed();
                }
            }
            A::ToggleWatchlist(path) => {
                let saved = Arc::make_mut(&mut self.watchlist);
                if !saved.remove(&path) {
                    saved.insert(path);
                }
                self.save_config();
            }
            A::SelectLibrary(index) => {
                self.catalog.select(index);
                self.library_changed();
            }
            A::MetadataChanged => self.catalog.metadata_changed(),
            A::RefreshLibrary => {
                self.catalog.refresh();
                if let Some(u) = self.ui.as_mut() {
                    u.reset_library();
                }
            }
            A::RemoveLibrary => {
                self.catalog.remove();
                self.library_changed();
            }
            A::PlayLibrary { files, index, start } => {
                // Only the library page can start a new queue. Ignore stale clicks
                // if playback has already started during this frame.
                if self.session.is_some() {
                    return;
                }
                let Some(path) = files.get(index).cloned() else { return };
                // Keep even single movies explicit so Next never plays another
                // resolution of the same title or an unrelated sibling file.
                self.playlist = playlist::Playlist::new(files);
                self.initial_start = start;
                self.open(&path);
            }
            A::LibraryHome | A::ShowLibrary => {} // handled by the UI
            A::ToggleMini => self.toggle_mini(),
            A::ToggleLockAspect => self.toggle_lock_aspect(),
            A::ToggleDistractionFree => {
                self.distraction_free = !self.distraction_free;
                self.save_config();
            }
            A::FitToVideo => self.snap_to_aspect(),
            A::SetGeometry(choice) => {
                let (Some(s), Some(r)) = (&mut self.session, &mut self.renderer) else { return };
                let old = s.geometry.size();
                s.geometry = choice.unwrap_or(s.media.info.geometry);
                let auto_crop = s.geometry.auto_trim.is_some();
                if self.auto_crop != auto_crop {
                    s.bars = geometry::Bars::default();
                }
                r.set_geometry(s.geometry);
                if old != s.geometry.size() {
                    if self.lock_aspect && r.window.fullscreen().is_none() && !r.window.is_maximized() && self.mini.is_none() {
                        self.snap_to_aspect();
                    }
                    self.pending_resize = Some(Instant::now());
                }
                if self.auto_crop != auto_crop {
                    self.auto_crop = auto_crop;
                    self.save_config();
                }
            }
            A::Open(p) => self.open(&p),
            A::RetryOpen => {
                if let Some((path, _, start)) = self.media_error.take() {
                    self.initial_start = start;
                    self.open(&path);
                }
            }
            A::CancelOpen => {
                if self.session.is_none() {
                    self.playlist = playlist::Playlist::default();
                }
                self.initial_start = None;
                self.initial_sub = None;
                self.media_error = None;
                self.opening = None;
            }
            A::ClearRecent => {
                self.recent.clear();
                self.history.clear();
                self.prune_library();
                self.save_config();
            }
            A::RemoveRecent(path) => {
                self.recent.retain(|p| p != &path);
                self.history.remove(&path);
                self.prune_library();
                self.save_config();
            }
            A::Close => self.close(),
            A::Quit => self.quit = true,
            A::TogglePause => self.toggle_pause(),
            A::Stop => self.stop(),
            A::StepFrame(forward) => self.step_frame(forward),
            A::CycleLoop => self.cycle_loop(),
            A::Bookmark(remove) => self.bookmark(remove),
            A::GoToTime => {
                if self.session.as_ref().is_some_and(|s| s.media.info.seekable) {
                    if let Some(u) = self.ui.as_mut() {
                        u.go_to_time();
                    }
                }
            }
            A::SeekTo(t) => self.seek_to(t),
            A::SeekBy(d) => self.seek_by(d),
            A::Prev => self.open_sibling(-1),
            A::Next => self.open_sibling(1),
            A::OpenItem(index) => self.open_item(index),
            A::Repeat(mode) => {
                self.playlist.repeat = mode;
                if mode == playlist::Repeat::All {
                    self.autoplay = true;
                }
            }
            A::Shuffle => self.playlist.toggle_shuffle(),
            A::ToggleInterp => self.toggle_interp(),
            A::ToggleEnhance => self.toggle_enhance(),
            A::ToggleAmbient => {
                self.ambient = !self.ambient;
                self.save_config();
            }
            A::TargetFps(f) => self.set_target_fps(f),
            A::PicturePreset(preset) => {
                self.settings.set_picture(preset);
                // Only sharpening and debanding need the full enhancement graph.
                self.enhance |= preset.sharpen != 0 || preset.deband != 0;
                self.remember_picture();
                self.compare = false;
                self.push_settings();
                self.save_config();
            }
            A::Settings(s) => {
                let before = prefs::Picture::from(&self.settings, self.enhance);
                self.settings = s;
                if before != prefs::Picture::from(&self.settings, self.enhance) {
                    self.remember_picture();
                }
                self.compare = false;
                self.push_settings();
            }
            A::SetVolume(v) => self.set_volume(v),
            A::VolumeBy(d) => self.volume_by(d),
            A::SelectOutput(id) => {
                if let Some(audio) = &mut self.audio {
                    match audio.select(&id) {
                        Ok(()) => {
                            self.output_device = id;
                            self.save_config();
                        }
                        Err(e) => {
                            log::warn!("audio output: {e:#}");
                            self.toast("Cannot open audio output");
                        }
                    }
                }
            }
            A::AudioDelay(ms) => {
                self.audio_delay_ms = ms.clamp(-2000, 2000);
                if let Some(audio) = &self.audio {
                    audio.shared.delay_ms.store(self.audio_delay_ms, Ordering::Relaxed);
                }
            }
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
            A::SetAudioTrack(i) => self.choose_audio(i),
            A::SetSub(sel) => self.choose_sub(sel),
            A::Languages(languages) => self.set_languages(languages),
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
                if let Some(active) = &self.active_series {
                    self.series.entry(active.key.clone()).or_default().dsp = Some(p.clone());
                }
                self.dsp = p;
                self.dsp_bypass = false;
                self.dsp_apply();
                self.save_config();
            }
            A::ToggleDspBypass => {
                self.dsp_bypass = !self.dsp_bypass;
                self.dsp_apply();
            }
            A::ToggleAutoplay => {
                self.autoplay = !self.autoplay;
                if !self.autoplay && self.playlist.repeat == playlist::Repeat::All {
                    self.playlist.repeat = playlist::Repeat::Off;
                }
                self.save_config();
                self.toast(if self.autoplay { "Auto-play next file on" } else { "Auto-play next file off" });
            }
            A::ToggleCompare => self.toggle_compare(),
            A::Screenshot => self.screenshot(),
            A::SkipIntro => self.skip_intro(),
            A::SetWindowHeight(h) => self.set_window_height(h),
            A::ToggleSettingsPanel | A::TogglePlaylistPanel | A::About | A::Shortcuts | A::OpenUrlDialog => {} // handled by the UI
        }
    }

    fn on_key(&mut self, key: Key) {
        let ctrl = self.modifiers.control_key();
        if self.opening.is_some() || self.media_error.is_some() {
            match key.as_ref() {
                Key::Named(NamedKey::Escape) => self.apply(ui::Action::CancelOpen),
                Key::Named(NamedKey::Enter) if self.media_error.is_some() => self.apply(ui::Action::RetryOpen),
                Key::Character(c) if ctrl && c.eq_ignore_ascii_case("q") => self.quit = true,
                Key::Character(c) if ctrl && c.eq_ignore_ascii_case("w") => self.close(),
                _ => {}
            }
            return;
        }
        // A text field has the keyboard: only Esc reaches the player.
        if self.ui.as_ref().is_some_and(|u| u.wants_keyboard()) {
            if key == Key::Named(NamedKey::Escape) {
                if let Some(u) = self.ui.as_mut() {
                    u.escape();
                }
            }
            return;
        }
        match key.as_ref() {
            Key::Named(NamedKey::Space | NamedKey::MediaPlayPause) => self.toggle_pause(),
            Key::Named(NamedKey::MediaPlay) if self.session.as_ref().is_some_and(|s| s.clock.paused()) => self.toggle_pause(),
            Key::Named(NamedKey::MediaPause) if self.session.as_ref().is_some_and(|s| !s.clock.paused()) => self.toggle_pause(),
            Key::Named(NamedKey::MediaStop) => self.stop(),
            Key::Named(NamedKey::MediaTrackNext) => self.open_sibling(1),
            Key::Named(NamedKey::MediaTrackPrevious) => self.open_sibling(-1),
            Key::Named(NamedKey::MediaStepForward) => self.step_frame(true),
            Key::Named(NamedKey::MediaStepBackward) => self.step_frame(false),
            Key::Named(NamedKey::MediaFastForward) => self.seek_by(5.0),
            Key::Named(NamedKey::MediaRewind) => self.seek_by(-5.0),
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
                    (true, "o") => self.open_dialog(false),
                    (true, "w") => self.close(),
                    (true, "g") => self.apply(ui::Action::GoToTime),
                    (true, "b") => self.bookmark(None),
                    (false, ",") => self.step_frame(false),
                    (false, ".") => self.step_frame(true),
                    (false, "l") => self.cycle_loop(),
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

    /// The demuxer confirms the new epoch before we discard queued frames.
    fn reseek(&mut self, cmd: Cmd) {
        if let Some(s) = self.session.as_mut() {
            if !s.media.send(cmd) {
                self.toast("Decoder stopped");
            }
        }
    }

    fn set_speed(&mut self, sp: f64) {
        if self.session.as_ref().is_some_and(|s| !s.media.info.seekable) {
            self.toast("Speed cannot be changed on this stream");
            return;
        }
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
        if s.audio_track == Some(i) && !s.media.pending() {
            return;
        }
        self.reseek(Cmd::SetAudioTrack(i));
    }

    fn choose_audio(&mut self, i: usize) {
        if let (Some(active), Some(s)) = (&mut self.active_series, &self.session) {
            if s.audio_track == Some(i) && !s.media.pending() {
                if let Some(t) = s.media.info.audio_tracks.iter().find(|t| t.0 == i) {
                    let choice = prefs::Choice::embedded(t);
                    self.languages.audio = choice.name();
                    self.series.entry(active.key.clone()).or_default().audio = Some(choice);
                    self.save_config();
                }
                return;
            }
            active.pending_audio = Some(i);
        }
        self.set_audio_track(i);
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
        self.choose_audio(next);
    }

    fn set_languages(&mut self, languages: subs::Languages) {
        let previous = self.languages;
        if let Some(active) = &mut self.active_series {
            let p = self.series.entry(active.key.clone()).or_default();
            if previous.audio != languages.audio {
                active.pending_audio = None;
                p.audio = Some(prefs::Choice::language(languages.audio));
            }
            if previous.subtitles != languages.subtitles {
                active.pending_sub = None;
                p.subtitles = Some(prefs::Choice::language(languages.subtitles));
            }
        }
        self.languages = languages;
        self.save_config();
        let Some(s) = &self.session else { return };
        let info = &s.media.info;
        if previous.audio != languages.audio && info.has_audio {
            let track = subs::preferred_track(&info.audio_tracks, languages.audio).or(info.default_audio);
            if let Some(i) = track {
                self.set_audio_track(i);
            }
        } else if previous.subtitles != languages.subtitles {
            let external = subs::preferred_external(self.current.as_deref().unwrap_or(""), &s.externals, languages.subtitles);
            let sel = external.map(SubSel::External)
                .or_else(|| subs::preferred_track(&info.sub_tracks, languages.subtitles).map(SubSel::Embedded))
                .unwrap_or(SubSel::Off);
            if s.sub != sel {
                self.set_sub(sel);
            }
        }
    }

    /// Remember an explicit Off choice. Auto-selection and a failed load
    /// must never silently change the stored preference.
    fn choose_sub(&mut self, sel: SubSel) {
        if let Some(active) = &mut self.active_series {
            if sel == SubSel::Off {
                self.languages.subtitles = "Off";
                active.pending_sub = None;
                self.series.entry(active.key.clone()).or_default().subtitles = Some(prefs::Choice::language("Off"));
                self.save_config();
            } else {
                active.pending_sub = Some(sel.clone());
            }
            self.set_sub(sel);
            return;
        }
        let old = self.languages.subtitles;
        if sel == SubSel::Off {
            self.languages.subtitles = "Off";
        } else if old == "Off" {
            self.languages.subtitles = "Automatic";
        }
        if old != self.languages.subtitles {
            self.save_config();
        }
        self.set_sub(sel);
    }

    fn cycle_sub(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let mut all = vec![SubSel::Off];
        all.extend(s.media.info.sub_tracks.iter().map(|t| SubSel::Embedded(t.0)));
        all.extend(s.externals.iter().cloned().map(SubSel::External));
        if all.len() == 1 {
            self.toast("No subtitles in this file");
            return;
        }
        let cur = all.iter().position(|x| *x == s.sub).unwrap_or(0);
        let next = all[(cur + 1) % all.len()].clone();
        self.choose_sub(next);
    }

    /// Pick a subtitle track: embedded ones are decoded as the file plays,
    /// external files are read whole in the background.
    fn set_sub(&mut self, sel: SubSel) {
        let Some(s) = self.session.as_mut() else { return };
        if let Some(j) = self.sync.take() {
            j.cancel.store(true, Ordering::Relaxed);
        }
        if let SubSel::Embedded(i) = sel {
            if s.media.send(Cmd::SetSubTrack(Some(i))) {
                s.requested_sub = Some(i);
            } else {
                self.toast("Decoder stopped");
            }
            return;
        }
        let was_embedded = s.requested_sub.take().is_some() || matches!(s.sub, SubSel::Embedded(_));
        s.sub = sel.clone();
        s.sub_orig = None;
        s.synced = None;
        s.sub_delay = 0.0;
        s.media.subs.lock().unwrap().clear();
        if was_embedded {
            s.media.send(Cmd::SetSubTrack(None));
        }
        let label = if let SubSel::External(path) = sel {
            let label = subs::external_label(self.current.as_deref().unwrap_or(""), &path);
            let tx = self.sub_tx.clone();
            std::thread::Builder::new()
                .name("motio-subs".into())
                .spawn(move || {
                    let r = subs::load_file(&path).map_err(|e| format!("{e:#}"));
                    let _ = tx.send((path, r));
                })
                .ok();
            label
        } else {
            "Off".to_string()
        };
        self.playback_notice("Subtitles", label);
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
        self.choose_sub(SubSel::External(p));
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
        let source = {
            let store = s.media.subs.lock().unwrap();
            if !s.can_sync(&store) {
                return;
            }
            if let Some(orig) = &s.sub_orig {
                sync::Source::Loaded(orig.clone())
            } else if let SubSel::Embedded(i) = s.sub {
                sync::Source::Embedded(i)
            } else {
                sync::Source::Loaded(store.events.clone())
            }
        };
        let stream = s.audio_track;
        let progress = Arc::new(AtomicU32::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let (p2, c2) = (progress.clone(), cancel.clone());
        let worker = std::thread::Builder::new()
            .name("motio-sync".into())
            .spawn(move || {
                let t0 = Instant::now();
                let r = sync::analyse(&path, stream, source, &p2, &c2)
                    .and_then(|(map, events)| sync::fit(&events, &map).map(|fit| (fit, events)))
                    .map_err(|e| format!("{e:#}"));
                log::info!("subtitle sync took {:.1}s", t0.elapsed().as_secs_f64());
                let _ = tx.send(r);
            });
        if let Err(e) = worker {
            self.toast2("Couldn't sync", e.to_string());
            return;
        }
        self.sync = Some(SyncJob { progress, cancel, rx });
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
        if self.session.is_none() || (!self.enhance && self.settings.color_neutral()) {
            self.toast2("Compare", "No picture adjustments");
            return;
        }
        self.compare = !self.compare;
        self.push_settings();
        self.toast(if self.compare { "Original picture" } else { "Enhanced picture" });
    }

    fn dsp_apply(&self) {
        if let Some(a) = &self.audio {
            if self.dsp_bypass {
                a.shared.set_dsp(&dsp::DspParams::default());
            } else {
                a.shared.set_dsp(&self.dsp);
            }
        }
    }

    fn screenshot(&mut self) {
        let Some(s) = self.session.as_ref() else { return };
        let Some(f) = s.shown.as_ref() else { return };
        let f = f.nearest_real(); // an in-between has no picture of its own to save
        let still = shot::Still { geometry: s.geometry, width: f.width, height: f.height, y: f.y.to_vec(), uv: f.uv.to_vec(), full_range: f.full_range, bt709: f.bt709 };
        let stem = Path::new(&s.name).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| "Motio".into());
        let t = ui::fmt_time(s.last_pts, true).replace(':', ".");
        let mut path = shot::folder().join(format!("{stem} {t}.png"));
        let mut n = 2;
        while path.exists() {
            path = shot::folder().join(format!("{stem} {t} ({n}).png"));
            n += 1;
        }
        let (w, h) = still.size();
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

    fn poll_open(&mut self) {
        // A slow share may still be connecting when the user changes the
        // queue or replays the previous file. Never commit a stale successor.
        if let Some(job) = self.opening.as_ref().filter(|j| !j.path.contains("://")) {
            if !self.session.as_ref().is_some_and(|s| s.finished)
                || preload_path(&self.playlist, self.autoplay) != Some(job.path.as_str())
            {
                self.opening = None;
                return;
            }
        }
        if let Some(result) = self.opening.as_mut().and_then(media::Opening::poll) {
            let job = self.opening.take().unwrap();
            match result {
                Ok(input) => self.open_input(&job.path, input),
                Err(e) if !job.path.contains("://") && matches!(e.downcast_ref::<ffmpeg_next::Error>(),
                    Some(ffmpeg_next::Error::Other { errno: ffmpeg_next::error::ENOENT })) => {
                    if let Some(i) = self.playlist.neighbour(1) {
                        self.playlist.remove(i);
                    }
                    self.toast("File no longer available");
                }
                Err(e) => self.open_failed(&job.path, e),
            }
        }
    }

    /// Per frame: background results (subtitle files, sync), the visualizer,
    /// and auto-next at the end of a file.
    fn housekeeping(&mut self) {
        self.poll_open();
        if self.opening.is_none() && self.media_error.is_none() {
            let error = self.session.as_ref().and_then(|s| s.media.status.lock().unwrap().playback_error.take());
            if let (Some(message), Some(path)) = (error, self.current.as_ref()) {
                let path = path.clone();
                self.close();
                self.media_error = Some((path, message, None));
            }
        }
        if let Some(audio) = &mut self.audio {
            if audio.recover(&self.output_device) {
                let name = audio.output_name.clone();
                if name.is_empty() {
                    self.toast("Audio output unavailable");
                } else {
                    self.playback_notice("Audio output", name);
                }
            }
        }
        if self.session.is_none() && self.opening.is_none() {
            if self.ui.as_ref().is_some_and(|u| u.browsing()) {
                self.catalog.ensure();
                self.catalog.poll();
            } else {
                self.request_home_probes();
            }
        } else if let Some(s) = self.session.as_mut().filter(|s| s.pending_extras && s.shown.is_some()) {
            s.pending_extras = false;
            let detect = s.media.info.has_audio && s.intro.is_none();
            if let Some(path) = self.current.clone() {
                self.previewer.open(&path);
                if detect {
                    self.start_intro_job(&path);
                }
            }
        }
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
        // A pending embedded track change can still clear the subtitle store.
        // Leave external results queued until the demuxer has acknowledged it.
        while !self.session.as_ref().is_some_and(|s| s.media.pending()) {
            let Ok((path, res)) = self.sub_rx.try_recv() else { break };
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
                    if let Some(active) = self.active_series.as_mut().filter(|a| a.pending_sub.as_ref() == Some(&s.sub)) {
                        active.pending_sub = None;
                        if let Some(choice) = prefs::Choice::external(self.current.as_deref().unwrap_or(""), &path) {
                            self.languages.subtitles = choice.name();
                            self.series.entry(active.key.clone()).or_default().subtitles = Some(choice);
                            self.save_config();
                        }
                    }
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
                self.sync = None;
                match res {
                    Ok((fit, orig)) => {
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
                            s.sub_orig = Some(orig);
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

        if let Some(s) = &self.session {
            if let AbLoop::Active(a, b) = s.ab_loop {
                if !s.clock.paused() && s.pending_seek.is_none() && s.shown.as_ref().is_some_and(|f| f.epoch == s.epoch && f.pts >= b) {
                    self.seek_to(a);
                    return;
                }
            }
        }

        // auto-next: the decoder hit the end and the last frame is out
        if self.opening.is_some() || self.media_error.is_some() {
            return;
        }
        let next = self.playlist.neighbour(1);
        if let Some(s) = self.session.as_mut() {
            let (eof, video_eof) = {
                let st = s.media.status.lock().unwrap();
                (st.eof, st.video_eof)
            };
            let video_done = video_eof && s.queue.is_empty() && s.media.frames.is_empty();
            if !s.media.pending() && video_done {
                // A seek into a trailing audio segment has no first picture.
                if let Some(target) = s.pending_seek.take() {
                    s.clock.video_ready(target);
                }
            }
            let done = !s.media.pending() && eof && s.clock.finish_audio() && video_done;
            // Probe just before the boundary. Never start decoding, alter the
            // queue, or expose errors while the current file is still playing.
            let duration = s.media.info.duration;
            let upcoming = preload_path(&self.playlist, self.autoplay).filter(|_| {
                !s.clock.paused() && !matches!(s.ab_loop, AbLoop::Active(..)) && s.pending_seek.is_none()
                    && (done || (s.shown.is_some() && duration > 0.0 && duration - s.last_pts <= 5.0 * s.clock.speed()))
            });
            if s.preload.as_ref().map(|job| job.path.as_str()) != upcoming {
                s.preload = upcoming.and_then(|path| media::Opening::start(path).ok());
            }
            if !done || s.clock.paused() {
                s.ended = None;
            } else {
                let since = *s.ended.get_or_insert_with(Instant::now);
                // Both queues have drained. Leave the last picture up for
                // one source frame instead of a fixed pause between episodes.
                if since.elapsed().as_secs_f64() >= 1.0 / (s.media.info.fps.max(1.0) * s.clock.speed()) {
                    s.ended = None;
                    if s.media.info.seekable && (self.playlist.repeat == playlist::Repeat::One
                        || (self.playlist.repeat == playlist::Repeat::All && self.playlist.files.len() == 1))
                    {
                        self.seek_to(0.0);
                    } else {
                        // A missing or unreadable next entry must not trigger an endless retry.
                        s.clock.set_paused(true);
                        s.finished = true;
                        if let Some(job) = s.preload.take() {
                            self.opening = Some(job);
                            self.poll_open();
                        } else if let Some(i) = next.filter(|_| self.autoplay) {
                            self.open_item(i);
                        }
                    }
                }
            }
        }
    }

    fn handle_replies(&mut self) {
        let Some(s) = self.session.as_mut() else { return };
        let mut notice = None;
        let mut changed = false;
        let mut error = None;
        while let Some(reply) = s.media.try_reply() {
            if reply.epoch != s.epoch {
                s.queue.clear();
                s.still_for = None;
                s.epoch = reply.epoch;
            }
            if let Some(e) = reply.error {
                match reply.cmd {
                    Cmd::Seek(_) | Cmd::Stop => s.pending_seek = None,
                    Cmd::SetSpeed(_) => self.speed = s.clock.speed(),
                    Cmd::SetInterpolation(_) => self.interpolate = s.media.interpolation_enabled(),
                    Cmd::SetSubTrack(i) if s.requested_sub == i => s.requested_sub = None,
                    _ => {}
                }
                log::warn!("{:?}: {e}", reply.cmd);
                error = Some(e);
                continue;
            }
            match reply.cmd {
                Cmd::SetAudioTrack(i) => {
                    if s.audio_track != Some(i) {
                        if let Some(job) = self.sync.take() {
                            job.cancel.store(true, Ordering::Relaxed);
                        }
                    }
                    s.audio_track = Some(i);
                    if let Some(track) = s.media.info.audio_tracks.iter().find(|t| t.0 == i) {
                        if let Some(active) = self.active_series.as_mut().filter(|a| a.pending_audio == Some(i)) {
                            active.pending_audio = None;
                            let choice = prefs::Choice::embedded(track);
                            self.languages.audio = choice.name();
                            self.series.entry(active.key.clone()).or_default().audio = Some(choice);
                            changed = true;
                        }
                        notice = Some(("Audio", track.1.clone()));
                    }
                }
                Cmd::SetSubTrack(Some(i)) if s.requested_sub.is_some() => {
                    if s.requested_sub == Some(i) {
                        s.requested_sub = None;
                    }
                    s.sub = SubSel::Embedded(i);
                    s.sub_orig = None;
                    s.synced = None;
                    s.sub_delay = 0.0;
                    if let Some(track) = s.media.info.sub_tracks.iter().find(|t| t.0 == i) {
                        if let Some(active) = self.active_series.as_mut().filter(|a| a.pending_sub.as_ref() == Some(&s.sub)) {
                            active.pending_sub = None;
                            let choice = prefs::Choice::embedded(track);
                            self.languages.subtitles = choice.name();
                            self.series.entry(active.key.clone()).or_default().subtitles = Some(choice);
                            changed = true;
                        }
                        s.media.subs.lock().unwrap().label = track.1.clone();
                        notice = Some(("Subtitles", track.1.clone()));
                    }
                }
                _ => {}
            }
        }
        if changed { self.save_config(); }
        if let Some(message) = error {
            self.toast2("Playback", message);
        } else if let Some((title, detail)) = notice {
            self.playback_notice(title, detail);
        }
    }

    /// Pick the frame due now and upload it.
    fn tick(&mut self) {
        self.handle_replies();
        let (Some(r), Some(s)) = (self.renderer.as_mut(), self.session.as_mut()) else { return };
        if s.media.pending() {
            return;
        }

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

        let first = s.shown.as_ref().is_none_or(|f| f.epoch != s.epoch);
        match s.clock.now() {
            None if first => {
                // Release the audio callback only after the first picture is
                // available. While paused or waiting for audio, hold it.
                if let Some(f) = s.queue.pop_front() {
                    s.last_pts = f.pts;
                    r.upload(&f);
                    s.clock.video_ready(f.pts);
                    s.shown = Some(f);
                    self.stats.shown += 1;
                }
            }
            None => s.clock.video_ready(s.last_pts),
            Some(_) if s.clock.paused() && !first => {}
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
        if self.auto_crop {
            if let Some(g) = s.shown.as_ref().and_then(|f| s.bars.update(f, s.geometry)) {
                self.apply(ui::Action::SetGeometry(Some(g)));
            }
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
        self.stats.dropped_total += u64::from(self.stats.dropped);
        self.stats.shown = 0;
        self.stats.dropped = 0;
        self.stats.since = Some(now);

        let (Some(r), Some(s)) = (self.renderer.as_ref(), self.session.as_ref()) else { return };
        let st = s.media.status.lock().unwrap().clone();
        let i = &s.media.info;
        let mode = if st.interpolating {
            format!("{:.3} → {:.2} fps ({}, {:?})", i.fps, st.out_fps, st.engine, self.settings.quality)
        } else if !st.motion_reason.is_empty() {
            format!("{:.3} fps ({})", i.fps, st.motion_reason)
        } else {
            format!("{:.3} fps (no interpolation)", i.fps)
        };
        let enh = match st.enhanced {
            Some((w, h)) => format!("{w}x{h} {} + deband {}", self.settings.upscaler, self.settings.deband),
            None => "off".to_string(),
        };
        let _ = &enh;
        let hdr = match (i.hdr, st.tone_mapper) {
            (Some(h), Some(m)) => format!("{h} → SDR ({m})"),
            (Some(h), None) => h.to_string(),
            (None, _) => "SDR".to_string(),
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
                if st.interpolating && st.rife_width != 0 {
                    format!("{:.3} → {:.2} fps · RIFE {} px", i.fps, st.out_fps, st.rife_width)
                } else {
                    mode.clone()
                },
            ),
            ("Audio".into(), if i.audio.is_empty() { "none (wall clock)".to_string() } else if s.clock.is_audio() { format!("{} (master clock)", i.audio) } else { format!("{} (ended)", i.audio) }),
            ("Display".into(), format!("{:.0} fps shown · {} dropped total", self.stats.fps, self.stats.dropped_total)),
            ("Produced".into(), format!("{} source · {} synthetic", st.source, st.synthetic)),
        ];
        if st.rife_width != 0 {
            self.stats_rows.push(("RIFE".into(), format!("{} held · {} late", st.held, st.skipped)));
        }
        if i.has_audio && !s.clock.paused() && s.shown.is_some() && s.pending_seek.is_none() {
            if let Some(time) = s.clock.now() {
                self.stats_rows.push(("A/V".into(), format!("{:+.0} ms", (time - s.last_pts) * 1000.0)));
            }
        }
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
    fn new_events(&mut self, el: &ActiveEventLoop, cause: winit::event::StartCause) {
        if !matches!(cause, winit::event::StartCause::ResumeTimeReached { .. }) {
            return;
        }
        el.set_control_flow(ControlFlow::Wait);
        let Some(r) = self.renderer.as_mut() else { return };
        if r.window.is_minimized() == Some(true) {
            // A minimized window may never receive WM_PAINT. Keep draining the
            // decoder so audio and auto-next work, without any GPU presentation.
            r.suspended = true;
            self.tick();
            self.update_stats();
            self.housekeeping();
            let playing = self.session.as_ref().is_some_and(|s| !s.clock.paused());
            el.set_control_flow(ControlFlow::wait_duration(Duration::from_millis(if playing { 32 } else { 100 })));
        } else {
            r.window.request_redraw();
        }
    }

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
                let mut ui = ui::Ui::new(&window, r.device(), r.format());
                if !self.catalog.sources.is_empty() {
                    ui.open_library();
                }
                self.ui = Some(ui);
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
                    if r.window.is_minimized() == Some(true) {
                        el.set_control_flow(ControlFlow::wait_duration(Duration::from_millis(32)));
                    } else {
                        r.resize(sz.width, sz.height);
                    }
                }
                self.pending_resize = Some(Instant::now());
            }
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            WindowEvent::DroppedFile(path) => {
                // Windows sends one event per file in a single drop.
                self.dropped.push(path);
                if let Some(r) = &self.renderer {
                    r.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, is_synthetic: false, .. } if event.state == ElementState::Pressed => {
                self.on_key(event.logical_key.clone());
            }
            WindowEvent::RedrawRequested => {
                if !self.dropped.is_empty() {
                    let paths = std::mem::take(&mut self.dropped);
                    self.open_paths(paths);
                }
                if let Some(r) = self.renderer.as_mut() {
                    if r.window.is_minimized() == Some(true) {
                        el.set_control_flow(ControlFlow::wait_duration(Duration::from_millis(32)));
                        return;
                    }
                    if r.suspended {
                        r.suspended = false;
                        if let Some(f) = self.session.as_ref().and_then(|s| s.shown.as_ref()) {
                            r.upload(f);
                        }
                    }
                }
                // Results from the background prober: facts and thumbnails.
                while let Ok((path, res)) = self.prober.rx.try_recv() {
                    if !self.recent.contains(&path) {
                        continue;
                    }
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
                self.prober.update_durations(&self.playlist.files);
                let view = self.view();
                let actions = match (self.ui.as_mut(), self.renderer.as_ref()) {
                    (Some(u), Some(r)) => u.run(&r.window, &view, r.device(), r.queue()),
                    _ => vec![],
                };
                drop(view); // release playlist and duration snapshots before mutating either
                for a in actions {
                    self.apply(a);
                }
                if let Some(t) = self.ui.as_mut().and_then(|u| u.take_preview_want()) {
                    self.previewer.want(t);
                }
                if let Some(r) = self.renderer.as_mut() {
                    r.render(self.ui.as_mut(), self.ambient); // blocks on vsync → paced at the display refresh rate
                    let playing = self.session.as_ref().is_some_and(|s| !s.clock.paused() || s.media.pending());
                    let repaint = self.ui.as_ref().map_or(Duration::MAX, |u| u.repaint_after);
                    if playing || repaint.is_zero() {
                        el.set_control_flow(ControlFlow::Wait);
                        r.window.request_redraw();
                    } else {
                        // Cap the wait for async work that doesn't emit window events.
                        let poll = if self.session.as_ref().is_some_and(|s| s.pending_seek.is_some()) {
                            // A paused seek into an audio-only tail may never get a picture.
                            32
                        } else if self.opening.is_some() || self.pending_resize.is_some() {
                            100
                        } else {
                            250
                        };
                        el.set_control_flow(ControlFlow::wait_duration(repaint.min(Duration::from_millis(poll))));
                    }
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
    // HTTP traces may include TMDB query credentials. Log only our own
    // redacted status messages, even with verbose player diagnostics.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .filter_module("ureq", log::LevelFilter::Off)
        .filter_module("ureq_proto", log::LevelFilter::Off)
        .filter_module("ureq::util", log::LevelFilter::Off)
        .init();
    media::init()?;
    // `motio --sync-test <video> <subtitle-file|stream:index>`: run auto-sync without a window
    let raw: Vec<String> = std::env::args().collect();
    if raw.get(1).map(String::as_str) == Some("--sync-test") && raw.len() >= 4 {
        let (video, sub) = (&raw[2], &raw[3]);
        let source = match sub.strip_prefix("stream:") {
            Some(index) => sync::Source::Embedded(index.parse()?),
            None => sync::Source::Loaded(subs::load_file(sub)?),
        };
        let t0 = Instant::now();
        let (p, c) = (AtomicU32::new(0), AtomicBool::new(false));
        let (map, ev) = sync::analyse(video, None, source, &p, &c)?;
        let ads: Vec<&str> = ev.iter().filter(|e| e.ad).map(|e| e.text.as_str()).collect();
        println!("{} lines, adverts: {ads:?}", ev.len());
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
    let audio = Some(AudioOut::new(&cfg.output_device, cfg.audio_delay_ms));
    let el = EventLoop::new()?;
    el.set_control_flow(ControlFlow::Wait);

    let fps = args.fps.or(cfg.fps);
    let target = fps.map(|f| TargetFps { fps: f as f64, expr: f.to_string() }).unwrap_or(TargetFps { fps: 60.0, expr: "60".into() });
    let mut settings = VideoSettings::new(target.clone());
    settings.quality = cfg.quality;
    settings.deinterlace = cfg.deinterlace;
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
        opening: None,
        media_error: None,
        interpolate: args.interpolate.unwrap_or(cfg.interpolate),
        enhance: args.enhance.unwrap_or(cfg.enhance),
        ambient: cfg.ambient,
        settings,
        fps_auto: fps.is_none(),
        display: target,
        volume: cfg.volume,
        muted: cfg.muted,
        output_device: cfg.output_device,
        audio_delay_ms: cfg.audio_delay_ms,
        on_top: false,
        show_stats: false,
        catalog: library::Catalog::new(cfg.sources, cfg.source_index),
        watchlist: cfg.watchlist,
        recent: cfg.recent,
        history: cfg.history,
        bookmarks: cfg.bookmarks,
        prober: Prober::new(),
        previewer: Previewer::new(),
        probes: HashMap::new(),
        probe_asked: HashMap::new(),
        frame_times: VecDeque::new(),
        last_frame: None,
        mini: None,
        current: None,
        playlist: playlist::Playlist::default(),
        dropped: vec![],
        pending_resize: None,
        video_rect: (0, 0, 0, 0),
        stats: Stats::default(),
        stats_rows: vec![],
        title_stats: std::env::var("MOTIO_TITLE_STATS").is_ok_and(|v| v == "1"),
        modifiers: ModifiersState::empty(),
        quit: false,
        speed: 1.0,
        dsp: cfg.dsp,
        dsp_bypass: false,
        autoplay: cfg.autoplay,
        distraction_free: cfg.distraction_free,
        lock_aspect: cfg.lock_aspect,
        auto_crop: cfg.auto_crop,
        sub_style: cfg.sub_style,
        languages: cfg.languages,
        series: cfg.series,
        active_series: None,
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
    el.run_app(&mut app)?;
    app.remember_position();
    app.save_config();
    // drop the session (decode thread) before audio
    app.session = None;
    Ok(())
}
