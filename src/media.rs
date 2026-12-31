//! Demux + decode.
//!
//! Two threads, like ffplay/mpv, so audio and video can never starve each other:
//!
//! * **demux thread** — reads packets, decodes + resamples audio straight into the
//!   audio ring buffer, and forwards video packets through a large packet queue.
//! * **video thread** — Vulkan hardware decode (software fallback), then an FFmpeg
//!   filter graph that optionally runs `fruc_vulkan` (NVIDIA Optical Flow frame
//!   interpolation) on the GPU, then downloads NV12 frames for the renderer.
//!   Interpolation runs in its own graph so [`guard`] can swap out in-between
//!   frames the optical flow got wrong (scene cuts, very fast motion).
//!
//! With a single thread, a container that interleaves audio in large blocks could
//! deadlock: the (interpolated) video frame queue filled up before the first audio
//! packet was read, so the audio clock never started and nothing drained the queue.

use std::collections::VecDeque;
use std::ptr;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, Context as _, Result};
use crossbeam_channel::{bounded, Receiver, RecvTimeoutError, Sender, TrySendError};
use ffmpeg_next as ff;
use ff::ffi;

use crate::audio::{AudioOut, AudioShared};
use crate::clock::Clock;
use crate::subs::{Languages, SubDecoder, Subs, TrackFlags};

mod guard;
mod input;
mod rife;
use guard::Fruc;
pub use input::{Input, Opening};
use rife::Rife;
pub use rife::Warp;

/// One decoded NV12 picture, tightly packed, ready for upload.
pub struct VideoFrame {
    pub epoch: u64,
    pub pts: f64,
    pub width: u32,
    pub height: u32,
    pub y: Arc<Vec<u8>>,
    pub uv: Arc<Vec<u8>>,
    pub full_range: bool,
    pub bt709: bool,
    /// Made up by the interpolator, as opposed to a decoded picture.
    pub synthetic: bool,
    /// An in-between the renderer builds: `y`/`uv` are the picture before it.
    pub warp: Option<Arc<Warp>>,
}

impl VideoFrame {
    /// The decoded picture nearest this frame: itself, unless it is a warp.
    pub fn nearest_real(&self) -> VideoFrame {
        let later = self.warp.as_ref().filter(|w| w.phase >= 0.5);
        VideoFrame {
            epoch: self.epoch,
            pts: self.warp.as_ref().map_or(self.pts, |w| w.source_pts),
            width: self.width,
            height: self.height,
            y: later.map_or_else(|| self.y.clone(), |w| w.b_y.clone()),
            uv: later.map_or_else(|| self.uv.clone(), |w| w.b_uv.clone()),
            full_range: self.full_range,
            bt709: self.bt709,
            synthetic: false,
            warp: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Cmd {
    Seek(f64),
    SetInterpolation(bool),
    /// Playback speed, 0.25..4 (pitch kept).
    SetSpeed(f64),
    /// Audio stream index.
    SetAudioTrack(usize),
    /// Embedded subtitle stream index; None = no embedded track.
    SetSubTrack(Option<usize>),
    Stop,
}

/// Commands are acknowledged after the operation succeeds or fails. Only
/// the demuxer knows whether a command actually started a new segment.
pub struct Reply {
    pub cmd: Cmd,
    pub epoch: u64,
    pub error: Option<String>,
    count: usize,
}

/// An audio or subtitle stream: (stream index, label, language and disposition).
pub type Track = (usize, String, TrackFlags);

/// Static facts about the opened file.
#[derive(Clone, Debug)]
pub struct MediaInfo {
    pub geometry: crate::geometry::Geometry,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    pub seekable: bool,
    pub initial_seek: Option<f64>,
    pub has_audio: bool,
    /// "HEVC Main 10".
    pub codec: String,
    /// "HDR10" / "HLG".
    pub hdr: Option<&'static str>,
    /// "E-AC-3 5.1 · 48 kHz" (empty without audio).
    pub audio: String,
    /// Chapter starts (seconds) and titles.
    pub chapters: Vec<(f64, String)>,
    pub audio_tracks: Vec<Track>,
    /// Stream index of the audio track playing at open.
    pub audio_index: Option<usize>,
    pub sub_tracks: Vec<Track>,
    pub sub_index: Option<usize>,
    pub default_audio: Option<usize>,
}

/// Live status the decode threads report to the UI.
#[derive(Clone, Debug, Default)]
pub struct Status {
    pub hw_decode: bool,
    pub interpolating: bool,
    /// What interpolates, for the UI: "RIFE" or "NVIDIA Optical Flow" (empty when nothing does).
    pub engine: &'static str,
    pub motion_reason: &'static str,
    pub rife_width: usize,
    pub source: u64,
    pub synthetic: u64,
    pub held: u64,
    pub skipped: u64,
    pub out_fps: f64,
    /// libplacebo enhancement active, with its output size.
    pub enhanced: Option<(u32, u32)>,
    pub playback_error: Option<String>,
    pub tone_mapper: Option<&'static str>,
    pub eof: bool,
    /// The video decoder and both filter stages have emitted their last frame.
    pub video_eof: bool,
}

/// Display rate the interpolator targets, e.g. 59.94 Hz as `60000/1001`-exact.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetFps {
    pub fps: f64,
    /// Exact rational for FFmpeg (`"60"`, `"59940/1000"`).
    pub expr: String,
}

/// RIFE network width limit and NVIDIA Optical Flow speed/quality preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrucQuality {
    /// slow up to ~1080p, medium above (measured to stay realtime on an RTX 3090).
    Auto,
    Fast,
    Balanced,
    Best,
}

impl FrucQuality {
    fn perf(self, pixels: i64) -> &'static str {
        match self {
            FrucQuality::Auto if pixels > 2_200_000 => "medium",
            FrucQuality::Auto => "slow",
            FrucQuality::Fast => "fast",
            FrucQuality::Balanced => "medium",
            FrucQuality::Best => "slow",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PicturePreset {
    pub name: &'static str,
    /// Brightness, contrast, saturation, gamma and hue.
    pub color: [f32; 5],
    pub sharpen: u8,
    pub deband: u8,
}

pub const NATURAL: PicturePreset = PicturePreset { name: "Natural", color: [0.0, 1.0, 1.0, 1.0, 0.0], sharpen: 0, deband: 0 };
pub const PICTURE_PRESETS: &[PicturePreset] = &[
    NATURAL,
    PicturePreset { name: "Vivid", color: [0.0, 1.035, 1.20, 0.98, 0.0], sharpen: 1, ..NATURAL },
    PicturePreset { name: "Cinema", color: [0.005, 1.0, 0.91, 0.85, 0.0], ..NATURAL },
    PicturePreset { name: "Bright", color: [0.0, 1.0, 1.06, 1.28, 0.0], ..NATURAL },
    PicturePreset { name: "Soft", color: [0.04, 0.92, 0.88, 1.11, 0.0], deband: 1, ..NATURAL },
];

/// Everything the user can tune about the picture.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoSettings {
    pub target: TargetFps,
    pub quality: FrucQuality,
    /// None = follow the decoded frame interlace flags.
    pub deinterlace: Option<bool>,
    /// libplacebo filter names (`ewa_lanczossharp`, `spline36`, …).
    pub upscaler: &'static str,
    pub downscaler: &'static str,
    /// 0 = off, 1 = low, 2 = medium, 3 = high.
    pub deband: u8,
    /// Adaptive sharpening after scaling: 0 = off, 1 = low, 2 = medium, 3 = high.
    pub sharpen: u8,
    /// -1..1
    pub brightness: f32,
    /// gains, 1 = neutral
    pub contrast: f32,
    pub saturation: f32,
    pub gamma: f32,
    /// degrees
    pub hue: f32,
}

impl VideoSettings {
    pub fn new(target: TargetFps) -> Self {
        let [brightness, contrast, saturation, gamma, hue] = NATURAL.color;
        Self {
            target,
            quality: FrucQuality::Auto,
            deinterlace: None,
            upscaler: "ewa_lanczos",
            downscaler: "mitchell",
            deband: NATURAL.deband,
            sharpen: NATURAL.sharpen,
            brightness, contrast, saturation, gamma, hue,
        }
    }

    pub fn color_neutral(&self) -> bool {
        self.brightness == 0.0 && self.contrast == 1.0 && self.saturation == 1.0 && self.gamma == 1.0 && self.hue == 0.0
    }

    pub fn set_picture(&mut self, p: PicturePreset) {
        [self.brightness, self.contrast, self.saturation, self.gamma, self.hue] = p.color;
        self.sharpen = p.sharpen;
        self.deband = p.deband;
    }

    pub fn picture_name(&self) -> &'static str {
        let color = [self.brightness, self.contrast, self.saturation, self.gamma, self.hue];
        PICTURE_PRESETS.iter()
            .find(|p| self.sharpen == p.sharpen && self.deband == p.deband
                && color.iter().zip(p.color).all(|(&a, b)| (a - b).abs() < 1e-3))
            .map_or("Custom", |p| p.name)
    }

    /// libplacebo options that can change at runtime (all flagged `T`).
    /// `scaling` = false for the plain (enhancement off) instance, which keeps
    /// bilinear scaling and no debanding.
    fn pl_options(&self, scaling: bool) -> Vec<(&'static str, String)> {
        let mut o = vec![];
        if scaling {
            let (it, th, gr) = match self.deband {
                1 => (1, 3.0, 4.0),
                2 => (2, 4.0, 6.0),
                3 => (4, 6.0, 10.0),
                _ => (1, 4.0, 6.0),
            };
            o.push(("upscaler", self.upscaler.to_string()));
            o.push(("downscaler", self.downscaler.to_string()));
            o.push(("deband", (self.deband > 0).to_string()));
            o.push(("deband_iterations", it.to_string()));
            o.push(("deband_threshold", th.to_string()));
            o.push(("deband_grain", gr.to_string()));
        }
        o.push(("brightness", format!("{:.3}", self.brightness)));
        o.push(("contrast", format!("{:.3}", self.contrast)));
        o.push(("saturation", format!("{:.3}", self.saturation)));
        o.push(("gamma", format!("{:.3}", self.gamma)));
        o.push(("hue", f64::from(self.hue).to_radians().to_string()));
        o
    }
}

/// Which libplacebo instance (if any) the current filter graph contains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pl {
    None,
    /// Format conversion / tone-mapping / colour only, at source size.
    Plain,
    /// Full enhancement: scaling to the screen, debanding, colour.
    Full,
}

/// State shared by the demux thread, the video thread and the UI.
struct Shared {
    /// Bumped on every seek; work tagged with an older epoch is discarded.
    epoch: AtomicU64,
    interpolate: AtomicBool,
    enhance: AtomicBool,
    /// libplacebo output size packed as (w << 32) | h; 0 = source size.
    out_size: AtomicU64,
    /// Bumped whenever the filter graph must be rebuilt (enhance toggle, resize).
    graph_gen: AtomicU64,
    settings: Mutex<VideoSettings>,
    /// Bumped on every settings change; applied live when possible.
    settings_gen: AtomicU64,
    /// Playback speed (f64 bits).
    speed: AtomicU64,
    network: Option<Arc<input::Network>>,
    stop: AtomicBool,
    /// Time (f64 bits) of a decoded picture the presenter asks for, or
    /// [`NO_STILL`]. See [`Media::request_still`].
    still: AtomicU64,
    /// Source timestamps near the playhead, before interpolation. No frame buffers retained.
    source_times: Mutex<VecDeque<f64>>,
    status: Arc<Mutex<Status>>,
}

const NO_STILL: u64 = u64::MAX;

/// Moved to the next session before dropping the old one. Its video worker
/// returns the network during shutdown, before Media::open runs again.
pub struct Resources {
    device: Option<HwDevice>,
    rife: Receiver<Rife>,
}

pub struct Media {
    pub resources: Option<Resources>,
    pub info: MediaInfo,
    /// Events of the selected subtitle track (embedded ones arrive as read).
    pub subs: Subs,
    pub frames: Receiver<VideoFrame>,
    /// Answers to [`Media::request_still`].
    pub stills: Receiver<VideoFrame>,
    pub status: Arc<Mutex<Status>>,
    cmd: Sender<Cmd>,
    replies: Receiver<Reply>,
    pending: usize,
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

type AudioSink = (Arc<AudioShared>, Arc<Mutex<rtrb::Producer<[f32; 3]>>>, u32);

pub fn seek_target(t: f64, duration: f64, fps: f64) -> f64 {
    let t = t.max(0.0);
    if duration > 0.0 { t.min((duration - 1.0 / fps.max(1.0)).max(0.0)) } else { t }
}

fn initial_seek(start: Option<f64>, resume: f64, duration: f64, fps: f64, seekable: bool) -> Option<f64> {
    if !seekable {
        return None;
    }
    let resume = (resume > 5.0 && (duration <= 0.0 || resume < duration - 20.0)).then_some(resume);
    start.or(resume).map(|t| seek_target(t, duration, fps))
}

#[test]
fn startup_seek_respects_explicit_start_and_resume_limits() {
    assert_eq!(initial_seek(None, 70.0, 100.0, 25.0, true), Some(70.0));
    assert_eq!(initial_seek(None, 80.0, 100.0, 25.0, true), None);
    assert_eq!(initial_seek(None, 5.0, 0.0, 25.0, true), None);
    assert_eq!(initial_seek(Some(0.0), 70.0, 100.0, 25.0, true), Some(0.0));
    assert_eq!(initial_seek(Some(120.0), 70.0, 100.0, 25.0, true), Some(99.96));
    assert_eq!(initial_seek(Some(60.0), 70.0, 100.0, 25.0, false), None);
}

impl Media {
    pub fn open(
        opened: Input,
        resources: Option<Resources>,
        settings: VideoSettings,
        interpolate: bool,
        enhance: bool,
        speed: f64,
        clock: Arc<Clock>,
        audio: Option<&AudioOut>,
        profile: Option<&crate::prefs::Profile>,
        languages: Languages,
        start: Option<f64>,
        resume: f64,
    ) -> Result<Self> {
        let seekable = opened.seekable();
        let speed = if seekable { speed } else { 1.0 };
        let Input { context: input, network, .. } = opened;
        let vstream = input
            .streams()
            .best(ff::media::Type::Video)
            .ok_or_else(|| anyhow!("no video stream"))?;
        let vidx = vstream.index();
        let geometry = crate::geometry::Geometry::from_stream(&vstream);
        let vtb = vstream.time_base();
        let (codec, hdr) = unsafe {
            let p = vstream.parameters().as_ptr();
            (crate::probe::video_codec(p), crate::probe::hdr_kind(p))
        };
        let (width, height) = unsafe {
            let p = vstream.parameters().as_ptr();
            ((*p).width as u32, (*p).height as u32)
        };
        let fr = vstream.avg_frame_rate();
        let fps = if fr.denominator() != 0 && fr.numerator() != 0 {
            fr.numerator() as f64 / fr.denominator() as f64
        } else {
            let r = vstream.rate();
            if r.denominator() != 0 { r.numerator() as f64 / r.denominator() as f64 } else { 24.0 }
        };
        let duration = if input.duration() > 0 {
            input.duration() as f64 / ffi::AV_TIME_BASE as f64
        } else {
            0.0
        };

        // ---- video decoder (Vulkan hwaccel when possible)
        let (device, previous) = match resources {
            Some(r) => (r.device, r.rife.try_recv().ok().filter(|_| interpolate)),
            None => (None, None),
        };
        let hw = device.or_else(create_vulkan_device);
        let device = hw.as_ref().and_then(|h| {
            let ptr = unsafe { ffi::av_buffer_ref(h.0) };
            (!ptr.is_null()).then_some(HwDevice(ptr))
        });
        let vdec = {
            let mut ctx = ff::codec::context::Context::from_parameters(vstream.parameters())?;
            unsafe {
                let c = ctx.as_mut_ptr();
                if let Some(h) = &hw {
                    (*c).hw_device_ctx = ffi::av_buffer_ref(h.0);
                    (*c).get_format = Some(pick_vulkan_format);
                }
                (*c).thread_count = 0; // auto
            }
            ctx.decoder().video()?
        };

        // ---- audio decoder
        let audio_sink: Option<AudioSink> = audio.map(|a| (a.shared.clone(), a.producer.clone(), a.rate));
        let default_audio = input.streams().best(ff::media::Type::Audio).map(|st| st.index());
        let chapters = crate::probe::chapters(&input);
        let mut audio_tracks = vec![];
        let mut sub_tracks = vec![];
        for st in input.streams() {
            let kind = st.parameters().medium();
            if kind != ff::media::Type::Audio && kind != ff::media::Type::Subtitle {
                continue;
            }
            let lang = st.metadata().get("language").map(str::to_string).unwrap_or_default();
            let flags = TrackFlags {
                language: crate::subs::language_name(&lang),
                default: st.disposition().contains(ff::format::stream::Disposition::DEFAULT),
                forced: st.disposition().contains(ff::format::stream::Disposition::FORCED),
                text_sub: kind == ff::media::Type::Subtitle && crate::subs::is_text_sub(st.parameters().id()),
            };
            let title = st.metadata().get("title").map(str::to_string).unwrap_or_default();
            let lang_name = crate::subs::language_name(&lang).map(str::to_string).unwrap_or(lang.clone());
            let desc = if kind == ff::media::Type::Audio {
                crate::probe::audio_desc(unsafe { st.parameters().as_ptr() })
            } else {
                crate::probe::codec_name(st.parameters().id().into())
            };
            let mut label = match (lang_name.is_empty() || lang == "und", title.is_empty()) {
                (false, false) if title.to_lowercase().contains(&lang_name.to_lowercase()) => title.clone(),
                (false, false) => format!("{lang_name} · {title}"),
                (false, true) => lang_name.clone(),
                (true, false) => title.clone(),
                (true, true) => format!("Track {}", st.index()),
            };
            if !desc.is_empty() {
                label = format!("{label}  ({desc})");
            }
            if kind == ff::media::Type::Audio {
                audio_tracks.push((st.index(), label, flags));
            } else {
                if flags.forced {
                    label.push_str(" · Forced");
                } else if flags.default {
                    label.push_str(" · Default");
                }
                sub_tracks.push((st.index(), label, flags));
            }
        }
        let preferred_audio = crate::prefs::Choice::select(profile.and_then(|p| p.audio.as_ref()), &audio_tracks, languages.audio).or(default_audio);
        let mut apipe = None;
        let mut audio_d = String::new();
        if audio_sink.is_some() {
            for i in preferred_audio.into_iter().chain(default_audio.filter(|i| Some(*i) != preferred_audio)) {
                let Some(st) = input.stream(i) else { continue };
                match AudioPipe::new(&st) {
                    Ok(pipe) => {
                        apipe = Some((i, pipe));
                        audio_d = crate::probe::audio_desc(unsafe { st.parameters().as_ptr() });
                        break;
                    }
                    Err(e) => log::warn!("audio track {i}: {e:#}"),
                }
            }
        }
        let has_audio = apipe.is_some();
        clock.set_speed(speed);
        clock.reset(has_audio);
        let audio_index = apipe.as_ref().map(|(i, _)| *i);
        let subs: Subs = Default::default();
        let sub = crate::prefs::Choice::select(profile.and_then(|p| p.subtitles.as_ref()), &sub_tracks, languages.subtitles).and_then(|i| {
            let st = input.stream(i)?;
            match SubDecoder::new(st.parameters(), st.time_base()) {
                Ok(decoder) => Some((i, decoder)),
                Err(e) => {
                    log::warn!("subtitle track {i}: {e:#}");
                    None
                }
            }
        });
        let sub_index = sub.as_ref().map(|(i, _)| *i);
        if let Some((_, label, _)) = sub_tracks.iter().find(|t| Some(t.0) == sub_index) {
            subs.lock().unwrap().label = label.clone();
        }

        let initial_seek = initial_seek(start, resume, duration, fps, seekable);
        let info = MediaInfo { geometry, width, height, fps, duration, seekable, initial_seek, has_audio, codec, hdr, audio: audio_d, chapters, audio_tracks, audio_index, sub_tracks, sub_index, default_audio };
        let status = Arc::new(Mutex::new(Status::default()));
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            interpolate: AtomicBool::new(interpolate),
            enhance: AtomicBool::new(enhance),
            out_size: AtomicU64::new(0),
            graph_gen: AtomicU64::new(0),
            settings: Mutex::new(settings.clone()),
            settings_gen: AtomicU64::new(0),
            speed: AtomicU64::new(speed.to_bits()),
            network,
            stop: AtomicBool::new(false),
            still: AtomicU64::new(NO_STILL),
            source_times: Mutex::default(),
            status: status.clone(),
        });

        let (frame_tx, frames) = bounded::<VideoFrame>(6);
        let (still_tx, stills) = bounded::<VideoFrame>(2);
        // Compressed packets are small: ~20 s of video at 25 fps.
        let (vpkt_tx, vpkt_rx) = bounded::<VMsg>(512);
        // Control messages must not be discarded during a drag. The demuxer
        // folds adjacent seeks; packet and frame queues remain bounded.
        let (cmd, cmd_rx) = crossbeam_channel::unbounded();
        let (reply, replies) = crossbeam_channel::unbounded();
        // Submit resume/chapter seeks before demux starts. Otherwise the
        // decoder can build a graph for frame zero only to discard it.
        if let Some(t) = initial_seek {
            cmd.send(Cmd::Seek(t))?;
        }

        let video = VideoWorker {
            clock: clock.clone(),
            rx: vpkt_rx.clone(),
            frame_tx,
            still_tx,
            shared: shared.clone(),
            dec: vdec,
            tb: vtb,
            hw,
            graph: None,
            filter_preroll: false,
            enhance: None,
            interpolate,
            synth: VecDeque::new(),
            still: None,
            still_n: 0,
            gen: 0,
            sgen: 0,
            applied: settings,
            pl: Pl::None,
            fruc: None,
            rife: previous,
            no_rife: std::env::var("MOTIO_INTERP").is_ok_and(|v| v.eq_ignore_ascii_case("fruc")),
            src_fps: fps,
            epoch: 0,
            skip_until: f64::NEG_INFINITY,
            need_key: false,
            dropped_for_key: 0,
            planes: Nv12Pool::default(),
            prof: Prof::default(),
        };
        let demux = Demuxer {
            input,
            seekable,
            vidx,
            apipe,
            audio: audio_sink,
            vpkt_tx,
            vpkt_rx,
            cmd_rx,
            reply,
            shared: shared.clone(),
            clock,
            sub,
            subs: subs.clone(),
        };

        let (return_rife, rife) = bounded(1);
        let threads = vec![
            std::thread::Builder::new().name("motio-video".into()).spawn(move || {
                let mut v = video;
                if let Err(e) = v.run() {
                    log::error!("video thread: {e:#}");
                    v.shared.status.lock().unwrap().playback_error = Some("Video decoding failed".into());
                } else if let Some(mut network) = v.rife.take() {
                    network.discard_history();
                    let _ = return_rife.try_send(network);
                }
            })?,
            std::thread::Builder::new().name("motio-demux".into()).spawn(move || {
                let mut d = demux;
                if let Err(e) = d.run() {
                    log::error!("demux thread: {e:#}");
                    if !d.shared.stop.load(Ordering::Acquire) {
                        d.shared.status.lock().unwrap().playback_error = Some(format!("Playback stopped: {e}"));
                    }
                }
            })?,
        ];

        let resources = Some(Resources { device, rife });
        Ok(Self { resources, info, subs, frames, stills, status, cmd, replies, pending: usize::from(initial_seek.is_some()), shared, threads })
    }

    pub fn send(&mut self, c: Cmd) -> bool {
        if self.cmd.send(c).is_err() {
            return false;
        }
        self.pending += 1;
        true
    }

    pub fn pending(&self) -> bool {
        self.pending != 0
    }

    pub fn interpolation_enabled(&self) -> bool {
        self.shared.interpolate.load(Ordering::Acquire)
    }

    pub fn try_reply(&mut self) -> Option<Reply> {
        match self.replies.try_recv() {
            Ok(r) => {
                self.pending -= r.count;
                Some(r)
            }
            Err(crossbeam_channel::TryRecvError::Disconnected) if self.pending() => {
                self.pending = 0;
                Some(Reply {
                    cmd: Cmd::Stop,
                    epoch: self.shared.epoch.load(Ordering::Acquire),
                    error: Some("Decoder stopped".into()),
                    count: 0,
                })
            }
            Err(_) => None,
        }
    }

    /// Asks for the decoded picture nearest to time `t`, processed like the
    /// frames in [`Media::frames`]; it arrives in [`Media::stills`]. For a
    /// paused player showing an interpolated ([`VideoFrame::synthetic`])
    /// frame: only pictures of the last quarter second or so are still
    /// around. A newer request replaces an unanswered one.
    pub fn request_still(&self, t: f64) {
        self.shared.still.store(t.to_bits(), Ordering::Release);
    }

    pub fn buffering(&self) -> bool {
        self.shared.network.as_ref().is_some_and(|io| io.buffering())
    }

    pub fn adjacent_frame(&self, at: f64, forward: bool) -> f64 {
        let times = self.shared.source_times.lock().unwrap();
        adjacent_time(&times, at, forward, self.info.fps)
    }

    /// Turn the libplacebo enhancement chain on/off (rebuilds the filter graph).
    pub fn set_enhance(&self, on: bool) {
        if self.shared.enhance.swap(on, Ordering::AcqRel) != on {
            self.shared.graph_gen.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Size the video should be rendered at (the letterboxed area of the window).
    /// libplacebo scales to exactly this, so the presenter draws 1:1.
    /// New picture settings; colour/scaler changes apply live, others rebuild.
    pub fn set_settings(&self, s: &VideoSettings) {
        let mut cur = self.shared.settings.lock().unwrap();
        if *cur != *s {
            *cur = s.clone();
            self.shared.settings_gen.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub fn set_output_size(&self, w: u32, h: u32) {
        let v = ((w as u64) << 32) | h as u64;
        if self.shared.out_size.swap(v, Ordering::AcqRel) != v {
            self.shared.graph_gen.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Drop for Media {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(io) = &self.shared.network {
            io.cancel();
        }
        let _ = self.cmd.send(Cmd::Stop);
        while self.frames.try_recv().is_ok() {}
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

// ---------------------------------------------------------------------------

struct HwDevice(*mut ffi::AVBufferRef);
unsafe impl Send for HwDevice {}
impl Drop for HwDevice {
    fn drop(&mut self) {
        unsafe { ffi::av_buffer_unref(&mut self.0) };
    }
}

fn create_vulkan_device() -> Option<HwDevice> {
    unsafe {
        let mut dev: *mut ffi::AVBufferRef = ptr::null_mut();
        let r = ffi::av_hwdevice_ctx_create(
            &mut dev,
            ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN,
            ptr::null(),
            ptr::null_mut(),
            0,
        );
        if r < 0 || dev.is_null() {
            log::warn!("Vulkan device unavailable ({r}); using software decode, no interpolation");
            None
        } else {
            Some(HwDevice(dev))
        }
    }
}

unsafe extern "C" fn pick_vulkan_format(
    _ctx: *mut ffi::AVCodecContext,
    fmts: *const ffi::AVPixelFormat,
) -> ffi::AVPixelFormat {
    let mut p = fmts;
    let mut first_sw = ffi::AVPixelFormat::AV_PIX_FMT_NONE;
    while *p != ffi::AVPixelFormat::AV_PIX_FMT_NONE {
        if *p == ffi::AVPixelFormat::AV_PIX_FMT_VULKAN {
            return *p;
        }
        let desc = ffi::av_pix_fmt_desc_get(*p);
        if first_sw == ffi::AVPixelFormat::AV_PIX_FMT_NONE
            && !desc.is_null()
            && ((*desc).flags & ffi::AV_PIX_FMT_FLAG_HWACCEL as u64) == 0
        {
            first_sw = *p;
        }
        p = p.add(1);
    }
    first_sw
}

// ------------------------------------------------------------------ demux

enum VMsg {
    Packet(ff::Packet),
    /// Start of a new segment after a seek (or interpolation toggle).
    Flush { epoch: u64, skip_until: f64 },
    Eof,
}

struct AudioPipe {
    dec: ff::decoder::Audio,
    tb: ff::Rational,
    /// abuffer → [atempo] → stereo f32 at the device rate. Built on the first
    /// frame after open/seek (it needs the decoded format).
    graph: Option<ff::filter::Graph>,
    /// Media time of the next sample out of the graph. Counting output
    /// samples (× speed) keeps the clock exact through atempo and resampling.
    next_pts: Option<f64>,
    /// Output blocked by a command. A successful seek or track replacement
    /// discards it along with the rest of this decoder's buffered audio.
    pending: Option<ff::frame::Audio>,
}

impl AudioPipe {
    fn new(st: &ff::format::stream::Stream) -> Result<Self> {
        let ctx = ff::codec::context::Context::from_parameters(st.parameters())?;
        Ok(Self { dec: ctx.decoder().audio()?, tb: st.time_base(), graph: None, next_pts: None, pending: None })
    }

    fn reset(&mut self) {
        self.dec.flush();
        self.graph = None;
        self.next_pts = None;
        self.pending = None;
    }
}

/// `atempo` handles 0.5–100 per instance; chain two for slower speeds.
fn atempo_chain(speed: f64) -> String {
    if (speed - 1.0).abs() < 1e-3 {
        return String::new();
    }
    if speed < 0.5 {
        let s = speed.sqrt();
        return format!("atempo={s:.6},atempo={s:.6},");
    }
    format!("atempo={speed:.6},")
}

fn audio_graph(f: &ff::frame::Audio, tb: ff::Rational, rate: u32, speed: f64) -> Result<ff::filter::Graph> {
    let (fmt, layout, mix) = unsafe {
        let p = f.as_ptr();
        let mut buf = [0i8; 128];
        let layout = if (*p).ch_layout.nb_channels > 0 {
            ffi::av_channel_layout_describe(&(*p).ch_layout, buf.as_mut_ptr() as *mut _, buf.len());
            std::ffi::CStr::from_ptr(buf.as_ptr() as *const _).to_string_lossy().into_owned()
        } else {
            "stereo".to_string()
        };
        let name = std::ffi::CStr::from_ptr(ffi::av_get_sample_fmt_name(std::mem::transmute::<i32, ffi::AVSampleFormat>((*p).format)))
            .to_string_lossy()
            .into_owned();
        // Keep a real dialogue channel separate through tempo and resampling.
        let has_fc = (*p).ch_layout.nb_channels >= 3
            && ffi::av_channel_layout_index_from_channel(&(*p).ch_layout, ffi::AVChannel::AV_CHAN_FRONT_CENTER) >= 0;
        (name, layout, if has_fc { "3.0" } else { "stereo" })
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
    // Reduce to stereo or L/R/C before changing speed and rate.
    let spec = format!(
        "aformat=sample_fmts=fltp:channel_layouts={mix},{}aresample={rate},aformat=sample_fmts=flt:channel_layouts={mix}:sample_rates={rate}",
        atempo_chain(speed)
    );
    g.output("in", 0)?.input("out", 0)?.parse(&spec)?;
    g.validate()?;
    Ok(g)
}

struct Demuxer {
    input: ff::format::context::Input,
    seekable: bool,
    vidx: usize,
    apipe: Option<(usize, AudioPipe)>,
    audio: Option<AudioSink>,
    vpkt_tx: Sender<VMsg>,
    /// Clone of the video queue's receiver, used to discard stale packets on seek.
    vpkt_rx: Receiver<VMsg>,
    cmd_rx: Receiver<Cmd>,
    reply: Sender<Reply>,
    shared: Arc<Shared>,
    clock: Arc<Clock>,
    /// Embedded subtitle track being decoded.
    sub: Option<(usize, SubDecoder)>,
    subs: Subs,
}

/// Combine only contiguous seeks; never reorder them relative to track
/// selection, playback speed or other operations.
fn coalesce_seeks(rx: &Receiver<Cmd>, mut cmd: Cmd, pending: &mut Option<Cmd>) -> (Cmd, usize) {
    let mut count = 1;
    if matches!(cmd, Cmd::Seek(_)) {
        while let Ok(next) = rx.try_recv() {
            if !matches!(next, Cmd::Seek(_)) {
                *pending = Some(next);
                break;
            }
            cmd = next;
            count += 1;
        }
    }
    (cmd, count)
}

#[test]
fn rapid_seeks_collapse_without_skipping_track_changes() {
    let (tx, rx) = crossbeam_channel::unbounded();
    for t in 1..=80 {
        tx.send(Cmd::Seek(t as f64)).unwrap();
    }
    tx.send(Cmd::SetAudioTrack(2)).unwrap();
    tx.send(Cmd::Seek(90.0)).unwrap();
    let mut pending = None;
    let (cmd, count) = coalesce_seeks(&rx, Cmd::Seek(0.0), &mut pending);
    assert_eq!(count, 81);
    assert!(matches!(cmd, Cmd::Seek(t) if t == 80.0));
    assert!(matches!(pending, Some(Cmd::SetAudioTrack(2))));
    assert!(matches!(rx.try_recv(), Ok(Cmd::Seek(t)) if t == 90.0));
}

impl Demuxer {
    /// Validate the new decoder and seek before replacing anything. Failed
    /// operations keep both the old stream and its queued frames playable.
    fn apply_command(&mut self, cmd: Cmd, skip_until: &mut f64, eof: &mut bool) -> Result<()> {
        if matches!(cmd, Cmd::SetSubTrack(None)) {
            self.sub = None;
            let mut store = self.subs.lock().unwrap();
            if !store.complete {
                store.clear();
            }
            return Ok(());
        }
        if !self.seekable && matches!(cmd, Cmd::Seek(_) | Cmd::SetSpeed(_)) {
            return Err(anyhow!("This input does not support seeking"));
        }
        let audio = if let Cmd::SetAudioTrack(i) = cmd {
            if self.audio.is_none() {
                return Err(anyhow!("No audio output device"));
            }
            let st = self.input.stream(i).context("Audio track unavailable")?;
            Some((i, AudioPipe::new(&st)?))
        } else {
            None
        };
        let sub = if let Cmd::SetSubTrack(Some(i)) = cmd {
            let st = self.input.stream(i).context("Subtitle track unavailable")?;
            Some((i, SubDecoder::new(st.parameters(), st.time_base())?))
        } else {
            None
        };
        let t = match cmd {
            Cmd::Seek(t) => t,
            _ => self.clock.now().unwrap_or(*skip_until),
        }.max(0.0);
        if self.seekable {
            let from = if self.sub.is_some() && sub.is_none() { self.subs.lock().unwrap().seek_from(t) } else { t };
            let ts = (from * ffi::AV_TIME_BASE as f64) as i64;
            self.seek_input(ts).context("Seek failed")?;
        }
        if let Some(a) = audio {
            self.apipe = Some(a);
        }
        if let Some(d) = sub {
            self.subs.lock().unwrap().clear();
            self.sub = Some(d);
        }
        match cmd {
            Cmd::SetSpeed(sp) => {
                self.shared.speed.store(sp.to_bits(), Ordering::Release);
                self.clock.set_speed(sp);
            }
            Cmd::SetInterpolation(on) => {
                self.shared.interpolate.store(on, Ordering::Release);
                if !self.seekable {
                    self.shared.graph_gen.fetch_add(1, Ordering::AcqRel);
                }
            }
            _ => {}
        }
        if !self.seekable {
            return Ok(());
        }

        let epoch = self.shared.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        while self.vpkt_rx.try_recv().is_ok() {}
        let _ = self.vpkt_tx.send(VMsg::Flush { epoch, skip_until: t });
        if let Some((_, a)) = self.apipe.as_mut() {
            a.reset();
        }
        if let Some((_, d)) = self.sub.as_mut() {
            d.flush();
            self.subs.lock().unwrap().discard_ahead(t);
        }
        if let Some((shared, _, _)) = &self.audio {
            shared.flush_and_wait();
        }
        self.clock.reset(self.apipe.is_some());
        *skip_until = t;
        *eof = false;
        let mut status = self.shared.status.lock().unwrap();
        status.eof = false;
        status.video_eof = false;
        Ok(())
    }

    fn seek_input(&mut self, ts: i64) -> Result<(), ff::Error> {
        match &self.shared.network {
            Some(io) => io.run(|| self.input.seek(ts, ..ts)),
            None => self.input.seek(ts, ..ts),
        }
    }

    fn read_packet(&mut self, packet: &mut ff::Packet) -> Result<(), ff::Error> {
        let Some(io) = &self.shared.network else { return packet.read(&mut self.input) };
        io.run(|| loop {
            match packet.read(&mut self.input) {
                Err(ff::Error::Other { errno: ff::error::EAGAIN }) if !io.interrupted() => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                result => return result,
            }
        })
    }

    fn run(&mut self) -> Result<()> {
        let mut skip_until = f64::NEG_INFINITY;
        let mut eof = false;
        let mut pending: Option<Cmd> = None;
        let mut pending_video = None;

        loop {
            let cmd = pending.take().or_else(|| self.cmd_rx.try_recv().ok());
            if let Some(cmd) = cmd {
                if matches!(cmd, Cmd::Stop) || self.shared.stop.load(Ordering::Acquire) {
                    return Ok(());
                }
                let (cmd, count) = coalesce_seeks(&self.cmd_rx, cmd, &mut pending);
                let before = self.shared.epoch.load(Ordering::Acquire);
                let error = self.apply_command(cmd, &mut skip_until, &mut eof).err().map(|e| format!("{e:#}"));
                let epoch = self.shared.epoch.load(Ordering::Acquire);
                if epoch != before {
                    pending_video = None;
                }
                let _ = self.reply.send(Reply { cmd, count, epoch, error });
                continue;
            }

            // Commands that leave this epoch intact must not drop a reference
            // picture or skip audio. Finish the blocked write before reading on.
            if self.apipe.as_ref().is_some_and(|(_, a)| a.pending.is_some()) {
                let (i, mut a) = self.apipe.take().unwrap();
                self.drain_audio(&mut a, skip_until, matches!(pending_video, Some(VMsg::Eof)));
                self.apipe = Some((i, a));
                continue;
            }
            if let Some(msg) = pending_video.take() {
                let last = matches!(msg, VMsg::Eof);
                pending_video = self.send_video(msg);
                if last && pending_video.is_none() {
                    eof = true;
                    self.shared.status.lock().unwrap().eof = true;
                }
                continue;
            }

            if eof {
                match self.cmd_rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(c) => pending = Some(c),
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    Err(RecvTimeoutError::Timeout) => {}
                }
                continue;
            }

            let mut packet = ff::Packet::empty();
            match self.read_packet(&mut packet) {
                Ok(()) => {}
                Err(_) if self.shared.stop.load(Ordering::Acquire) => return Ok(()),
                Err(ff::Error::Eof) => {
                    if let Some((aidx, mut a)) = self.apipe.take() {
                        let _ = a.dec.send_eof();
                        self.drain_audio(&mut a, skip_until, true);
                        self.apipe = Some((aidx, a));
                    }
                    pending_video = Some(VMsg::Eof);
                    continue;
                }
                Err(e) => return Err(e.into()),
            }

            if packet.stream() == self.vidx {
                pending_video = self.send_video(VMsg::Packet(packet));
            } else if self.sub.as_ref().is_some_and(|(i, _)| *i == packet.stream()) {
                // A successful sync owns the full timeline, including after seeks.
                if self.subs.lock().unwrap().complete {
                    self.sub = None;
                    continue;
                }
                if let Some(ev) = self.sub.as_mut().unwrap().1.decode(&packet) {
                    let bitmap = !ev.images.is_empty();
                    let mut store = self.subs.lock().unwrap();
                    store.push(ev);
                    if bitmap {
                        store.trim_bitmaps(self.clock.now().unwrap_or(skip_until), 64 * 1024 * 1024);
                    }
                }
            } else if let Some((aidx, mut a)) = self.apipe.take() {
                if packet.stream() == aidx && a.dec.send_packet(&packet).is_ok() {
                    self.drain_audio(&mut a, skip_until, false);
                }
                self.apipe = Some((aidx, a));
            }
        }
    }

    /// Blocks while the packet queue is full, but gives way to commands.
    fn send_video(&self, mut msg: VMsg) -> Option<VMsg> {
        loop {
            match self.vpkt_tx.try_send(msg) {
                Ok(()) | Err(TrySendError::Disconnected(_)) => return None,
                Err(TrySendError::Full(m)) => {
                    if !self.cmd_rx.is_empty() || self.shared.stop.load(Ordering::Acquire) {
                        return Some(m);
                    }
                    // A trailing video-only span can exceed the packet queue.
                    // Let its pictures advance if the audio ring is empty.
                    self.clock.finish_audio();
                    msg = m;
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    fn drain_audio(&mut self, ap: &mut AudioPipe, skip_until: f64, flush: bool) {
        let Some((shared, producer, rate)) = self.audio.clone() else { return };
        let speed = f64::from_bits(self.shared.speed.load(Ordering::Acquire));
        let mut frame = ff::frame::Audio::empty();
        let mut retry = ap.pending.is_some();
        let mut out = ap.pending.take().unwrap_or_else(ff::frame::Audio::empty);
        loop {
            let end = !retry && ap.dec.receive_frame(&mut frame).is_err();
            if end && (!flush || ap.graph.is_none()) {
                return;
            }
            if ap.graph.is_none() {
                match audio_graph(&frame, ap.tb, rate, speed) {
                    Ok(g) => ap.graph = Some(g),
                    Err(e) => {
                        log::error!("audio filter graph: {e:#}");
                        return;
                    }
                }
            }
            if ap.next_pts.is_none() {
                if end {
                    return;
                }
                let Some(p) = frame.pts() else { continue };
                ap.next_pts = Some(p as f64 * f64::from(ap.tb));
            }
            let g = ap.graph.as_mut().unwrap();
            if end {
                let _ = g.get("in").unwrap().source().flush();
            } else if !retry && g.get("in").unwrap().source().add(&frame).is_err() {
                continue;
            }
            while retry || g.get("out").unwrap().sink().frame(&mut out).is_ok() {
                retry = false;
                let n = out.samples();
                let channels = out.channels() as usize;
                let pts = ap.next_pts.unwrap_or(0.0);
                ap.next_pts = Some(pts + n as f64 * speed / rate as f64);
                let skip = ((skip_until - pts) * rate as f64 / speed).ceil() as usize;
                if skip >= n {
                    continue;
                }
                let samples: &[f32] = bytemuck::cast_slice(&out.data(0)[..n * channels * 4]);
                let start = pts + skip as f64 * speed / rate as f64;
                if !self.push_audio(&shared, &producer, &samples[skip * channels..], start, channels) {
                    ap.next_pts = Some(pts);
                    ap.pending = Some(out);
                    return;
                }
                self.clock.resume_audio();
            }
            if end {
                return;
            }
        }
    }

    /// Returns false if interrupted by a command.
    fn push_audio(
        &self,
        shared: &AudioShared,
        producer: &Mutex<rtrb::Producer<[f32; 3]>>,
        samples: &[f32],
        pts: f64,
        channels: usize,
    ) -> bool {
        let frames = samples.len() / channels;
        let mut prod = producer.lock().unwrap();
        loop {
            if prod.slots() >= frames {
                shared.mark(pts);
                if let Ok(mut chunk) = prod.write_chunk_uninit(frames) {
                    let (a, b) = chunk.as_mut_slices();
                    for (dst, input) in a.iter_mut().chain(b).zip(samples.chunks_exact(channels)) {
                        dst.write(crate::dsp::mix_frame(input));
                    }
                    unsafe { chunk.commit_all() };
                }
                shared.pushed.fetch_add(frames as u64, Ordering::AcqRel);
                return true;
            }
            if !self.cmd_rx.is_empty() || self.shared.stop.load(Ordering::Acquire) {
                return false;
            }
            // A seek beyond the last picture can leave more than a full ring
            // of audio. Waiting for video here would prevent reaching EOF.
            if self.vpkt_rx.is_empty() {
                shared.video_ready();
            }
            drop(prod);
            std::thread::sleep(Duration::from_millis(5));
            prod = producer.lock().unwrap();
        }
    }
}

// ------------------------------------------------------------------ video

/// Per-stage timing of the video thread, logged every 2 s at debug level
/// (`RUST_LOG=motio::prof=debug`).
#[derive(Default)]
struct Prof {
    since: Option<std::time::Instant>,
    dec: Duration,
    filt: Duration,
    copy: Duration,
    wait: Duration,
    /// Interpolation guard: source thumbnails (GPU + download) and motion search.
    guard: Duration,
    rife: Duration,
    frames: u32,
}

impl Prof {
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let since = *self.since.get_or_insert(now);
        let dt = now - since;
        if dt >= Duration::from_secs(2) {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0 / dt.as_secs_f64();
            log::debug!(
                target: "motio::prof",
                "out {:.0} fps | per second: decode {:.0} ms, filter+download {:.0} ms, copy {:.0} ms, queue wait {:.0} ms, guard {:.1} ms, RIFE {:.1} ms",
                self.frames as f64 / dt.as_secs_f64(), ms(self.dec), ms(self.filt), ms(self.copy), ms(self.wait), ms(self.guard), ms(self.rife)
            );
            *self = Prof { since: Some(now), ..Default::default() };
        }
    }
}

struct VideoWorker {
    clock: Arc<Clock>,
    rx: Receiver<VMsg>,
    frame_tx: Sender<VideoFrame>,
    still_tx: Sender<VideoFrame>,
    shared: Arc<Shared>,
    dec: ff::decoder::Video,
    tb: ff::Rational,
    hw: Option<HwDevice>,
    /// Output graph: [libplacebo] → download → NV12, with its output time base.
    /// `None` = rebuild everything (incl. `fruc`) on the next picture.
    graph: Option<(ff::filter::Graph, ff::Rational)>,
    /// Deinterlacing and HDR peak detection may use preceding pictures.
    filter_preroll: bool,
    /// libplacebo output size `graph` was built with (None = enhancement off).
    enhance: Option<(u32, u32)>,
    /// Requested state, even when the GPU fell back to source frames.
    interpolate: bool,
    /// Interpolation stage in front of `graph`, when interpolating.
    fruc: Option<Fruc>,
    /// Interpolation stage behind `graph` (RIFE), used instead of `fruc`.
    rife: Option<Rife>,
    /// RIFE could not be set up: use `fruc` from now on.
    no_rife: bool,
    /// Times of the interpolated frames inside `graph`, oldest first.
    synth: VecDeque<f64>,
    /// A second output graph, fed with source pictures, for
    /// [`Media::request_still`]; built on first use, dropped with `graph`.
    still: Option<ff::filter::Graph>,
    /// Counts the frames fed to `still` (their timestamps).
    still_n: i64,
    /// graph_gen the current graph was built for.
    gen: u64,
    /// settings_gen last applied, and the settings the graph currently runs with.
    sgen: u64,
    applied: VideoSettings,
    pl: Pl,
    src_fps: f64,
    epoch: u64,
    skip_until: f64,
    /// After a seek: drop pictures until a keyframe. HEVC open GOPs (UHD
    /// Blu-ray) otherwise hand out frames built from missing references,
    /// which show as smeared blocks and poison the interpolator.
    need_key: bool,
    /// Pictures dropped while waiting for that keyframe.
    dropped_for_key: u32,
    planes: Nv12Pool,
    prof: Prof,
}

impl VideoWorker {
    fn stale(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire) || self.shared.epoch.load(Ordering::Acquire) != self.epoch
    }

    fn run(&mut self) -> Result<()> {
        loop {
            self.serve_still();
            let msg = match self.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(m) => m,
                Err(RecvTimeoutError::Timeout) => {
                    if self.shared.stop.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            };
            match msg {
                VMsg::Flush { epoch, skip_until } => {
                    {
                        let mut times = self.shared.source_times.lock().unwrap();
                        if times.back().is_some_and(|&last| last < skip_until) {
                            times.clear();
                        }
                    }
                    self.dec.flush();
                    self.graph = None; // rebuilt on the next frame (picks up interpolation on/off)
                    self.fruc = None; // also lets go of the pictures it holds
                    // Keep the network for the next graph. No output from
                    // before the seek may leak through on an immediate EOF.
                    if let Some(rife) = &mut self.rife {
                        rife.discard_history();
                    }
                    self.still = None;
                    self.epoch = epoch;
                    self.skip_until = skip_until;
                    self.need_key = true;
                    self.dropped_for_key = 0;
                }
                VMsg::Packet(p) => {
                    let t0 = std::time::Instant::now();
                    let ok = self.dec.send_packet(&p).is_ok();
                    self.prof.dec += t0.elapsed();
                    if ok {
                        self.drain(false)?;
                    }
                }
                VMsg::Eof => {
                    let _ = self.dec.send_eof();
                    self.drain(true)?;
                    let mut status = self.shared.status.lock().unwrap();
                    if !self.stale() {
                        status.video_eof = true;
                    }
                }
            }
        }
    }

    fn speed(&self) -> f64 {
        f64::from_bits(self.shared.speed.load(Ordering::Acquire))
    }

    /// Interpolate when the target beats the source. Slow motion interpolates
    /// to target ÷ speed (so 0.5× still shows 60 fps on screen); faster than
    /// 1× never does (it would cost 2–4× the GPU work for no gain).
    fn wants_interp(&self) -> bool {
        let sp = self.speed();
        self.interpolate && sp <= 1.001 && media_fps(self.applied.target.fps, sp) > self.src_fps + 1.0
    }

    /// Picks up a settings change: libplacebo options are sent to the running
    /// graph (instant, no glitch); anything else rebuilds it.
    fn apply_settings(&mut self) {
        let sg = self.shared.settings_gen.load(Ordering::Acquire);
        if sg == self.sgen {
            return;
        }
        self.sgen = sg;
        let new = self.shared.settings.lock().unwrap().clone();
        if new == self.applied {
            return;
        }
        self.still = None; // rebuilt with the new settings when next needed
        // the sharpening shader is loaded when libplacebo is created: rebuild
        let structural = new.deinterlace != self.applied.deinterlace || new.target != self.applied.target || new.quality != self.applied.quality || new.sharpen != self.applied.sharpen;
        // CPU colour filters are built into the graph. Returning a plain
        // SDR graph to neutral must also restore the original NV12 bypass.
        let live = match (&mut self.graph, self.pl) {
            (Some(_), Pl::None) => self.applied.color_neutral() && new.color_neutral(),
            (Some(_), Pl::Plain) => !new.color_neutral() || self.applied.color_neutral(),
            (Some(_), _) => true,
            (None, _) => false,
        };
        if structural || !live {
            self.graph = None;
            return;
        }
        if let (Some((graph, _)), true) = (self.graph.as_mut(), self.pl != Pl::None) {
            let old: std::collections::HashMap<_, _> = self.applied.pl_options(self.pl == Pl::Full).into_iter().collect();
            for (k, v) in new.pl_options(self.pl == Pl::Full) {
                if old.get(k) == Some(&v) {
                    continue;
                }
                if let Err(e) = update_picture_filter(graph, k, &v) {
                    log::warn!("libplacebo {k}={v}: {e:#}; rebuilding");
                    self.graph = None;
                    return;
                }
            }
        }
        self.applied = new;
    }

    fn drain(&mut self, flush_graph: bool) -> Result<()> {
        let mut frame = ff::frame::Video::empty();
        loop {
            let t0 = std::time::Instant::now();
            let got = self.dec.receive_frame(&mut frame).is_ok();
            self.prof.dec += t0.elapsed();
            if !got {
                break;
            }
            if self.stale() {
                return Ok(());
            }
            let flags = unsafe { (*frame.as_ptr()).flags };
            if self.need_key {
                // give up waiting after ~10 s of pictures (intra-refresh streams have no keyframes)
                if flags & ffi::AV_FRAME_FLAG_KEY == 0 && self.dropped_for_key < 240 {
                    self.dropped_for_key += 1;
                    continue;
                }
                if self.dropped_for_key > 0 {
                    log::debug!("dropped {} pictures before the keyframe", self.dropped_for_key);
                }
                self.need_key = false;
            }
            if flags & ffi::AV_FRAME_FLAG_CORRUPT != 0 {
                continue;
            }
            if let Some(pts) = frame.pts() {
                let t = pts as f64 * f64::from(self.tb);
                let mut times = self.shared.source_times.lock().unwrap();
                if times.back().is_some_and(|&last| last >= t) {
                    // Re-decoding from a key frame. Preserve the preceding timestamps.
                    let cut = times.partition_point(|&prev| prev < t);
                    times.truncate(cut);
                }
                if times.len() == 256 {
                    times.pop_front();
                }
                times.push_back(t);
            }
            let gen = self.shared.graph_gen.load(Ordering::Acquire);
            let enhance = if self.shared.enhance.load(Ordering::Acquire) && self.hw.is_some() {
                let v = self.shared.out_size.load(Ordering::Acquire);
                let (w, h) = ((v >> 32) as u32, v as u32);
                Some(if w > 0 && h > 0 { (w, h) } else { (frame.width(), frame.height()) })
            } else {
                None
            };
            if gen != self.gen {
                // The first resize often confirms the size already in use.
                let interpolate = self.shared.interpolate.load(Ordering::Acquire);
                if self.enhance != enhance || self.interpolate != interpolate {
                    self.graph = None;
                }
                self.gen = gen;
            }
            self.apply_settings();
            if self.graph.is_none() {
                self.fruc = None;
                self.still = None;
                self.synth.clear();
                self.applied = self.shared.settings.lock().unwrap().clone();
                self.interpolate = self.shared.interpolate.load(Ordering::Acquire);
                let interp = self.wants_interp() && self.hw.is_some();
                // If a GPU stage can't be set up on this machine/file, degrade
                // independently so a failed interpolator can retain enhancement.
                let attempts = [(interp, enhance), (interp, None), (false, enhance), (false, None)];
                let mut built = None;
                for (i, (interp, enhance)) in attempts.into_iter().enumerate() {
                    if attempts[..i].contains(&(interp, enhance)) {
                        continue;
                    }
                    let built_now = self.build(&frame, interp, enhance);
                    match built_now {
                        Ok(b) => {
                            built = Some((b, interp, enhance));
                            break;
                        }
                        Err(e) => log::warn!("{e:#}; falling back"),
                    }
                }
                let ((g, fruc, rife, pl), interp, enhance) = built.ok_or_else(|| anyhow!("no usable filter graph"))?;
                self.graph = Some(g);
                self.filter_preroll = self.applied.deinterlace.unwrap_or(frame.is_interlaced()) || is_hdr(&frame);
                self.enhance = enhance;
                self.fruc = fruc;
                self.rife = rife;
                self.pl = pl;
                let hw = unsafe { (*frame.as_ptr()).format == ffi::AVPixelFormat::AV_PIX_FMT_VULKAN as i32 };
                let mut s = self.shared.status.lock().unwrap();
                s.hw_decode = hw;
                s.tone_mapper = is_hdr(&frame).then_some(if pl == Pl::None { "CPU" } else { "libplacebo" });
                s.interpolating = interp;
                s.engine = match (interp, self.rife.is_some()) {
                    (false, _) => "",
                    (true, true) => "RIFE",
                    (true, false) => "NVIDIA Optical Flow",
                };
                s.rife_width = self.rife.as_ref().map_or(0, Rife::width);
                s.motion_reason = if interp || !self.interpolate {
                    ""
                } else if self.speed() > 1.001 {
                    "Original frames at faster playback"
                } else if !self.wants_interp() {
                    "Source already runs at the target rate"
                } else if self.hw.is_none() {
                    "Vulkan unavailable"
                } else {
                    "Interpolation unavailable"
                };
                s.out_fps = if interp { self.applied.target.fps } else { self.src_fps * self.speed() };
                s.enhanced = enhance;
            }
            if let Some(fruc) = self.fruc.as_mut() {
                let t0 = std::time::Instant::now();
                fruc.push(&frame)?;
                self.prof.guard += t0.elapsed();
                self.feed_fruc()?;
            } else {
                // Seek preroll is needed by the decoder but progressive frames
                // before the target would only be scaled, downloaded and thrown
                // away in pull(). Keep feeding temporal filters their neighbours.
                if !self.filter_preroll
                    && frame.pts().is_some_and(|pts| pts as f64 * f64::from(self.tb) + 0.001 < self.skip_until)
                {
                    continue;
                }
                let (graph, _) = self.graph.as_mut().unwrap();
                graph.get("in").unwrap().source().add(&frame)?;
                self.pull();
            }
        }
        if flush_graph {
            if let Some(fruc) = self.fruc.as_mut() {
                fruc.flush()?;
                self.feed_fruc()?;
            }
            if let Some((graph, _)) = self.graph.as_mut() {
                let _ = graph.get("in").unwrap().source().flush();
            }
            self.pull();
            for vf in self.rife.as_mut().map(Rife::flush).unwrap_or_default() {
                if !self.send(vf) {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Builds the pipeline for `first`: the interpolation stage (if `interp`)
    /// and the output graph behind it.
    fn build(
        &mut self,
        first: &ff::frame::Video,
        interp: bool,
        enhance: Option<(u32, u32)>,
    ) -> Result<((ff::filter::Graph, ff::Rational), Option<Fruc>, Option<Rife>, Pl)> {
        // RIFE works on the output pictures; the optical-flow interpolator
        // (in front of the graph) is what is left when RIFE can't be had.
        let mut rife = None;
        if interp && !self.no_rife {
            let (w, h) = enhance.unwrap_or((first.width(), first.height()));
            match Rife::new(w, h, self.applied.target.fps, self.speed(), self.applied.quality, self.rife.take()) {
                Ok(r) => rife = Some(r),
                Err(e) => {
                    log::warn!("RIFE unavailable ({e:#}); interpolating with optical flow");
                    self.no_rife = true;
                }
            }
        }
        let opts = GraphOpts { settings: &self.applied, enhance };
        let hw = self.hw.as_ref();
        // FRUC's guard can replace a processed frame with its interlaced
        // original. Prefer regular deinterlacing when RIFE isn't available.
        if interp && rife.is_none() && self.applied.deinterlace.unwrap_or(first.is_interlaced()) {
            return Err(anyhow!("optical flow unavailable on interlaced video"));
        }
        let mut fruc = if interp && rife.is_none() { Some(Fruc::new(first, self.tb, hw, &self.applied, self.speed())?) } else { None };
        let input = match &mut fruc {
            Some(f) => f.output(),
            None => InParams::of_frame(first, self.tb),
        };
        let (g, tb, pl) = build_graph(first, &input, hw, &opts)?;
        Ok(((g, tb), fruc, rife, pl))
    }

    /// Moves everything the interpolator has ready into the output graph.
    fn feed_fruc(&mut self) -> Result<()> {
        loop {
            let t0 = std::time::Instant::now();
            let Some(fruc) = self.fruc.as_mut() else { return Ok(()) };
            let (next, tb) = (fruc.next(), fruc.time_base());
            self.prof.filt += t0.elapsed();
            let Some(f) = next else { return Ok(()) };
            if self.stale() {
                return Ok(());
            }
            let Some((graph, _)) = self.graph.as_mut() else { return Ok(()) };
            graph.get("in").unwrap().source().add(&f.frame)?;
            if let (true, Some(pts)) = (f.synthetic, f.frame.pts()) {
                self.synth.push_back(pts as f64 * f64::from(tb));
            }
            self.pull();
        }
    }

    fn pull(&mut self) {
        let Some(out_tb) = self.graph.as_ref().map(|g| g.1) else { return };
        let mut out = ff::frame::Video::empty();
        loop {
            let t0 = std::time::Instant::now();
            let got = self.graph.as_mut().is_some_and(|(graph, _)| graph.get("out").unwrap().sink().frame(&mut out).is_ok());
            self.prof.filt += t0.elapsed();
            if !got {
                break;
            }
            let pts = out.pts().unwrap_or(0) as f64 * f64::from(out_tb);
            // frames come out in the order they went in
            while self.synth.front().is_some_and(|&t| t < pts - 5e-4) {
                self.synth.pop_front();
            }
            let synthetic = self.synth.front().is_some_and(|&t| t <= pts + 5e-4);
            if pts + 0.001 < self.skip_until {
                continue;
            }
            let t0 = std::time::Instant::now();
            let vf = to_nv12(&out, self.epoch, pts, synthetic, &mut self.planes);
            self.prof.copy += t0.elapsed();
            let frames = match self.rife.as_mut() {
                Some(rife) => {
                    let t0 = std::time::Instant::now();
                    let frames = rife.push(vf, &self.clock);
                    self.prof.rife += t0.elapsed();
                    let mut status = self.shared.status.lock().unwrap();
                    status.held += std::mem::take(&mut rife.held);
                    status.skipped += std::mem::take(&mut rife.skipped);
                    status.rife_width = rife.width();
                    status.interpolating = rife.fallback.is_none();
                    status.engine = if status.interpolating { "RIFE" } else { "" };
                    status.motion_reason = rife.fallback.unwrap_or("");
                    status.out_fps = if status.interpolating { self.applied.target.fps } else { self.src_fps * self.speed() };
                    frames
                }
                None => vec![vf],
            };
            for vf in frames {
                if !self.send(vf) {
                    return;
                }
            }
        }
    }

    /// Hands a frame to the presenter, waiting for room in its queue. False =
    /// stop: a seek made the frame stale, or the player is closing.
    fn send(&mut self, mut vf: VideoFrame) -> bool {
        {
            let mut status = self.shared.status.lock().unwrap();
            if vf.synthetic {
                status.synthetic += 1;
            } else {
                status.source += 1;
            }
        }
        self.prof.frames += 1;
        self.prof.report();
        let t0 = std::time::Instant::now();
        loop {
            match self.frame_tx.send_timeout(vf, Duration::from_millis(20)) {
                Ok(()) => break,
                Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => return false,
                Err(crossbeam_channel::SendTimeoutError::Timeout(v)) => {
                    if self.shared.stop.load(Ordering::Acquire) || self.shared.epoch.load(Ordering::Acquire) != self.epoch {
                        return false;
                    }
                    vf = v;
                    // the queue is full while paused: the time to be asked for a still
                    self.serve_still();
                }
            }
        }
        self.prof.wait += t0.elapsed();
        true
    }

    /// Answers [`Media::request_still`]: the source picture nearest the
    /// requested time, run through an output graph of its own.
    fn serve_still(&mut self) {
        let bits = self.shared.still.swap(NO_STILL, Ordering::AcqRel);
        if bits == NO_STILL || self.stale() {
            return;
        }
        let t = f64::from_bits(bits);
        let Some((at, src)) = self.fruc.as_ref().and_then(|f| f.source_near(t)) else {
            log::debug!("still: no source picture kept near {t:.3}");
            return;
        };
        let t0 = std::time::Instant::now();
        match self.render_still(src) {
            Ok(Some(out)) => {
                log::debug!("still: picture {at:.3} for {t:.3} in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                let _ = self.still_tx.try_send(to_nv12(&out, self.epoch, at, false, &mut self.planes));
            }
            Ok(None) => log::debug!("still: the output graph gave no picture"),
            Err(e) => {
                log::warn!("still: {e:#}");
                self.still = None;
            }
        }
    }

    fn render_still(&mut self, mut src: ff::frame::Video) -> Result<Option<ff::frame::Video>> {
        if self.still.is_none() {
            let opts = GraphOpts { settings: &self.applied, enhance: self.enhance };
            let (g, _, _) = build_graph(&src, &InParams::of_frame(&src, self.tb), self.hw.as_ref(), &opts)?;
            self.still = Some(g);
        }
        let g = self.still.as_mut().unwrap();
        let (mut out, mut got) = (ff::frame::Video::empty(), false);
        // libplacebo may hold a frame back until it has seen the next one, so
        // the picture goes in twice (timestamps must keep rising across
        // requests); whatever comes out last is this picture.
        for _ in 0..2 {
            self.still_n += 1;
            src.set_pts(Some(self.still_n * 1000));
            g.get("in").unwrap().source().add(&src)?;
            let mut f = ff::frame::Video::empty();
            while g.get("out").unwrap().sink().frame(&mut f).is_ok() {
                std::mem::swap(&mut out, &mut f);
                got = true;
            }
        }
        Ok(got.then_some(out))
    }
}

struct GraphOpts<'a> {
    settings: &'a VideoSettings,
    /// libplacebo output size; None = enhancement off.
    enhance: Option<(u32, u32)>,
}

/// Output colour for everything libplacebo emits: BT.709 SDR, limited range,
/// NV12. HDR (PQ/HLG) input is tone-mapped to this automatically.
const PL_OUT: &str = "colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv:format=nv12";
const PICTURE_FILTER: &str = "libplacebo@picture";

/// Confirm numeric changes on the actual output filter before marking the
/// settings applied. A missing or unsupported option triggers a fresh graph.
fn update_picture_filter(graph: &mut ff::filter::Graph, key: &str, value: &str) -> Result<()> {
    let mut filter = graph.get(PICTURE_FILTER).context("picture filter unavailable")?;
    let (k, v) = (CString::new(key)?, CString::new(value)?);
    unsafe {
        let ctx = filter.as_mut_ptr();
        ff_check(ffi::avfilter_process_command(ctx, k.as_ptr(), v.as_ptr(), ptr::null_mut(), 0, 0))?;
        if let Ok(expected) = value.parse::<f64>() {
            let mut actual = 0.0;
            ff_check(ffi::av_opt_get_double(ctx.cast(), k.as_ptr(), ffi::AV_OPT_SEARCH_CHILDREN, &mut actual))?;
            if (actual - expected).abs() > 1e-5 {
                return Err(anyhow!("filter retained {actual}"));
            }
        }
    }
    Ok(())
}

/// "Enhancement off" for 10-bit / HDR sources: plain conversion + tone-map at
/// source size. (`hwdownload,format=nv12` can't convert p010 itself — FFmpeg
/// fails to auto-insert a converter after hwdownload.)
fn libplacebo_plain(s: &VideoSettings) -> String {
    format!("{PICTURE_FILTER}=upscaler=bilinear:downscaler=bilinear:deband=0:{}:{PL_OUT}", pl_opts(s, false))
}

fn pl_opts(s: &VideoSettings, scaling: bool) -> String {
    s.pl_options(scaling).into_iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(":")
}

/// libplacebo: high-quality scaling straight to the on-screen size, debanding,
/// and HDR→SDR tone-mapping (everything is output as BT.709 SDR, limited range).
fn libplacebo_spec(w: u32, h: u32, s: &VideoSettings) -> String {
    let sharpen = sharpen_shader(s.sharpen).map(|p| format!(":custom_shader_path={p}")).unwrap_or_default();
    format!("{PICTURE_FILTER}=w={w}:h={h}:{}{sharpen}:{PL_OUT}", pl_opts(s, true))
}

/// Contrast-adaptive sharpening, run by libplacebo on the scaled picture
/// (mpv user-shader format). Each pixel is pulled away from its four
/// neighbours; the pull shrinks where the neighbourhood already spans a wide
/// range, so fine texture gains detail while hard edges don't ring or halo.
const SHARPEN_HOOK: &str = r#"//!HOOK OUTPUT
//!BIND HOOKED
//!DESC Motio adaptive sharpen
#define AMOUNT %AMOUNT%
vec4 hook() {
    vec4 c = HOOKED_texOff(vec2(0.0, 0.0));
    vec3 n = HOOKED_texOff(vec2(0.0, -1.0)).rgb;
    vec3 s = HOOKED_texOff(vec2(0.0, 1.0)).rgb;
    vec3 e = HOOKED_texOff(vec2(1.0, 0.0)).rgb;
    vec3 w = HOOKED_texOff(vec2(-1.0, 0.0)).rgb;
    vec3 mn = min(c.rgb, min(min(n, s), min(e, w)));
    vec3 mx = max(c.rgb, max(max(n, s), max(e, w)));
    // headroom to clipping relative to the local peak: small on hard edges
    vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
    vec3 wgt = -amp * AMOUNT;
    vec3 o = (c.rgb + wgt * (n + s + e + w)) / (1.0 + 4.0 * wgt);
    return vec4(clamp(o, 0.0, 1.0), c.a);
}
"#;

/// The shader for a strength (written once to the temp folder), as a path
/// escaped for an FFmpeg filter string.
fn sharpen_shader(level: u8) -> Option<String> {
    let amount = match level {
        // The gain on fine texture approaches 1 / (1 - 4 * amount).
        // Cap it at 2×, well away from the singularity at 0.25.
        1 => 0.05,
        2 => 0.09,
        3 => 0.125,
        _ => return None,
    };
    let path = std::env::temp_dir().join(format!("motio-sharpen-{level}.hook"));
    let src = SHARPEN_HOOK.replace("%AMOUNT%", &format!("{amount:.3}"));
    if std::fs::read_to_string(&path).ok().as_deref() != Some(src.as_str()) {
        if let Err(e) = std::fs::write(&path, &src) {
            log::warn!("sharpening unavailable: {e}");
            return None;
        }
    }
    // forward slashes; escape the drive colon twice (option value inside a filter string)
    Some(path.to_string_lossy().replace('\\', "/").replace(':', "\\\\:"))
}

/// What a graph's buffer source is fed: pixel format (for Vulkan frames also
/// their software format and frames context), size and time base.
struct InParams {
    fmt: i32,
    sw_fmt: i32,
    w: i32,
    h: i32,
    /// Borrowed from a frame or a buffersink; null for software frames.
    frames_ctx: *mut ffi::AVBufferRef,
    tb: ff::Rational,
}

impl InParams {
    fn of_frame(f: &ff::frame::Video, tb: ff::Rational) -> Self {
        unsafe {
            let raw = f.as_ptr();
            Self::new((*raw).format, (*raw).width, (*raw).height, (*raw).hw_frames_ctx, tb)
        }
    }

    /// What `g`'s "out" sink emits.
    fn of_sink(g: &mut ff::filter::Graph) -> Self {
        unsafe {
            let out = g.get("out").unwrap().as_ptr();
            Self::new(
                ffi::av_buffersink_get_format(out),
                ffi::av_buffersink_get_w(out),
                ffi::av_buffersink_get_h(out),
                ffi::av_buffersink_get_hw_frames_ctx(out),
                ffi::av_buffersink_get_time_base(out).into(),
            )
        }
    }

    unsafe fn new(fmt: i32, w: i32, h: i32, frames_ctx: *mut ffi::AVBufferRef, tb: ff::Rational) -> Self {
        let hw = fmt == ffi::AVPixelFormat::AV_PIX_FMT_VULKAN as i32 && !frames_ctx.is_null();
        let sw_fmt = if hw { (*((*frames_ctx).data as *const ffi::AVHWFramesContext)).sw_format as i32 } else { fmt };
        Self { fmt, sw_fmt, w, h, frames_ctx: if hw { frames_ctx } else { ptr::null_mut() }, tb }
    }

    fn is_hw(&self) -> bool {
        !self.frames_ctx.is_null()
    }
}

/// A graph with a buffer source "in" for `input` and a sink "out"; link the
/// filters between them with [`finish_graph`].
fn new_graph(input: &InParams) -> Result<ff::filter::Graph> {
    let InParams { fmt, sw_fmt, w, h, tb, .. } = *input;
    let mut g = ff::filter::Graph::new();
    let args = format!(
        // For HW frames, init with the software format; the real format and
        // hw_frames_ctx are set right after via av_buffersrc_parameters_set
        // (FFmpeg refuses a HW pix_fmt at init without a frames context).
        // SAR is already accounted for in Geometry::output_size and the viewport.
        "video_size={w}x{h}:pix_fmt={sw_fmt}:time_base={}/{}:pixel_aspect=1/1",
        tb.numerator(),
        tb.denominator().max(1)
    );
    g.add(&ff::filter::find("buffer").unwrap(), "in", &args)?;
    g.add(&ff::filter::find("buffersink").unwrap(), "out", "")?;

    if input.is_hw() {
        unsafe {
            let par = ffi::av_buffersrc_parameters_alloc();
            (*par).format = fmt;
            (*par).width = w;
            (*par).height = h;
            (*par).time_base = tb.into();
            (*par).hw_frames_ctx = input.frames_ctx;
            let r = ffi::av_buffersrc_parameters_set(g.get("in").unwrap().as_mut_ptr(), par);
            ffi::av_free(par as *mut _);
            if r < 0 {
                return Err(anyhow!("av_buffersrc_parameters_set failed: {r}"));
            }
        }
    }
    Ok(g)
}

/// Links `spec` between "in" and "out", checks the graph and returns the
/// output time base.
fn finish_graph(g: &mut ff::filter::Graph, spec: &str, hw: Option<&HwDevice>) -> Result<ff::Rational> {
    unsafe { parse_with_device(g, spec, hw) }.with_context(|| format!("filter graph '{spec}'"))?;
    g.validate().with_context(|| format!("filter graph '{spec}'"))?;
    let out_tb: ff::Rational = unsafe { ffi::av_buffersink_get_time_base(g.get("out").unwrap().as_ptr()).into() };
    log::info!("filter graph: {spec} (out tb {out_tb})");
    Ok(out_tb)
}

/// Output frames per second on the media timeline. At half speed a
/// second of media lasts two seconds on the display.
fn media_fps(target: f64, speed: f64) -> f64 {
    target / speed
}

#[test]
fn slow_motion_keeps_display_cadence() {
    for speed in [0.25, 0.5, 0.75, 1.0] {
        assert!((media_fps(59.94, speed) * speed - 59.94).abs() < 1e-6);
    }
}

fn is_hdr(frame: &ff::frame::Video) -> bool {
    use ff::color::TransferCharacteristic::{ARIB_STD_B67, SMPTE2084};
    matches!(frame.color_transfer_characteristic(), SMPTE2084 | ARIB_STD_B67)
}

/// Keep 10-bit samples through the upload. The output graph quantizes
/// to NV12 only after converting the picture to the display colour space.
fn upload_filter(frame: &ff::frame::Video) -> &'static str {
    if frame.format().descriptor().is_some_and(|d| unsafe { (*d.as_ptr()).comp[0].depth > 8 }) {
        "format=p010le,hwupload,"
    } else {
        "format=nv12,hwupload,"
    }
}

fn software_hdr(frame: &ff::frame::Video) -> String {
    // A transfer tag alone is insufficient for zscale. Supply the usual
    // HDR primaries and matrix only for missing metadata.
    let mut spec = String::new();
    if frame.color_primaries() == ff::color::Primaries::Unspecified {
        spec.push_str("setparams=color_primaries=bt2020,");
    }
    if frame.color_space() == ff::color::Space::Unspecified {
        spec.push_str("setparams=colorspace=bt2020nc,");
    }
    spec.push_str("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=mobius:desat=2,zscale=t=bt709:m=bt709:r=tv:d=ordered,format=yuv420p");
    spec
}

/// The bundled LGPL build provides lutyuv and hue. Grade SDR values after
/// tone mapping, keeping the source black/white levels for full-range SDR.
fn software_picture(first: &ff::frame::Video, input: &InParams, s: &VideoSettings) -> String {
    let mut filters = Vec::new();
    if input.is_hw() {
        filters.push(format!("hwdownload,format={}", input.sw_fmt));
    }
    let hdr = is_hdr(first);
    if hdr {
        filters.push(software_hdr(first));
    }
    if !s.color_neutral() {
        let full = !hdr && first.color_range() == ff::color::Range::JPEG;
        let (black, span) = if full { (0, 255) } else { (16, 219) };
        filters.push(format!(
            "format=yuv420p,lutyuv=y='{black}+{span}*pow(clip((val-{black})/{span}*{}+({}),0,1),1/{})',hue=s={}:h={}",
            s.contrast, s.brightness, s.gamma, s.saturation, s.hue
        ));
    }
    filters.push("format=nv12".to_string());
    filters.join(",")
}

/// The interpolation stage: source pictures in, Vulkan frames at the target
/// rate out (FRUC runs at source resolution, before scaling — cheaper).
fn build_fruc(
    first: &ff::frame::Video,
    tb: ff::Rational,
    hw: Option<&HwDevice>,
    settings: &VideoSettings,
    speed: f64,
) -> Result<(ff::filter::Graph, ff::Rational)> {
    let input = InParams::of_frame(first, tb);
    // Measured on an RTX 3090 with FRUC + libplacebo: 1080p perf=slow ≈ 4x
    // realtime, but 4K perf=slow only 0.75x (45 fps) → medium (101 fps) above
    // ~1080p. grid=8 is rejected by the driver at 4K.
    let perf = settings.quality.perf(input.w as i64 * input.h as i64);
    let fps = if (speed - 1.0).abs() < 1e-3 { settings.target.expr.clone() } else { format!("{:.4}", media_fps(settings.target.fps, speed)) };
    let upload = if input.is_hw() { "" } else { upload_filter(first) };
    let spec = format!("{upload}fruc_vulkan=fps={fps}:perf={perf}:grid=4");
    let mut g = new_graph(&input)?;
    let out_tb = finish_graph(&mut g, &spec, hw)?;
    Ok((g, out_tb))
}

/// The output graph: [libplacebo to screen size] → download → NV12. `first`
/// is a source picture (for its colour description), `input` what is fed in:
/// those pictures, or the interpolator's frames.
fn build_graph(
    first: &ff::frame::Video,
    input: &InParams,
    hw: Option<&HwDevice>,
    opts: &GraphOpts,
) -> Result<(ff::filter::Graph, ff::Rational, Pl)> {
    let is_hw = input.is_hw();
    let hdr = is_hdr(first);
    let not_nv12 = input.sw_fmt != ffi::AVPixelFormat::AV_PIX_FMT_NV12 as i32;
    let mut gpu: Vec<String> = Vec::new();
    let mut pl = Pl::None;
    if let Some((w, h)) = opts.enhance {
        gpu.push(libplacebo_spec(w, h, opts.settings));
        pl = Pl::Full;
    } else if hw.is_some() && ((is_hw && not_nv12) || hdr || !opts.settings.color_neutral()) {
        gpu.push(libplacebo_plain(opts.settings));
        pl = Pl::Plain;
    }
    let spec = match (is_hw, gpu.is_empty()) {
        (true, true) if !not_nv12 && !hdr && opts.settings.color_neutral() => "hwdownload,format=nv12".to_string(),
        (_, true) => software_picture(first, input, opts.settings),
        (true, false) => format!("{},hwdownload,format=nv12", gpu.join(",")),
        (false, false) => format!("{}{},hwdownload,format=nv12", upload_filter(first), gpu.join(",")),
    };
    // hwdownload outputs the frames' sw_format (e.g. p010 for 10-bit); the
    // trailing format=nv12 lets FFmpeg insert a converter when needed.
    // One output per input keeps timestamps and motion estimation continuous.
    // Run before scaling, hardware download or any conversion to NV12.
    if opts.settings.deinterlace.unwrap_or(first.is_interlaced()) {
        let filter = if is_hw { "bwdif_vulkan" } else { "bwdif" };
        let mode = if opts.settings.deinterlace.is_none() { "interlaced" } else { "all" };
        let mut g = new_graph(input)?;
        let chain = format!("{filter}=mode=send_frame:deint={mode},{spec}");
        match finish_graph(&mut g, &chain, hw) {
            Ok(tb) => return Ok((g, tb, pl)),
            Err(e) => log::warn!("cannot deinterlace: {e:#}"),
        }
    }
    let mut g = new_graph(input)?;
    match finish_graph(&mut g, &spec, hw) {
        Ok(out_tb) => Ok((g, out_tb, pl)),
        Err(e) if pl == Pl::Plain => {
            log::warn!("libplacebo conversion failed ({e:#}), using software picture filters");
            build_graph(first, input, None, opts)
        }
        Err(e) => Err(e),
    }
}

fn ff_check(r: i32) -> Result<()> {
    if r < 0 { Err(anyhow!(ff::Error::from(r))) } else { Ok(()) }
}

/// Parse `spec` between the graph's "in" and "out" filters, giving every new
/// filter our Vulkan device *before* it is initialised.
///
/// `avfilter_graph_parse_ptr` (what ffmpeg-next's `parse` uses) initialises
/// filters immediately; libplacebo then creates its own Vulkan device at init and
/// fails with ENOSYS when handed frames from the decoder's device. The segment
/// API lets us create → attach device → init → link, like the ffmpeg CLI does.
unsafe fn parse_with_device(g: &mut ff::filter::Graph, spec: &str, hw: Option<&HwDevice>) -> Result<()> {
    let gp = g.as_mut_ptr();
    let in_ctx = g.get("in").unwrap().as_mut_ptr();
    let out_ctx = g.get("out").unwrap().as_mut_ptr();
    let cspec = std::ffi::CString::new(spec)?;
    let mut seg: *mut ffi::AVFilterGraphSegment = ptr::null_mut();
    ff_check(ffi::avfilter_graph_segment_parse(gp, cspec.as_ptr(), 0, &mut seg))?;

    let result = (|| -> Result<()> {
        ff_check(ffi::avfilter_graph_segment_create_filters(seg, 0))?;
        if let Some(h) = hw {
            for c in 0..(*seg).nb_chains {
                let chain = *(*seg).chains.add(c);
                for i in 0..(*chain).nb_filters {
                    let f = (**(*chain).filters.add(i)).filter;
                    if !f.is_null() && (*f).hw_device_ctx.is_null() {
                        (*f).hw_device_ctx = ffi::av_buffer_ref(h.0);
                    }
                }
            }
        }
        let mut ins: *mut ffi::AVFilterInOut = ptr::null_mut();
        let mut outs: *mut ffi::AVFilterInOut = ptr::null_mut();
        // apply = apply_opts + init + internal links; returns the free pads.
        let r = ffi::avfilter_graph_segment_apply(seg, 0, &mut ins, &mut outs);
        let linked = (|| -> Result<()> {
            ff_check(r)?;
            if ins.is_null() || outs.is_null() || !(*ins).next.is_null() || !(*outs).next.is_null() {
                return Err(anyhow!("filter chain must have exactly one input and one output"));
            }
            ff_check(ffi::avfilter_link(in_ctx, 0, (*ins).filter_ctx, (*ins).pad_idx as u32))?;
            ff_check(ffi::avfilter_link((*outs).filter_ctx, (*outs).pad_idx as u32, out_ctx, 0))
        })();
        ffi::avfilter_inout_free(&mut ins);
        ffi::avfilter_inout_free(&mut outs);
        linked
    })();
    ffi::avfilter_graph_segment_free(&mut seg);
    result
}

type PlanePair = (Arc<Vec<u8>>, Arc<Vec<u8>>);

/// Decoder-local reusable storage. RIFE, the presentation queues and the
/// renderer all share pictures, so a slot must be exclusively ours to reuse.
#[derive(Default)]
struct Nv12Pool {
    slots: Vec<PlanePair>,
}

impl Nv12Pool {
    fn take(&mut self, y_len: usize, uv_len: usize) -> PlanePair {
        self.slots.retain(|(y, uv)| y.len() == y_len && uv.len() == uv_len);
        if let Some(i) = self.slots.iter().position(|(y, uv)| Arc::strong_count(y) == 1 && Arc::strong_count(uv) == 1) {
            self.slots.swap_remove(i)
        } else {
            (Arc::new(Vec::with_capacity(y_len)), Arc::new(Vec::with_capacity(uv_len)))
        }
    }

    fn keep(&mut self, y: &Arc<Vec<u8>>, uv: &Arc<Vec<u8>>) {
        // Two bounded frame queues (6 + 8), source cache and in-flight pictures.
        if self.slots.len() < 20 && (self.slots.len() + 1) * (y.capacity() + uv.capacity()) <= 256 * 1024 * 1024 {
            self.slots.push((y.clone(), uv.clone()));
        }
    }
}

fn pack_plane(dst: &mut Vec<u8>, data: &[u8], stride: usize, row_bytes: usize, rows: usize) {
    dst.clear();
    if stride == row_bytes {
        dst.extend_from_slice(&data[..row_bytes * rows]);
    } else {
        for r in 0..rows {
            dst.extend_from_slice(&data[r * stride..r * stride + row_bytes]);
        }
    }
}

fn to_nv12(f: &ff::frame::Video, epoch: u64, pts: f64, synthetic: bool, pool: &mut Nv12Pool) -> VideoFrame {
    let w = f.width();
    let h = f.height();
    let p = unsafe { f.as_ptr() };
    let (full_range, bt709) = unsafe {
        (
            (*p).color_range == ffi::AVColorRange::AVCOL_RANGE_JPEG,
            match (*p).colorspace {
                ffi::AVColorSpace::AVCOL_SPC_BT470BG | ffi::AVColorSpace::AVCOL_SPC_SMPTE170M => false,
                ffi::AVColorSpace::AVCOL_SPC_UNSPECIFIED => h >= 720,
                _ => true,
            },
        )
    };
    let cw = (w as usize + 1) / 2;
    let ch = (h as usize + 1) / 2;
    let (mut y, mut uv) = pool.take(w as usize * h as usize, cw * 2 * ch);
    pack_plane(Arc::make_mut(&mut y), f.data(0), f.stride(0), w as usize, h as usize);
    pack_plane(Arc::make_mut(&mut uv), f.data(1), f.stride(1), cw * 2, ch);
    pool.keep(&y, &uv);
    VideoFrame {
        epoch,
        pts,
        width: w,
        height: h,
        y,
        uv,
        full_range,
        bt709,
        synthetic,
        warp: None,
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;

    #[test]
    fn packing_reuses_only_released_planes_and_skips_padding() {
        let mut pool = Nv12Pool::default();
        let (mut y, mut uv) = pool.take(4, 2);
        pack_plane(Arc::make_mut(&mut y), &[1, 2, 0, 0, 3, 4, 0, 0], 4, 2, 2);
        pack_plane(Arc::make_mut(&mut uv), &[5, 6], 2, 2, 1);
        assert_eq!(y.as_slice(), &[1, 2, 3, 4]);
        assert_eq!(uv.as_slice(), &[5, 6]);
        let original = y.as_ptr();
        pool.keep(&y, &uv);
        drop(uv);
        assert!(!Arc::ptr_eq(&pool.take(4, 2).0, &y));
        drop(y);
        let (mut y, _) = pool.take(4, 2);
        assert_eq!(original, y.as_ptr());
        pack_plane(Arc::make_mut(&mut y), &[7, 8, 9, 10], 2, 2, 2);
        assert_eq!(y.as_slice(), &[7, 8, 9, 10]);
    }
}

pub fn init() -> Result<()> {
    ff::init()?;
    unsafe {
        ffi::av_log_set_level(ffi::AV_LOG_ERROR);
    }
    Ok(())
}

/// Align a paused in-between to its displayed source frame before stepping.
fn adjacent_time(times: &VecDeque<f64>, at: f64, forward: bool, fps: f64) -> f64 {
    let interval = 1.0 / fps.max(1.0);
    let fallback = (at + if forward { interval } else { -interval }).max(0.0);
    if times.is_empty() || at < times[0] - 0.001 || at > times[times.len() - 1] + 0.001 {
        return fallback;
    }
    let right = times.partition_point(|&t| t < at).min(times.len() - 1);
    let left = right.saturating_sub(1);
    let nearest = if (times[right] - at).abs() <= (at - times[left]).abs() { right } else { left };
    let neighbor = if forward { Some(nearest + 1) } else { nearest.checked_sub(1) };
    neighbor.and_then(|i| times.get(i)).copied().unwrap_or(fallback).max(0.0)
}

#[cfg(test)]
mod frame_step_tests {
    use super::*;

    #[test]
    fn step_uses_decoded_times_even_at_variable_intervals() {
        let pts = VecDeque::from([0.0, 0.04, 0.11, 0.15]);
        assert_eq!(adjacent_time(&pts, 0.04, true, 25.0), 0.11);
        assert_eq!(adjacent_time(&pts, 0.10, false, 25.0), 0.04);
        assert_eq!(adjacent_time(&pts, 0.0, false, 25.0), 0.0);
        assert_eq!(adjacent_time(&pts, 1.0, true, 25.0), 1.04);
    }
}

#[cfg(test)]
mod picture_tests {
    use super::*;

    fn defaults() -> VideoSettings {
        VideoSettings::new(TargetFps { fps: 60.0, expr: "60".into() })
    }

    #[test]
    fn presets_replace_all_picture_controls_and_keep_motion_settings() {
        let mut s = defaults();
        let cfg = crate::config::Config::default();
        assert_eq!(s.picture_name(), "Natural");
        assert_eq!((cfg.sharpen, cfg.deband, cfg.picture), (s.sharpen, s.deband, NATURAL.color));
        s.quality = FrucQuality::Best;
        for &preset in PICTURE_PRESETS {
            s.hue = 45.0;
            s.sharpen = 3;
            s.deband = 3;
            s.set_picture(preset);
            assert_eq!(s.picture_name(), preset.name);
            assert_eq!(s.quality, FrucQuality::Best);
            s.deband = 3;
            assert_eq!(s.picture_name(), "Custom");
        }
        s.set_picture(NATURAL);
        assert!(s.color_neutral());
        assert_eq!((s.sharpen, s.deband), (0, 0));
    }

    #[test]
    fn software_presets_change_pixels_with_enhancement_disabled() {
        ff::init().unwrap();
        let render = |name: &str| {
            let mut settings = defaults();
            settings.set_picture(*PICTURE_PRESETS.iter().find(|p| p.name == name).unwrap());
            let mut frame = ff::frame::Video::new(ff::format::Pixel::YUV420P, 64, 64);
            frame.set_pts(Some(0));
            frame.data_mut(0).fill(126);
            frame.data_mut(1).fill(160);
            frame.data_mut(2).fill(128);
            let input = InParams::of_frame(&frame, ff::Rational(1, 24));
            let opts = GraphOpts { settings: &settings, enhance: None };
            let (mut graph, _, _) = build_graph(&frame, &input, None, &opts).unwrap();
            graph.get("in").unwrap().source().add(&frame).unwrap();
            let mut out = ff::frame::Video::empty();
            graph.get("out").unwrap().sink().frame(&mut out).unwrap();
            assert_eq!(out.format(), ff::format::Pixel::NV12);
            (out.data(0)[0], out.data(1)[0])
        };
        let natural = render("Natural");
        let soft = render("Soft");
        assert_eq!(natural, (126, 160));
        assert!(render("Vivid").1 >= natural.1 + 5);
        assert!(render("Cinema").0 <= natural.0 - 8);
        assert!(soft.0 > natural.0 && soft.1 < natural.1);
        assert!(render("Bright").0 >= soft.0 + 7);
    }

    #[test]
    fn software_hdr_converts_pq_and_hlg_to_sdr_without_enhancement() {
        use ff::color::TransferCharacteristic::{ARIB_STD_B67, BT709, SMPTE2084};
        ff::init().unwrap();
        let settings = defaults();
        let opts = GraphOpts { settings: &settings, enhance: None };
        for transfer in [SMPTE2084, ARIB_STD_B67] {
            let mut frame = ff::frame::Video::new(ff::format::Pixel::YUV420P10LE, 64, 64);
            frame.set_pts(Some(0));
            for i in 0..3 {
                for sample in frame.data_mut(i).chunks_exact_mut(2) {
                    sample.copy_from_slice(&512u16.to_le_bytes());
                }
            }
            frame.set_color_transfer_characteristic(transfer);
            assert_eq!(upload_filter(&frame), "format=p010le,hwupload,");
            let input = InParams::of_frame(&frame, ff::Rational(1, 24));
            let (mut graph, _, _) = build_graph(&frame, &input, None, &opts).unwrap();
            graph.get("in").unwrap().source().add(&frame).unwrap();
            let mut out = ff::frame::Video::empty();
            graph.get("out").unwrap().sink().frame(&mut out).unwrap();
            assert_eq!(out.format(), ff::format::Pixel::NV12);
            assert_eq!(out.color_transfer_characteristic(), BT709);
            assert_eq!(out.color_space(), ff::color::Space::BT709);
        }
    }
}
