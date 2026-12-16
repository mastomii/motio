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
use crate::subs::{SubDecoder, Subs};

mod guard;
mod rife;
use guard::Fruc;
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
            pts: self.pts,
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

/// An audio or subtitle stream: (stream index, label).
pub type Track = (usize, String);

/// Static facts about the opened file.
#[derive(Clone, Debug)]
pub struct MediaInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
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
}

/// Live status the decode threads report to the UI.
#[derive(Clone, Debug, Default)]
pub struct Status {
    pub hw_decode: bool,
    pub interpolating: bool,
    /// What interpolates, for the UI: "RIFE" or "NVIDIA Optical Flow" (empty when nothing does).
    pub engine: &'static str,
    pub out_fps: f64,
    /// libplacebo enhancement active, with its output size.
    pub enhanced: Option<(u32, u32)>,
    pub eof: bool,
}

/// Display rate the interpolator targets, e.g. 59.94 Hz as `60000/1001`-exact.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetFps {
    pub fps: f64,
    /// Exact rational for FFmpeg (`"60"`, `"59940/1000"`).
    pub expr: String,
}

/// NVIDIA Optical Flow speed/quality preset (`fruc_vulkan` `perf`).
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

/// Everything the user can tune about the picture.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoSettings {
    pub target: TargetFps,
    pub quality: FrucQuality,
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
        Self {
            target,
            quality: FrucQuality::Auto,
            upscaler: "ewa_lanczossharp",
            downscaler: "mitchell",
            deband: 2,
            sharpen: 2,
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
            hue: 0.0,
        }
    }

    pub fn color_neutral(&self) -> bool {
        self.brightness == 0.0 && self.contrast == 1.0 && self.saturation == 1.0 && self.gamma == 1.0 && self.hue == 0.0
    }

    pub fn reset_color(&mut self) {
        self.brightness = 0.0;
        self.contrast = 1.0;
        self.saturation = 1.0;
        self.gamma = 1.0;
        self.hue = 0.0;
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
        o.push(("hue", format!("{:.4}", self.hue.to_radians())));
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
    stop: AtomicBool,
    /// Time (f64 bits) of a decoded picture the presenter asks for, or
    /// [`NO_STILL`]. See [`Media::request_still`].
    still: AtomicU64,
    status: Arc<Mutex<Status>>,
}

const NO_STILL: u64 = u64::MAX;

pub struct Media {
    pub info: MediaInfo,
    /// Events of the selected subtitle track (embedded ones arrive as read).
    pub subs: Subs,
    pub frames: Receiver<VideoFrame>,
    /// Answers to [`Media::request_still`].
    pub stills: Receiver<VideoFrame>,
    pub status: Arc<Mutex<Status>>,
    cmd: Sender<Cmd>,
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

type AudioSink = (Arc<AudioShared>, Arc<Mutex<rtrb::Producer<f32>>>, u32);

impl Media {
    pub fn open(
        path: &str,
        settings: VideoSettings,
        interpolate: bool,
        enhance: bool,
        speed: f64,
        clock: Arc<Clock>,
        audio: Option<&AudioOut>,
    ) -> Result<Self> {
        let input = ff::format::input(&path).with_context(|| format!("cannot open {path}"))?;
        let vstream = input
            .streams()
            .best(ff::media::Type::Video)
            .ok_or_else(|| anyhow!("no video stream"))?;
        let vidx = vstream.index();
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
        let hw = create_vulkan_device();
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
        let apipe = match (&audio_sink, input.streams().best(ff::media::Type::Audio)) {
            (Some(_), Some(st)) => {
                Some((st.index(), AudioPipe::new(&st)?))
            }
            _ => None,
        };
        let has_audio = apipe.is_some();
        let audio_d = match (&apipe, input.streams().best(ff::media::Type::Audio)) {
            (Some(_), Some(st)) => crate::probe::audio_desc(unsafe { st.parameters().as_ptr() }),
            _ => String::new(),
        };
        let chapters = crate::probe::chapters(&input);
        let mut audio_tracks = vec![];
        let mut sub_tracks = vec![];
        for st in input.streams() {
            let kind = st.parameters().medium();
            if kind != ff::media::Type::Audio && kind != ff::media::Type::Subtitle {
                continue;
            }
            let lang = st.metadata().get("language").map(str::to_string).unwrap_or_default();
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
                audio_tracks.push((st.index(), label));
            } else {
                sub_tracks.push((st.index(), label));
            }
        }
        let audio_index = apipe.as_ref().map(|(i, _)| *i);
        let subs: Subs = Default::default();

        let info = MediaInfo { width, height, fps, duration, has_audio, codec, hdr, audio: audio_d, chapters, audio_tracks, audio_index, sub_tracks };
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
            stop: AtomicBool::new(false),
            still: AtomicU64::new(NO_STILL),
            status: status.clone(),
        });

        let (frame_tx, frames) = bounded::<VideoFrame>(6);
        let (still_tx, stills) = bounded::<VideoFrame>(2);
        // Compressed packets are small: ~20 s of video at 25 fps.
        let (vpkt_tx, vpkt_rx) = bounded::<VMsg>(512);
        let (cmd, cmd_rx) = bounded::<Cmd>(32);

        let video = VideoWorker {
            rx: vpkt_rx.clone(),
            frame_tx,
            still_tx,
            shared: shared.clone(),
            dec: vdec,
            tb: vtb,
            hw,
            graph: None,
            enhance: None,
            synth: VecDeque::new(),
            still: None,
            still_n: 0,
            gen: 0,
            sgen: 0,
            applied: settings,
            pl: Pl::None,
            fruc: None,
            rife: None,
            no_rife: std::env::var("MOTIO_INTERP").is_ok_and(|v| v.eq_ignore_ascii_case("fruc")),
            src_fps: fps,
            epoch: 0,
            skip_until: f64::NEG_INFINITY,
            need_key: false,
            dropped_for_key: 0,
            prof: Prof::default(),
        };
        let demux = Demuxer {
            input,
            vidx,
            apipe,
            audio: audio_sink,
            vpkt_tx,
            vpkt_rx,
            cmd_rx,
            shared: shared.clone(),
            clock,
            sub: None,
            subs: subs.clone(),
        };

        let threads = vec![
            std::thread::Builder::new().name("motio-video".into()).spawn(move || {
                let mut v = video;
                if let Err(e) = v.run() {
                    log::error!("video thread: {e:#}");
                }
            })?,
            std::thread::Builder::new().name("motio-demux".into()).spawn(move || {
                let mut d = demux;
                if let Err(e) = d.run() {
                    log::error!("demux thread: {e:#}");
                }
            })?,
        ];

        Ok(Self { info, subs, frames, stills, status, cmd, shared, threads })
    }

    pub fn send(&self, c: Cmd) {
        let _ = self.cmd.try_send(c);
    }

    /// Asks for the decoded picture nearest to time `t`, processed like the
    /// frames in [`Media::frames`]; it arrives in [`Media::stills`]. For a
    /// paused player showing an interpolated ([`VideoFrame::synthetic`])
    /// frame: only pictures of the last quarter second or so are still
    /// around. A newer request replaces an unanswered one.
    pub fn request_still(&self, t: f64) {
        self.shared.still.store(t.to_bits(), Ordering::Release);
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
}

impl AudioPipe {
    fn new(st: &ff::format::stream::Stream) -> Result<Self> {
        let ctx = ff::codec::context::Context::from_parameters(st.parameters())?;
        Ok(Self { dec: ctx.decoder().audio()?, tb: st.time_base(), graph: None, next_pts: None })
    }

    fn reset(&mut self) {
        self.dec.flush();
        self.graph = None;
        self.next_pts = None;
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
    let (fmt, layout) = unsafe {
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
        (name, layout)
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
    // Downmix first (cheaper tempo on 2 channels), then speed, then the
    // device rate. aresample's default matrix keeps the centre (dialogue)
    // at −3 dB in both channels.
    let spec = format!(
        "aformat=sample_fmts=fltp:channel_layouts=stereo,{}aresample={rate},aformat=sample_fmts=flt:channel_layouts=stereo:sample_rates={rate}",
        atempo_chain(speed)
    );
    g.output("in", 0)?.input("out", 0)?.parse(&spec)?;
    g.validate()?;
    Ok(g)
}

struct Demuxer {
    input: ff::format::context::Input,
    vidx: usize,
    apipe: Option<(usize, AudioPipe)>,
    audio: Option<AudioSink>,
    vpkt_tx: Sender<VMsg>,
    /// Clone of the video queue's receiver, used to discard stale packets on seek.
    vpkt_rx: Receiver<VMsg>,
    cmd_rx: Receiver<Cmd>,
    shared: Arc<Shared>,
    clock: Arc<Clock>,
    /// Embedded subtitle track being decoded.
    sub: Option<(usize, SubDecoder)>,
    subs: Subs,
}

impl Demuxer {
    fn run(&mut self) -> Result<()> {
        let mut skip_until = f64::NEG_INFINITY;
        let mut eof = false;
        let mut pending: Option<Cmd> = None;

        loop {
            let cmd = pending.take().or_else(|| self.cmd_rx.try_recv().ok());
            if let Some(cmd) = cmd {
                match cmd {
                    Cmd::Stop => return Ok(()),
                    Cmd::SetInterpolation(on) => {
                        self.shared.interpolate.store(on, Ordering::Release);
                        // Re-seek to the current position so the change shows at once.
                        pending = Some(Cmd::Seek(self.clock.now().unwrap_or(0.0)));
                    }
                    Cmd::SetSpeed(sp) => {
                        let now = self.clock.now();
                        self.shared.speed.store(sp.to_bits(), Ordering::Release);
                        self.clock.set_speed(sp);
                        pending = Some(Cmd::Seek(now.unwrap_or(0.0)));
                    }
                    Cmd::SetAudioTrack(i) => {
                        let now = self.clock.now();
                        if let Some(st) = self.input.stream(i) {
                            match AudioPipe::new(&st) {
                                Ok(a) if self.audio.is_some() => {
                                    self.apipe = Some((i, a));
                                    pending = Some(Cmd::Seek(now.unwrap_or(0.0)));
                                }
                                Ok(_) => {}
                                Err(e) => log::warn!("audio track {i}: {e:#}"),
                            }
                        }
                    }
                    Cmd::SetSubTrack(i) => {
                        let now = self.clock.now();
                        self.sub = i.and_then(|i| {
                            let st = self.input.stream(i)?;
                            match SubDecoder::new(st.parameters(), st.time_base()) {
                                Ok(d) => Some((i, d)),
                                Err(e) => {
                                    log::warn!("subtitle track {i}: {e:#}");
                                    None
                                }
                            }
                        });
                        if self.sub.is_some() {
                            // re-read from here so lines already queued ahead show up
                            pending = Some(Cmd::Seek(now.unwrap_or(0.0)));
                        }
                    }
                    Cmd::Seek(t) => {
                        let t = t.max(0.0);
                        let ts = (t * ffi::AV_TIME_BASE as f64) as i64;
                        if let Err(e) = self.input.seek(ts, ..ts) {
                            log::warn!("seek failed: {e}");
                        }
                        let epoch = self.shared.epoch.fetch_add(1, Ordering::AcqRel) + 1;
                        // Drop queued packets of the old position, then mark the new segment.
                        while self.vpkt_rx.try_recv().is_ok() {}
                        let _ = self.vpkt_tx.send(VMsg::Flush { epoch, skip_until: t });
                        if let Some((_, a)) = self.apipe.as_mut() {
                            a.reset();
                        }
                        if let Some((_, d)) = self.sub.as_mut() {
                            d.flush();
                        }
                        self.clock.reset(epoch);
                        if let Some((shared, _, _)) = &self.audio {
                            shared.flush_and_wait();
                        }
                        skip_until = t;
                        eof = false;
                        self.shared.status.lock().unwrap().eof = false;
                    }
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
            match packet.read(&mut self.input) {
                Ok(()) => {}
                Err(ff::Error::Eof) => {
                    if let Some((aidx, mut a)) = self.apipe.take() {
                        let _ = a.dec.send_eof();
                        self.drain_audio(&mut a, skip_until);
                        self.apipe = Some((aidx, a));
                    }
                    self.send_video(VMsg::Eof);
                    eof = true;
                    self.shared.status.lock().unwrap().eof = true;
                    continue;
                }
                Err(e) => {
                    log::warn!("read error: {e}");
                    continue;
                }
            }

            if packet.stream() == self.vidx {
                self.send_video(VMsg::Packet(packet));
            } else if self.sub.as_ref().is_some_and(|(i, _)| *i == packet.stream()) {
                if let Some(ev) = self.sub.as_mut().unwrap().1.decode(&packet) {
                    self.subs.lock().unwrap().push(ev);
                }
            } else if let Some((aidx, mut a)) = self.apipe.take() {
                if packet.stream() == aidx && a.dec.send_packet(&packet).is_ok() {
                    self.drain_audio(&mut a, skip_until);
                }
                self.apipe = Some((aidx, a));
            }
        }
    }

    /// Blocks while the packet queue is full, but gives way to commands.
    fn send_video(&self, mut msg: VMsg) {
        loop {
            match self.vpkt_tx.try_send(msg) {
                Ok(()) | Err(TrySendError::Disconnected(_)) => return,
                Err(TrySendError::Full(m)) => {
                    if !self.cmd_rx.is_empty() || self.shared.stop.load(Ordering::Acquire) {
                        return;
                    }
                    msg = m;
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    fn drain_audio(&mut self, ap: &mut AudioPipe, skip_until: f64) {
        let Some((shared, producer, rate)) = self.audio.clone() else { return };
        let speed = f64::from_bits(self.shared.speed.load(Ordering::Acquire));
        let mut frame = ff::frame::Audio::empty();
        let mut out = ff::frame::Audio::empty();
        while ap.dec.receive_frame(&mut frame).is_ok() {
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
                let Some(p) = frame.pts() else { continue };
                ap.next_pts = Some(p as f64 * f64::from(ap.tb));
            }
            let g = ap.graph.as_mut().unwrap();
            if g.get("in").unwrap().source().add(&frame).is_err() {
                continue;
            }
            while g.get("out").unwrap().sink().frame(&mut out).is_ok() {
                let n = out.samples();
                let pts = ap.next_pts.unwrap_or(0.0);
                ap.next_pts = Some(pts + n as f64 * speed / rate as f64);
                if n == 0 || pts + n as f64 * speed / rate as f64 <= skip_until {
                    continue;
                }
                let samples: &[f32] = bytemuck::cast_slice(&out.data(0)[..n * 2 * 4]);
                if !self.push_audio(&shared, &producer, samples, pts) {
                    return;
                }
            }
        }
    }

    /// Returns false if interrupted by a command.
    fn push_audio(
        &self,
        shared: &AudioShared,
        producer: &Mutex<rtrb::Producer<f32>>,
        samples: &[f32],
        pts: f64,
    ) -> bool {
        let mut prod = producer.lock().unwrap();
        loop {
            if prod.slots() >= samples.len() {
                shared.mark(pts);
                if let Ok(mut chunk) = prod.write_chunk_uninit(samples.len()) {
                    let (a, b) = chunk.as_mut_slices();
                    let (sa, sb) = samples.split_at(a.len());
                    for (d, s) in a.iter_mut().zip(sa) {
                        d.write(*s);
                    }
                    for (d, s) in b.iter_mut().zip(sb) {
                        d.write(*s);
                    }
                    unsafe { chunk.commit_all() };
                }
                shared.pushed.fetch_add((samples.len() / 2) as u64, Ordering::AcqRel);
                return true;
            }
            if !self.cmd_rx.is_empty() || self.shared.stop.load(Ordering::Acquire) {
                return false;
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
                "out {:.0} fps | per second: decode {:.0} ms, filter+download {:.0} ms, copy {:.0} ms, queue wait {:.0} ms, guard {:.1} ms",
                self.frames as f64 / dt.as_secs_f64(), ms(self.dec), ms(self.filt), ms(self.copy), ms(self.wait), ms(self.guard)
            );
            *self = Prof { since: Some(now), ..Default::default() };
        }
    }
}

struct VideoWorker {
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
    /// libplacebo output size `graph` was built with (None = enhancement off).
    enhance: Option<(u32, u32)>,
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
                    self.dec.flush();
                    self.graph = None; // rebuilt on the next frame (picks up interpolation on/off)
                    self.fruc = None; // also lets go of the pictures it holds
                    self.rife = None;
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
                }
            }
        }
    }

    fn speed(&self) -> f64 {
        f64::from_bits(self.shared.speed.load(Ordering::Acquire))
    }

    /// Interpolate when the target beats the source. Slow motion interpolates
    /// to target × speed (so 0.5× still shows 60 fps on screen); faster than
    /// 1× never does (it would cost 2–4× the GPU work for no gain).
    fn wants_interp(&self) -> bool {
        let sp = self.speed();
        self.shared.interpolate.load(Ordering::Acquire) && sp <= 1.001 && self.applied.target.fps * sp > self.src_fps + 1.0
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
        let structural = new.target != self.applied.target || new.quality != self.applied.quality || new.sharpen != self.applied.sharpen;
        let needs_pl = !new.color_neutral() && self.hw.is_some();
        let live = match (&mut self.graph, self.pl) {
            (Some(_), Pl::None) => !needs_pl,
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
                let (ck, cv) = (CString::new(k).unwrap(), CString::new(v.clone()).unwrap());
                let r = unsafe {
                    ffi::avfilter_graph_send_command(
                        graph.as_mut_ptr(),
                        c"libplacebo".as_ptr(),
                        ck.as_ptr(),
                        cv.as_ptr(),
                        std::ptr::null_mut(),
                        0,
                        0,
                    )
                };
                if r < 0 {
                    log::warn!("libplacebo {k}={v}: {}; rebuilding", ff::Error::from(r));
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
            let gen = self.shared.graph_gen.load(Ordering::Acquire);
            if gen != self.gen {
                // Resize / enhancement toggle: rebuild in place, no seek needed.
                self.graph = None;
                self.gen = gen;
            }
            self.apply_settings();
            if self.graph.is_none() {
                self.fruc = None;
                self.rife = None;
                self.still = None;
                self.synth.clear();
                self.applied = self.shared.settings.lock().unwrap().clone();
                let interp = self.wants_interp() && self.hw.is_some();
                let enhance = if self.shared.enhance.load(Ordering::Acquire) && self.hw.is_some() {
                    let v = self.shared.out_size.load(Ordering::Acquire);
                    let (w, h) = ((v >> 32) as u32, v as u32);
                    Some(if w > 0 && h > 0 { (w, h) } else { (frame.width(), frame.height()) })
                } else {
                    None
                };
                // If a GPU stage can't be set up on this machine/file, degrade
                // (no enhancement, then no interpolation) instead of losing video.
                let attempts = [(interp, enhance), (interp, None), (false, None)];
                let mut built = None;
                for (i, (interp, enhance)) in attempts.into_iter().enumerate() {
                    if i > 0 && attempts[i - 1] == (interp, enhance) {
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
                self.enhance = enhance;
                self.fruc = fruc;
                self.rife = rife;
                self.pl = pl;
                let hw = unsafe { (*frame.as_ptr()).format == ffi::AVPixelFormat::AV_PIX_FMT_VULKAN as i32 };
                let mut s = self.shared.status.lock().unwrap();
                s.hw_decode = hw;
                s.interpolating = interp;
                s.engine = match (interp, self.rife.is_some()) {
                    (false, _) => "",
                    (true, true) => "RIFE",
                    (true, false) => "NVIDIA Optical Flow",
                };
                s.out_fps = if interp { self.applied.target.fps * self.speed() } else { self.src_fps };
                s.enhanced = enhance;
            }
            if let Some(fruc) = self.fruc.as_mut() {
                let t0 = std::time::Instant::now();
                fruc.push(&frame)?;
                self.prof.guard += t0.elapsed();
                self.feed_fruc()?;
            } else {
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
            match Rife::new(w, h, self.applied.target.fps * self.speed()) {
                Ok(r) => rife = Some(r),
                Err(e) => {
                    log::warn!("RIFE unavailable ({e:#}); interpolating with optical flow");
                    self.no_rife = true;
                }
            }
        }
        let opts = GraphOpts { settings: &self.applied, enhance };
        let hw = self.hw.as_ref();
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
            let vf = to_nv12(&out, self.epoch, pts, synthetic);
            self.prof.copy += t0.elapsed();
            let frames = match self.rife.as_mut() {
                Some(rife) => {
                    let t0 = std::time::Instant::now();
                    let frames = rife.push(vf);
                    self.prof.guard += t0.elapsed();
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
        self.prof.frames += 1;
        self.prof.report();
        let t0 = std::time::Instant::now();
        loop {
            match self.frame_tx.try_send(vf) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return false,
                Err(TrySendError::Full(v)) => {
                    if self.shared.stop.load(Ordering::Acquire) || self.shared.epoch.load(Ordering::Acquire) != self.epoch {
                        return false;
                    }
                    vf = v;
                    // the queue is full while paused: the time to be asked for a still
                    self.serve_still();
                    std::thread::sleep(Duration::from_millis(2));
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
                let _ = self.still_tx.try_send(to_nv12(&out, self.epoch, at, false));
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

/// "Enhancement off" for 10-bit / HDR sources: plain conversion + tone-map at
/// source size. (`hwdownload,format=nv12` can't convert p010 itself — FFmpeg
/// fails to auto-insert a converter after hwdownload.)
fn libplacebo_plain(s: &VideoSettings) -> String {
    format!("libplacebo=upscaler=bilinear:downscaler=bilinear:deband=0:{}:{PL_OUT}", pl_opts(s, false))
}

fn pl_opts(s: &VideoSettings, scaling: bool) -> String {
    s.pl_options(scaling).into_iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(":")
}

/// libplacebo: high-quality scaling straight to the on-screen size, debanding,
/// and HDR→SDR tone-mapping (everything is output as BT.709 SDR, limited range).
fn libplacebo_spec(w: u32, h: u32, s: &VideoSettings) -> String {
    let sharpen = sharpen_shader(s.sharpen).map(|p| format!(":custom_shader_path={p}")).unwrap_or_default();
    format!("libplacebo=w={w}:h={h}:{}{sharpen}:{PL_OUT}", pl_opts(s, true))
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
        1 => 0.10,
        2 => 0.16,
        3 => 0.22,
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
    let fps = if (speed - 1.0).abs() < 1e-3 { settings.target.expr.clone() } else { format!("{:.4}", settings.target.fps * speed) };
    let upload = if input.is_hw() { "" } else { "format=nv12,hwupload," };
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
    let hdr = unsafe {
        let trc = (*first.as_ptr()).color_trc;
        trc == ffi::AVColorTransferCharacteristic::AVCOL_TRC_SMPTE2084
            || trc == ffi::AVColorTransferCharacteristic::AVCOL_TRC_ARIB_STD_B67
    };
    let not_nv12 = input.sw_fmt != ffi::AVPixelFormat::AV_PIX_FMT_NV12 as i32;
    let mut gpu: Vec<String> = Vec::new();
    let mut pl = Pl::None;
    if let Some((w, h)) = opts.enhance {
        gpu.push(libplacebo_spec(w, h, opts.settings));
        pl = Pl::Full;
    } else if (is_hw && (hdr || not_nv12)) || (hw.is_some() && !opts.settings.color_neutral()) {
        gpu.push(libplacebo_plain(opts.settings));
        pl = Pl::Plain;
    }
    let spec = match (is_hw, gpu.is_empty()) {
        (_, true) => if is_hw { "hwdownload,format=nv12".to_string() } else { "format=nv12".to_string() },
        (true, false) => format!("{},hwdownload,format=nv12", gpu.join(",")),
        (false, false) => format!("format=nv12,hwupload,{},hwdownload,format=nv12", gpu.join(",")),
    };
    // hwdownload outputs the frames' sw_format (e.g. p010 for 10-bit); the
    // trailing format=nv12 lets FFmpeg insert a converter when needed.
    let mut g = new_graph(input)?;
    let out_tb = finish_graph(&mut g, &spec, hw)?;
    Ok((g, out_tb, pl))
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

fn to_nv12(f: &ff::frame::Video, epoch: u64, pts: f64, synthetic: bool) -> VideoFrame {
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
    let copy_plane = |idx: usize, row_bytes: usize, rows: usize| {
        let stride = f.stride(idx);
        let data = f.data(idx);
        let mut v = Vec::with_capacity(row_bytes * rows);
        for r in 0..rows {
            v.extend_from_slice(&data[r * stride..r * stride + row_bytes]);
        }
        v
    };
    let cw = (w as usize + 1) / 2;
    let ch = (h as usize + 1) / 2;
    VideoFrame {
        epoch,
        pts,
        width: w,
        height: h,
        y: Arc::new(copy_plane(0, w as usize, h as usize)),
        uv: Arc::new(copy_plane(1, cw * 2, ch)),
        full_range,
        bt709,
        synthetic,
        warp: None,
    }
}

pub fn init() -> Result<()> {
    ff::init()?;
    unsafe {
        ffi::av_log_set_level(ffi::AV_LOG_ERROR);
    }
    Ok(())
}
