//! Audio output (WASAPI via cpal). The audio device is the master clock:
//! every chunk pushed by the decoder carries a pts marker, and the callback
//! counts how many frames it has actually played.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::dsp::{Dsp, DspParams};

// Passing the shared state into the callback avoids a reference cycle.
// None drains the ring while holding the same lock as the output callback.
type Fill = dyn FnMut(&AudioShared, Option<&mut [f32]>) + Send;

pub struct AudioShared {
    pub rate: u32,
    /// (frame index in the pushed stream, pts of that frame)
    markers: Mutex<VecDeque<(u64, f64)>>,
    pub pushed: AtomicU64,
    consumed: AtomicU64,
    /// Output frames including delay silence, excluding skipped source frames.
    presented: AtomicU64,
    pub delay_ms: AtomicI32,
    fill: Mutex<Box<Fill>>,
    /// Hold the first samples until the first picture is ready. A deadline
    /// avoids deadlock if a file begins with audio-only packets.
    video_wait_until_ns: AtomicU64,
    pub paused: AtomicBool,
    volume: AtomicU32,
    /// Time base for `last_cb_ns`.
    base: Instant,
    /// When the last callback ran, and how many frames it handed to the device.
    /// Used to extrapolate the clock between callbacks so it advances smoothly
    /// instead of in 10–30 ms steps (which caused vsync misses + drops).
    last_cb_ns: AtomicU64,
    last_cb_frames: AtomicU64,
    /// Playback speed (f64 bits): media seconds per played second.
    speed: AtomicU64,
    /// Effect settings, picked up by the callback when `dsp_gen` moves.
    dsp: Mutex<DspParams>,
    dsp_gen: AtomicU64,
    /// Effects generation the callback has applied, and the output level
    /// before/after the effects (f32 bits, smoothed RMS) — for diagnostics.
    dsp_applied: AtomicU64,
    level_in: AtomicU32,
    level_out: AtomicU32,
    /// Last `TAP` output samples (mono), for the visualizer.
    tap: Mutex<(Vec<f32>, usize)>,
}

/// Samples kept for the visualizer.
pub const TAP: usize = 4096;

impl AudioShared {
    pub fn wait_for_video(&self) {
        self.video_wait_until_ns.store(self.base.elapsed().as_nanos() as u64 + 3_000_000_000, Ordering::Release);
    }

    pub fn video_ready(&self) {
        self.video_wait_until_ns.store(0, Ordering::Release);
    }

    /// The final device period must have played, not just left the ring.
    pub fn drained(&self) -> bool {
        let consumed = self.consumed.load(Ordering::Acquire);
        if consumed < self.pushed.load(Ordering::Acquire) {
            return false;
        }
        let since = (self.base.elapsed().as_nanos() as u64).saturating_sub(self.last_cb_ns.load(Ordering::Acquire));
        since.saturating_mul(self.rate as u64) >= self.last_cb_frames.load(Ordering::Acquire) * 1_000_000_000
    }

    /// Called by the decoder right before pushing a chunk starting at `pts`.
    pub fn mark(&self, pts: f64) {
        let idx = self.pushed.load(Ordering::Acquire);
        let consumed = self.consumed.load(Ordering::Acquire);
        let mut m = self.markers.lock().unwrap();
        // prune markers that are fully in the past
        while m.len() >= 2 && m[1].0 <= consumed {
            m.pop_front();
        }
        m.push_back((idx, pts));
    }

    /// Current playback position in seconds, or None if nothing has played
    /// since the last flush.
    pub fn position(&self) -> Option<f64> {
        let consumed = self.consumed.load(Ordering::Acquire);
        let m = self.markers.lock().unwrap();
        let mut best = None;
        for &(idx, pts) in m.iter() {
            if idx <= consumed {
                best = Some((idx, pts));
            } else {
                break;
            }
        }
        let presented = self.presented.load(Ordering::Acquire);
        if presented == 0 {
            return None;
        }
        let rate = self.rate as f64;
        let period = self.last_cb_frames.load(Ordering::Acquire).min(presented);
        let extra = if self.paused.load(Ordering::Relaxed) {
            period as f64 / rate
        } else {
            let since = (self.base.elapsed().as_nanos() as u64).saturating_sub(self.last_cb_ns.load(Ordering::Acquire));
            (since as f64 * 1e-9).min(period as f64 / rate)
        };
        // Position = start of the period last handed to the device + time since,
        // in media time (played time × speed).
        let speed = self.speed();
        best.map(|(idx, pts)| pts + ((presented - period) as f64 / rate - idx as f64 / rate + extra) * speed)
    }

    /// Called by the producer, or after it has stopped. Finish discarding the
    /// old segment before any new samples are written, even without a device.
    pub fn flush_and_wait(&self) {
        let mut fill = self.fill.lock().unwrap();
        fill(self, None);
        self.markers.lock().unwrap().clear();
        self.pushed.store(0, Ordering::Release);
        self.consumed.store(0, Ordering::Release);
        self.presented.store(0, Ordering::Release);
        self.last_cb_frames.store(0, Ordering::Release);
    }

    fn render(&self, out: &mut [f32]) {
        if let Ok(mut fill) = self.fill.try_lock() {
            fill(self, Some(out));
        } else {
            out.fill(0.0);
        }
    }

    pub fn set_volume(&self, v: f32) {
        self.volume.store(v.clamp(0.0, 2.0).to_bits(), Ordering::Relaxed);
    }

    pub fn volume(&self) -> f32 {
        f32::from_bits(self.volume.load(Ordering::Relaxed))
    }

    pub fn set_speed(&self, s: f64) {
        self.speed.store(s.to_bits(), Ordering::Release);
    }

    pub fn speed(&self) -> f64 {
        f64::from_bits(self.speed.load(Ordering::Acquire))
    }

    pub fn set_dsp(&self, p: &DspParams) {
        let mut cur = self.dsp.lock().unwrap();
        if *cur != *p {
            *cur = p.clone();
            let g = self.dsp_gen.fetch_add(1, Ordering::AcqRel) + 1;
            log::info!("audio effects (gen {g}): {p:?}");
        }
    }

    /// (effects generation asked, generation applied, level in, level out)
    pub fn dsp_status(&self) -> (u64, u64, f32, f32) {
        (
            self.dsp_gen.load(Ordering::Acquire),
            self.dsp_applied.load(Ordering::Acquire),
            f32::from_bits(self.level_in.load(Ordering::Relaxed)),
            f32::from_bits(self.level_out.load(Ordering::Relaxed)),
        )
    }

    /// Copy the latest output (mono, oldest first) into `out`.
    pub fn read_tap(&self, out: &mut Vec<f32>) {
        let t = self.tap.lock().unwrap();
        out.clear();
        out.extend_from_slice(&t.0[t.1..]);
        out.extend_from_slice(&t.0[..t.1]);
    }
}

/// Frames to insert or skip. Apply only the outstanding difference, including
/// when the user changes delay live.
fn delay_frames(ms: i32, rate: u32, speed: f64, presented: u64, consumed: u64) -> (usize, usize) {
    let wanted = (ms as f64 * rate as f64 / (1000.0 * speed)).round() as i64;
    let delta = wanted - (presented as i64 - consumed as i64);
    (delta.max(0) as usize, (-delta).max(0) as usize)
}

pub struct AudioOut {
    pub shared: Arc<AudioShared>,
    pub producer: Arc<Mutex<rtrb::Producer<[f32; 3]>>>,
    pub rate: u32,
    stream: Option<cpal::Stream>,
    failed: Arc<AtomicBool>,
    offline: Option<Arc<()>>,
    retry_at: Instant,
    pub output_id: String,
    pub output_name: String,
}

impl AudioOut {
    pub fn new(output_id: &str, delay_ms: i32) -> Self {
        let mut audio = Self::buffered(delay_ms);
        audio.recover(output_id);
        audio
    }

    fn buffered(delay_ms: i32) -> Self {
        // WASAPI shared mode converts stereo f32 to the endpoint's mix format.
        // Keep a stable decoder rate when switching 44.1 ↔ 48 kHz endpoints.
        let rate = 48_000;

        // Two seconds of stereo frames plus their dialogue contribution.
        let (producer, mut consumer) = rtrb::RingBuffer::<[f32; 3]>::new(rate as usize * 2);
        let mut dsp = Dsp::new(rate);
        let mut dsp_seen = 0u64;
        let mut work: Vec<[f32; 3]> = Vec::with_capacity(rate as usize / 10);

        let fill = move |s: &AudioShared, out: Option<&mut [f32]>| {
            let Some(out) = out else {
                let n = consumer.slots();
                if let Ok(c) = consumer.read_chunk(n) {
                    c.commit_all();
                }
                dsp.reset();
                return;
            };
            let g = s.dsp_gen.load(Ordering::Acquire);
            if g != dsp_seen {
                if let Ok(p) = s.dsp.try_lock() {
                    dsp.configure(&p);
                    dsp_seen = g;
                    s.dsp_applied.store(g, Ordering::Release);
                }
            }
            out.fill(0.0);
            let deadline = s.video_wait_until_ns.load(Ordering::Acquire);
            if s.paused.load(Ordering::Relaxed) || (deadline != 0 && s.base.elapsed().as_nanos() < deadline as u128) {
                return;
            }
            let vol = s.volume();
            let mut available = consumer.slots();
            if available == 0 {
                return;
            }
            let (silence, skip) = delay_frames(
                s.delay_ms.load(Ordering::Relaxed), rate, s.speed(),
                s.presented.load(Ordering::Relaxed), s.consumed.load(Ordering::Relaxed),
            );
            if skip > 0 {
                let n = skip.min(available);
                let Ok(chunk) = consumer.read_chunk(n) else { return };
                chunk.commit_all();
                s.consumed.fetch_add(n as u64, Ordering::AcqRel);
                available -= n;
                if available == 0 {
                    return;
                }
            }
            let silence = silence.min(out.len() / 2);
            let out = &mut out[silence * 2..];
            let frames = (out.len() / 2).min(available);
            if frames > 0 {
                if let Ok(chunk) = consumer.read_chunk(frames) {
                    let (a, b) = chunk.as_slices();
                    work.clear();
                    work.extend_from_slice(a);
                    work.extend_from_slice(b);
                    chunk.commit_all();
                    let rms = |w: &[[f32; 3]]| (w.iter().map(|[l, r, _]| l * l + r * r).sum::<f32>() / (2 * w.len()) as f32).sqrt();
                    let lin = rms(&work) * vol;
                    dsp.process(&mut work, vol);
                    let lout = rms(&work);
                    let smooth = |a: &AtomicU32, x: f32| {
                        let old = f32::from_bits(a.load(Ordering::Relaxed));
                        a.store((old * 0.9 + x * 0.1).to_bits(), Ordering::Relaxed);
                    };
                    smooth(&s.level_in, lin);
                    smooth(&s.level_out, lout);
                    for (stereo, &[l, r, _]) in out.chunks_exact_mut(2).zip(&work) {
                        stereo.copy_from_slice(&[l, r]);
                    }
                    if let Ok(mut t) = s.tap.try_lock() {
                        let (buf, pos) = &mut *t;
                        for f in 0..frames {
                            buf[*pos] = (work[f][0] + work[f][1]) * 0.5;
                            *pos = (*pos + 1) % TAP;
                        }
                    }
                }
            }
            s.last_cb_ns.store(s.base.elapsed().as_nanos() as u64, Ordering::Release);
            s.last_cb_frames.store((frames + silence) as u64, Ordering::Release);
            s.presented.fetch_add((frames + silence) as u64, Ordering::AcqRel);
            s.consumed.fetch_add(frames as u64, Ordering::AcqRel);
        };
        let shared = Arc::new(AudioShared {
            rate,
            markers: Mutex::new(VecDeque::new()),
            pushed: AtomicU64::new(0),
            consumed: AtomicU64::new(0),
            presented: AtomicU64::new(0),
            delay_ms: AtomicI32::new(delay_ms),
            fill: Mutex::new(Box::new(fill)),
            video_wait_until_ns: AtomicU64::new(0),
            paused: AtomicBool::new(false),
            volume: AtomicU32::new(1.0f32.to_bits()),
            base: Instant::now(),
            last_cb_ns: AtomicU64::new(0),
            last_cb_frames: AtomicU64::new(0),
            speed: AtomicU64::new(1.0f64.to_bits()),
            dsp: Mutex::new(DspParams::default()),
            dsp_gen: AtomicU64::new(0),
            dsp_applied: AtomicU64::new(0),
            level_in: AtomicU32::new(0),
            level_out: AtomicU32::new(0),
            tap: Mutex::new((vec![0.0; TAP], 0)),
        });
        Self {
            shared, producer: Arc::new(Mutex::new(producer)), rate,
            stream: None, failed: Arc::new(AtomicBool::new(false)), offline: None,
            retry_at: Instant::now(), output_id: String::new(), output_name: String::new(),
        }
    }

    pub fn outputs() -> Result<Vec<(String, String)>> {
        Ok(cpal::default_host().output_devices()?.filter_map(|d| {
            Some((d.id().ok()?.to_string(), d.description().ok()?.name().to_owned()))
        }).collect())
    }

    pub fn select(&mut self, id: &str) -> Result<()> {
        let host = cpal::default_host();
        let device = if id.is_empty() {
            host.default_output_device()
        } else {
            host.device_by_id(&id.parse()?).filter(DeviceTrait::supports_output)
        }.ok_or_else(|| anyhow!("audio output unavailable"))?;
        let config = cpal::StreamConfig { channels: 2, sample_rate: self.rate, buffer_size: cpal::BufferSize::Default };
        let shared = self.shared.clone();
        let failed = Arc::new(AtomicBool::new(false));
        let error = failed.clone();
        let active = Arc::new(AtomicBool::new(false));
        let ready = active.clone();
        let stream = device.build_output_stream::<f32, _, _>(
            config,
            move |out, _| {
                if ready.load(Ordering::Acquire) {
                    shared.render(out);
                } else {
                    out.fill(0.0);
                }
            },
            move |e| {
                if !matches!(e.kind(), cpal::ErrorKind::Xrun | cpal::ErrorKind::DeviceChanged | cpal::ErrorKind::RealtimeDenied) {
                    error.store(true, Ordering::Release);
                }
                log::warn!("audio stream: {e}");
            },
            None,
        )?;
        stream.play()?;
        // Leave the old stream intact if the selected endpoint cannot start.
        self.offline = None;
        self.stream = Some(stream);
        self.failed = failed;
        active.store(true, Ordering::Release);
        self.output_id = id.to_owned();
        self.output_name = if id.is_empty() {
            "System default".to_owned()
        } else {
            device.description().map(|d| d.name().to_owned()).unwrap_or_else(|_| id.to_owned())
        };
        log::info!("audio: {} Hz, 2 ch, {}", self.rate, self.output_name);
        Ok(())
    }

    /// Rebuild invalidated WASAPI streams. Keep the saved device preference
    /// intact if the current session temporarily uses the system default.
    pub fn recover(&mut self, preferred: &str) -> bool {
        if (self.stream.is_some() && !self.failed.load(Ordering::Acquire)) || Instant::now() < self.retry_at {
            return false;
        }
        self.retry_at = Instant::now() + Duration::from_secs(2);
        self.stream = None;
        if self.select(preferred).is_ok() || (!preferred.is_empty() && self.select("").is_ok()) {
            return true;
        }
        if self.offline.is_some() {
            return false;
        }
        // Keep the queue draining at real time when no endpoint exists at all.
        // Dropping the token on reconnect or shutdown stops this clock.
        self.output_name.clear();
        self.output_id.clear();
        let token = Arc::new(());
        let alive = Arc::downgrade(&token);
        let shared = self.shared.clone();
        let mut silence = vec![0.0; self.rate as usize / 100 * 2];
        std::thread::spawn(move || {
            let mut tick = Instant::now();
            while alive.upgrade().is_some() {
                shared.render(&mut silence);
                tick += Duration::from_millis(10);
                let now = Instant::now();
                if tick < now {
                    tick = now;
                }
                std::thread::sleep(tick - now);
            }
        });
        self.offline = Some(token);
        log::warn!("No audio output available");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_switch_changes_the_mix_already_queued_for_the_device() {
        use crate::dsp::{mix_frame, PROFILES};

        let audio = AudioOut::buffered(0);
        let shared = &audio.shared;
        // Simultaneous low mids on the left and presence on the right.
        // Queue once, then switch profiles without decoding new audio.
        let mut producer = audio.producer.lock().unwrap();
        for i in 0..48_000 {
            let t = std::f64::consts::TAU * i as f64 / 48_000.0;
            producer.push(mix_frame(&[0.1 * (250.0 * t).sin() as f32, 0.1 * (2000.0 * t).sin() as f32])).unwrap();
        }
        drop(producer);
        shared.pushed.store(48_000, Ordering::Release);
        let measure = |name| {
            let p = &PROFILES.iter().find(|p| p.0 == name).unwrap().1;
            shared.set_dsp(p);
            let mut out = [0.0; 960]; // 10 ms WASAPI periods
            for _ in 0..20 {
                shared.render(&mut out);
            }
            let (asked, applied, _, _) = shared.dsp_status();
            assert_eq!(asked, applied);
            let levels = [0, 1].map(|ch| {
                let energy = out.chunks_exact(2).map(|f| f[ch] * f[ch]).sum::<f32>();
                10.0 * (energy / (480.0 * 0.005)).log10()
            });
            println!("{name} L 250 Hz, R 2 kHz: {levels:.2?} dB");
            levels
        };
        let dry = measure("Original");
        assert!(dry.iter().all(|x| x.abs() < 0.01));
        let cinema = measure("Cinema");
        let music = measure("Music");
        assert!(cinema[1] - cinema[0] > 3.0, "cinema {cinema:?}");
        assert!(music[0] - music[1] > 3.0, "music {music:?}");
        assert_eq!(measure("Original"), dry);
    }

    #[test]
    fn seek_without_output_keeps_new_samples_and_drains_at_eof() {
        let audio = AudioOut::buffered(0);
        let shared = &audio.shared;
        let push = |pts, value| {
            shared.mark(pts);
            audio.producer.lock().unwrap().push([value, value, 0.0]).unwrap();
            shared.pushed.fetch_add(1, Ordering::AcqRel);
        };
        push(0.0, 0.25);
        // No device or callback is running while the producer seeks.
        shared.flush_and_wait();
        assert!(shared.drained());
        assert_eq!(shared.position(), None);
        push(12.0, 0.5);
        assert!(!shared.drained());
        let mut samples = [0.0; 4];
        shared.render(&mut samples);
        assert_eq!(samples, [0.5, 0.5, 0.0, 0.0]);
        assert!(shared.position().unwrap() >= 12.0);
        std::thread::sleep(Duration::from_millis(1));
        assert!(shared.drained());
    }

    #[test]
    fn delay_follows_rate_and_applies_only_the_remainder() {
        assert_eq!(delay_frames(100, 48_000, 1.0, 0, 0), (4800, 0));
        assert_eq!(delay_frames(100, 48_000, 1.0, 3900, 0), (900, 0));
        assert_eq!(delay_frames(100, 48_000, 1.0, 5800, 1000), (0, 0));
        assert_eq!(delay_frames(-100, 44_100, 1.0, 0, 0), (0, 4410));
        assert_eq!(delay_frames(-100, 48_000, 0.5, 0, 0), (0, 9600));
        assert_eq!(delay_frames(0, 48_000, 1.0, 4800, 9600), (4800, 0));
    }

    #[test]
    fn audio_delay_moves_samples_without_jumping_the_video_clock() {
        for ms in [-1, 1] {
            let audio = AudioOut::buffered(ms);
            let mut producer = audio.producer.lock().unwrap();
            audio.shared.mark(10.0);
            for n in 0..160 {
                let impulse = if n == 48 { 0.5 } else { 0.0 };
                producer.push([impulse, impulse, 0.0]).unwrap();
            }
            audio.shared.pushed.store(160, Ordering::Release);
            let mut samples = [0.0; 200];
            for block in samples.chunks_mut(32) {
                audio.shared.render(block);
            }
            assert_eq!(samples.iter().position(|&s| s > 0.1), Some(if ms < 0 { 0 } else { 192 }));
            audio.shared.paused.store(true, Ordering::Relaxed);
            let position = audio.shared.position().unwrap();
            assert!((position - (10.0 + 100.0 / 48_000.0)).abs() < 1e-8);
        }
    }
}
