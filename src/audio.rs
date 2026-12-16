//! Audio output (WASAPI via cpal). The audio device is the master clock:
//! every chunk pushed by the decoder carries a pts marker, and the callback
//! counts how many frames it has actually played.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::dsp::{Dsp, DspParams};

pub struct AudioShared {
    pub rate: u32,
    /// (frame index in the pushed stream, pts of that frame)
    markers: Mutex<VecDeque<(u64, f64)>>,
    pub pushed: AtomicU64,
    consumed: AtomicU64,
    flush_req: AtomicBool,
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
        if consumed == 0 {
            return None;
        }
        let rate = self.rate as f64;
        let period = self.last_cb_frames.load(Ordering::Acquire).min(consumed);
        let extra = if self.paused.load(Ordering::Relaxed) {
            period as f64 / rate
        } else {
            let since = (self.base.elapsed().as_nanos() as u64).saturating_sub(self.last_cb_ns.load(Ordering::Acquire));
            (since as f64 * 1e-9).min(period as f64 / rate)
        };
        // Position = start of the period last handed to the device + time since,
        // in media time (played time × speed).
        let speed = self.speed();
        best.map(|(idx, pts)| pts + ((consumed - period) as f64 / rate - idx as f64 / rate + extra) * speed)
    }

    /// Drop everything buffered (used on seek). Waits for the audio callback
    /// to acknowledge so no stale samples leak into the new position.
    pub fn flush_and_wait(&self) {
        self.flush_req.store(true, Ordering::Release);
        let t0 = Instant::now();
        while self.flush_req.load(Ordering::Acquire) && t0.elapsed() < Duration::from_millis(300) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.markers.lock().unwrap().clear();
        self.pushed.store(0, Ordering::Release);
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

pub struct AudioOut {
    pub shared: Arc<AudioShared>,
    pub producer: Arc<Mutex<rtrb::Producer<f32>>>,
    pub rate: u32,
    _stream: cpal::Stream,
}

impl AudioOut {
    pub fn new() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| anyhow!("no audio output device"))?;
        let supported = device.default_output_config()?;
        let mut config = supported.config();
        config.buffer_size = cpal::BufferSize::Default;
        let rate = config.sample_rate;
        let dev_ch = config.channels as usize;

        // 2 seconds of stereo f32
        let (producer, mut consumer) = rtrb::RingBuffer::<f32>::new(rate as usize * 2 * 2);
        let shared = Arc::new(AudioShared {
            rate,
            markers: Mutex::new(VecDeque::new()),
            pushed: AtomicU64::new(0),
            consumed: AtomicU64::new(0),
            flush_req: AtomicBool::new(false),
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
        let cb_shared = shared.clone();
        let mut dsp = Dsp::new(rate);
        let mut dsp_seen = 0u64;
        let mut work: Vec<f32> = Vec::with_capacity(rate as usize / 5);

        let stream = device.build_output_stream::<f32, _, _>(
            config,
            move |out: &mut [f32], _info| {
                let s = &cb_shared;
                if s.flush_req.load(Ordering::Acquire) {
                    let n = consumer.slots();
                    if let Ok(c) = consumer.read_chunk(n) {
                        c.commit_all();
                    }
                    s.consumed.store(0, Ordering::Release);
                    s.last_cb_frames.store(0, Ordering::Release);
                    s.flush_req.store(false, Ordering::Release);
                    dsp.reset();
                }
                let g = s.dsp_gen.load(Ordering::Acquire);
                if g != dsp_seen {
                    if let Ok(p) = s.dsp.try_lock() {
                        dsp.configure(&p);
                        dsp_seen = g;
                        s.dsp_applied.store(g, Ordering::Release);
                    }
                }
                out.fill(0.0);
                if s.paused.load(Ordering::Relaxed) {
                    return;
                }
                let vol = s.volume();
                let frames_wanted = out.len() / dev_ch;
                let frames_avail = consumer.slots() / 2;
                let frames = frames_wanted.min(frames_avail);
                if frames == 0 {
                    return;
                }
                if let Ok(chunk) = consumer.read_chunk(frames * 2) {
                    let (a, b) = chunk.as_slices();
                    work.clear();
                    work.extend_from_slice(a);
                    work.extend_from_slice(b);
                    chunk.commit_all();
                    let rms = |w: &[f32]| (w.iter().map(|x| x * x).sum::<f32>() / w.len().max(1) as f32).sqrt();
                    let lin = rms(&work) * vol;
                    dsp.process(&mut work, vol);
                    let lout = rms(&work);
                    let smooth = |a: &AtomicU32, x: f32| {
                        let old = f32::from_bits(a.load(Ordering::Relaxed));
                        a.store((old * 0.9 + x * 0.1).to_bits(), Ordering::Relaxed);
                    };
                    smooth(&s.level_in, lin);
                    smooth(&s.level_out, lout);
                    for f in 0..frames {
                        let (l, r) = (work[f * 2], work[f * 2 + 1]);
                        let o = &mut out[f * dev_ch..(f + 1) * dev_ch];
                        match dev_ch {
                            1 => o[0] = (l + r) * 0.5,
                            _ => {
                                o[0] = l;
                                o[1] = r;
                            }
                        }
                    }
                    if let Ok(mut t) = s.tap.try_lock() {
                        let (buf, pos) = &mut *t;
                        for f in 0..frames {
                            buf[*pos] = (work[f * 2] + work[f * 2 + 1]) * 0.5;
                            *pos = (*pos + 1) % TAP;
                        }
                    }
                }
                s.last_cb_ns.store(s.base.elapsed().as_nanos() as u64, Ordering::Release);
                s.last_cb_frames.store(frames as u64, Ordering::Release);
                s.consumed.fetch_add(frames as u64, Ordering::AcqRel);
            },
            |e| log::error!("audio stream error: {e}"),
            None,
        )?;
        stream.play()?;
        log::info!("audio: {rate} Hz, {dev_ch} ch");

        Ok(Self { shared, producer: Arc::new(Mutex::new(producer)), rate, _stream: stream })
    }
}
