//! Master clock: the audio device when there is audio, the wall clock otherwise.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::audio::AudioShared;

#[derive(Default)]
struct Wall {
    anchor: Option<(Instant, f64)>,
    paused_at: Option<f64>,
}

pub struct Clock {
    audio: Option<Arc<AudioShared>>,
    wall: Mutex<Wall>,
    paused: AtomicBool,
    /// Wall-clock mode: media seconds per real second (f64 bits).
    speed: AtomicU64,
}

impl Clock {
    pub fn new(audio: Option<Arc<AudioShared>>) -> Self {
        Self { audio, wall: Mutex::new(Wall::default()), paused: AtomicBool::new(false), speed: AtomicU64::new(1.0f64.to_bits()) }
    }

    pub fn is_audio(&self) -> bool {
        self.audio.is_some()
    }

    pub fn now(&self) -> Option<f64> {
        if let Some(a) = &self.audio {
            return a.position();
        }
        let w = self.wall.lock().unwrap();
        if let Some(p) = w.paused_at {
            return Some(p);
        }
        w.anchor.map(|(t, pts)| pts + t.elapsed().as_secs_f64() * self.speed())
    }

    fn speed(&self) -> f64 {
        f64::from_bits(self.speed.load(Ordering::Acquire))
    }

    /// Playback speed (both modes). Callers re-seek right after, which
    /// re-anchors the wall clock.
    pub fn set_speed(&self, s: f64) {
        self.speed.store(s.to_bits(), Ordering::Release);
        if let Some(a) = &self.audio {
            a.set_speed(s);
        }
    }

    /// Wall-clock mode only: start counting from `pts` (first frame after open/seek).
    pub fn anchor(&self, pts: f64) {
        if self.audio.is_some() {
            return;
        }
        let mut w = self.wall.lock().unwrap();
        if w.anchor.is_none() {
            if self.paused.load(Ordering::Relaxed) {
                w.paused_at = Some(pts);
            }
            w.anchor = Some((Instant::now(), pts));
        }
    }

    pub fn reset(&self, _epoch: u64) {
        let mut w = self.wall.lock().unwrap();
        w.anchor = None;
        w.paused_at = None;
    }

    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn set_paused(&self, p: bool) {
        self.paused.store(p, Ordering::Relaxed);
        if let Some(a) = &self.audio {
            a.paused.store(p, Ordering::Relaxed);
            return;
        }
        let mut w = self.wall.lock().unwrap();
        if p {
            let now = w.anchor.map(|(t, pts)| pts + t.elapsed().as_secs_f64() * self.speed());
            w.paused_at = now;
        } else if let Some(pos) = w.paused_at.take() {
            w.anchor = Some((Instant::now(), pos));
        }
    }
}
