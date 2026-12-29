//! Master clock: the audio device when there is audio, the wall clock otherwise.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::audio::AudioShared;

#[derive(Default)]
struct Wall {
    /// A device can exist without a playable track, or outlive its last sample.
    audio_master: bool,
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
        self.wall.lock().unwrap().audio_master
    }

    pub fn now(&self) -> Option<f64> {
        let w = self.wall.lock().unwrap();
        if w.audio_master {
            return self.audio.as_ref()?.position();
        }
        if let Some(p) = w.paused_at {
            return Some(p);
        }
        w.anchor.map(|(t, pts)| pts + t.elapsed().as_secs_f64() * self.speed())
    }

    pub fn speed(&self) -> f64 {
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

    pub fn video_ready(&self, pts: f64) {
        if let Some(a) = &self.audio {
            a.video_ready();
        }
        let mut w = self.wall.lock().unwrap();
        if !w.audio_master && w.anchor.is_none() {
            if self.paused.load(Ordering::Relaxed) {
                w.paused_at = Some(pts);
            }
            w.anchor = Some((Instant::now(), pts));
        }
    }

    /// Called only when no more audio is expected, or when the compressed
    /// video queue has filled before the next audio packet could be read.
    pub fn finish_audio(&self) -> bool {
        let Some(a) = &self.audio else { return true };
        if !a.drained() {
            return false;
        }
        let mut w = self.wall.lock().unwrap();
        if w.audio_master {
            w.audio_master = false;
            if let Some(pts) = a.position() {
                w.anchor = Some((Instant::now(), pts));
                if self.paused() {
                    w.paused_at = Some(pts);
                }
            }
        }
        true
    }

    pub fn resume_audio(&self) {
        let mut w = self.wall.lock().unwrap();
        if !w.audio_master && self.audio.is_some() {
            *w = Wall { audio_master: true, ..Default::default() };
        }
    }

    pub fn reset(&self, has_audio: bool) {
        if let Some(a) = &self.audio {
            if has_audio {
                a.wait_for_video();
            }
        }
        *self.wall.lock().unwrap() = Wall { audio_master: has_audio && self.audio.is_some(), ..Default::default() };
    }

    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn set_paused(&self, p: bool) {
        self.paused.store(p, Ordering::Relaxed);
        if let Some(a) = &self.audio {
            a.paused.store(p, Ordering::Relaxed);
        }
        let mut w = self.wall.lock().unwrap();
        if w.audio_master {
            return;
        }
        if p {
            let now = w.anchor.map(|(t, pts)| pts + t.elapsed().as_secs_f64() * self.speed());
            w.paused_at = now;
        } else if let Some(pos) = w.paused_at.take() {
            w.anchor = Some((Instant::now(), pos));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_video_reanchors_once_and_paused_seek_stays_put() {
        let c = Clock::new(None);
        c.reset(false);
        c.set_speed(0.5);
        assert!(c.now().is_none());
        c.video_ready(2.0);
        c.video_ready(3.0);
        assert!((2.0..3.0).contains(&c.now().unwrap()));
        c.set_paused(true);
        c.reset(false);
        c.video_ready(7.5);
        c.video_ready(8.0);
        assert_eq!(c.now(), Some(7.5));
        c.set_paused(false);
        assert!((7.5..8.5).contains(&c.now().unwrap()));
        assert!(c.finish_audio());
    }
}
