//! Silent poster previews. A single decoder follows the hovered poster.
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError, TrySendError};
use egui::{ColorImage, Context, TextureHandle, TextureOptions};
use ffmpeg_next as ff;

use crate::{geometry::Geometry, probe};

const DWELL: Duration = Duration::from_millis(550);
const STEP: Duration = Duration::from_millis(100);
const FRAMES: usize = 40;
const EDGE: u32 = 384;
type Job = (Weak<str>, Sender<ColorImage>);

#[derive(Default)]
pub struct Preview {
    worker: Option<Sender<Job>>,
    active: Option<Hover>,
    touched: bool,
}

struct Hover {
    path: Arc<str>,
    due: Instant,
    frames: Option<Receiver<ColorImage>>,
    texture: Option<TextureHandle>,
}

impl Preview {
    pub fn hover(&mut self, ctx: &Context, path: &str) -> Option<TextureHandle> {
        self.touched = true;
        let now = Instant::now();
        if self.active.as_ref().is_none_or(|h| &*h.path != path) {
            self.active = Some(Hover { path: path.into(), due: now + DWELL, frames: None, texture: None });
        }
        let h = self.active.as_mut()?;
        if now < h.due {
            ctx.request_repaint_after(h.due - now);
            return h.texture.clone();
        }
        if h.frames.is_none() {
            let (tx, rx) = bounded(2);
            let worker = self.worker.get_or_insert_with(start_worker);
            if let Err(TrySendError::Full(_)) = worker.try_send((Arc::downgrade(&h.path), tx)) {
                ctx.request_repaint_after(STEP);
                return None;
            }
            h.frames = Some(rx);
        }
        match h.frames.as_ref()?.try_recv() {
            Ok(image) => {
                if let Some(texture) = &mut h.texture {
                    texture.set(image, TextureOptions::LINEAR);
                } else {
                    h.texture = Some(ctx.load_texture("poster-preview", image, TextureOptions::LINEAR));
                }
                h.due = now + STEP;
                ctx.request_repaint_after(STEP);
            }
            Err(TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(40)),
            // Return to the static poster without restarting until hover changes.
            Err(TryRecvError::Disconnected) => h.texture = None,
        }
        h.texture.clone()
    }

    pub fn end_frame(&mut self) {
        if !std::mem::take(&mut self.touched) {
            // Dropping the receiver unblocks a decoder waiting on a full queue.
            self.active = None;
        }
    }
}

fn start_worker() -> Sender<Job> {
    let (tx, jobs) = bounded::<Job>(1);
    let worker = std::thread::Builder::new().name("motio-poster-preview".into()).spawn(move || {
        while let Ok((path, frames)) = jobs.recv() {
            let _ = decode(path, frames);
        }
    });
    if let Err(e) = worker {
        log::warn!("Cannot start poster previews: {e}");
    }
    tx
}

fn decode(path: Weak<str>, frames: Sender<ColorImage>) -> Option<()> {
    let mut input = probe::local_input(path.upgrade()?.as_ref())?;
    let stream = input.streams().best(ff::media::Type::Video)?;
    let index = stream.index();
    let geometry = Geometry::from_stream(&stream);
    let tb = f64::from(stream.time_base());
    let params = stream.parameters();
    let pq = probe::hdr_kind(unsafe { params.as_ptr() }) == Some("HDR10");
    let mut codec = ff::codec::context::Context::from_parameters(params).ok()?;
    codec.set_threading(ff::threading::Config { kind: ff::threading::Type::Frame, count: 2, ..Default::default() });
    let mut dec = codec.decoder().video().ok()?;
    if dec.width() > 1920 {
        dec.skip_frame(ff::Discard::NonReference);
    }
    let target = (input.duration() as f64 * 0.15) as i64;
    if target > 0 && path.strong_count() > 0 {
        let _ = input.seek(target, ..target);
    }

    let mut frame = ff::frame::Video::empty();
    let mut start = None;
    let mut sent = 0;
    // Bound work even for damaged files that never yield a usable frame.
    for _ in 0..2048 {
        if path.strong_count() == 0 {
            break;
        }
        let mut pkt = ff::Packet::empty();
        let eof = match pkt.read(&mut input) {
            Ok(()) if pkt.stream() != index => continue,
            Ok(()) => {
                dec.send_packet(&pkt).ok()?;
                false
            }
            Err(ff::Error::Eof) => {
                dec.send_eof().ok()?;
                true
            }
            Err(_) => break,
        };
        while dec.receive_frame(&mut frame).is_ok() {
            if path.strong_count() == 0 {
                return None;
            }
            if let Some(pts) = frame.timestamp().or(frame.pts()) {
                let time = pts as f64 * tb;
                let elapsed = time - *start.get_or_insert(time);
                if elapsed < sent as f64 * STEP.as_secs_f64() {
                    continue;
                }
            }
            let (w, h, rgba) = probe::to_rgba(&frame, EDGE, pq, geometry)?;
            frames.send(ColorImage::from_rgba_unmultiplied([w, h], &rgba)).ok()?;
            sent += 1;
            if sent == FRAMES {
                return Some(());
            }
        }
        if eof {
            break;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_hover_and_leaving_the_library_cancel_work() {
        let ctx = Context::default();
        let mut preview = Preview::default();
        assert!(preview.hover(&ctx, "one").is_none());
        let first = Arc::downgrade(&preview.active.as_ref().unwrap().path);
        preview.end_frame();
        assert!(first.upgrade().is_some());
        assert!(preview.hover(&ctx, "two").is_none());
        assert!(first.upgrade().is_none());
        preview.end_frame();
        preview.end_frame();
        assert!(preview.active.is_none());
        assert!(preview.worker.is_none());
    }

    #[test]
    fn local_clip_produces_multiple_bounded_frames() {
        ff::init().unwrap();
        let path: Arc<str> = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/demo.mp4").into();
        let (tx, rx) = bounded(2);
        let worker = start_worker();
        worker.send((Arc::downgrade(&path), tx)).unwrap();
        for _ in 0..3 {
            let image = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(image.resolution().iter().all(|&n| n > 0 && n <= EDGE as usize));
        }
        drop(path);
        assert!(rx.iter().count() <= 3);
    }
}
