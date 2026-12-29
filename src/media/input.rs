//! Open remote sources and upcoming files away from the event loop. FFmpeg owns the interrupt
//! closure for the lifetime of the input, including stream discovery and reads.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Result};
use ffmpeg_next as ff;

const TIMEOUT: Duration = Duration::from_secs(15);
const IDLE: u64 = u64::MAX;

pub(super) struct Network {
    cancelled: AtomicBool,
    origin: Instant,
    started_ms: AtomicU64,
}

impl Network {
    fn new() -> Self {
        Self { cancelled: AtomicBool::new(false), origin: Instant::now(), started_ms: AtomicU64::new(0) }
    }

    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn waiting(&self, limit: Duration) -> bool {
        let start = self.started_ms.load(Ordering::Acquire);
        start != IDLE && self.origin.elapsed().saturating_sub(Duration::from_millis(start)) >= limit
    }

    pub(super) fn buffering(&self) -> bool {
        self.waiting(Duration::from_millis(500))
    }

    pub(super) fn interrupted(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.waiting(TIMEOUT)
    }

    // Only time spent inside FFmpeg counts. Pause, a full queue, and GPU
    // inference can all keep the worker away from the next read indefinitely.
    pub(super) fn run<T>(&self, op: impl FnOnce() -> Result<T, ff::Error>) -> Result<T, ff::Error> {
        self.started_ms.store(self.origin.elapsed().as_millis() as u64, Ordering::Release);
        let result = op();
        let timeout = self.waiting(TIMEOUT);
        self.started_ms.store(IDLE, Ordering::Release);
        if timeout { Err(ff::Error::Other { errno: ff::error::ETIMEDOUT }) } else { result }
    }
}

pub struct Input {
    pub(super) context: ff::format::context::Input,
    pub(super) network: Option<Arc<Network>>,
    /// Sidecars discovered on the same worker as an upcoming local file.
    pub externals: Option<Vec<String>>,
}

impl Input {
    pub fn local(path: &str) -> Result<Self> {
        ensure!(!path.contains('\0'), "Invalid file name");
        Self::checked(ff::format::input(&path)?, None)
    }

    fn checked(context: ff::format::context::Input, network: Option<Arc<Network>>) -> Result<Self> {
        // Reject unusable inputs while the previous session is still intact.
        let video = context.streams().best(ff::media::Type::Video).ok_or_else(|| anyhow!("No video stream"))?;
        ensure!(ff::decoder::find(video.parameters().id()).is_some(), "Unsupported video format");
        Ok(Self { context, network, externals: None })
    }

    pub(super) fn seekable(&self) -> bool {
        unsafe {
            let ctx = &*self.context.as_ptr();
            if ctx.ctx_flags & ff::ffi::AVFMTCTX_UNSEEKABLE != 0 {
                return false;
            }
            // Demuxers such as HLS can manage their own I/O.
            ctx.pb.as_ref().map_or(ctx.duration > 0, |io| io.seekable != 0)
        }
    }
}

pub struct Opening {
    pub path: String,
    rx: mpsc::Receiver<Result<Input>>,
    network: Option<Arc<Network>>,
}

impl Opening {
    pub fn start(path: &str) -> Result<Self> {
        ensure!(!path.contains('\0'), "Invalid media path");
        let network = Arc::new(Network::new());
        let io = network.clone();
        let (tx, rx) = mpsc::channel();
        let file = path.to_owned();
        std::thread::Builder::new().name("motio-open".into()).spawn(move || {
            let mut opts = ff::Dictionary::new();
            let local = !file.contains("://");
            if local {
                opts.set("protocol_whitelist", "file");
            } else {
                opts.set("rw_timeout", &TIMEOUT.as_micros().to_string());
            }
            let interrupt = io.clone();
            let context = io.run(|| {
                let input = ff::format::input_with_interrupt_and_dictionary(&file, move || interrupt.interrupted(), opts)?;
                let externals = (local && !io.interrupted()).then(|| crate::subs::find_external(&file));
                Ok((input, externals))
            });
            let result = context.map_err(anyhow::Error::from).and_then(|(c, externals)| {
                let mut input = Input::checked(c, (!local).then_some(io))?;
                input.externals = externals;
                Ok(input)
            });
            let _ = tx.send(result);
        })?;
        Ok(Self { path: path.to_owned(), rx, network: Some(network) })
    }

    pub fn poll(&mut self) -> Option<Result<Input>> {
        match self.rx.try_recv() {
            Ok(result) => {
                self.network = None; // Input owns the callback now.
                Some(result)
            }
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(anyhow!("Connection stopped"))),
            Err(mpsc::TryRecvError::Empty) if self.network.as_ref().is_some_and(|n| n.interrupted()) => Some(Err(anyhow!("Connection timed out"))),
            Err(mpsc::TryRecvError::Empty) => None,
        }
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        if let Some(network) = &self.network {
            network.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upcoming_file_is_probed_with_sidecars_before_handoff() {
        ff::init().unwrap();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/demo.mp4");
        let mut job = Opening::start(path).unwrap();
        let input = loop {
            if let Some(result) = job.poll() {
                break result.unwrap();
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        drop(job);
        assert!(input.context.duration() > 0 && input.seekable());
        assert_eq!(input.externals, Some(crate::subs::find_external(path)));
        assert!(input.network.is_none());
    }

    #[test]
    fn network_deadline_only_applies_during_io() {
        let mut net = Network::new();
        net.origin = Instant::now() - TIMEOUT - Duration::from_secs(1);
        assert!(net.buffering() && net.interrupted());
        net.run(|| Ok(())).unwrap();
        assert!(!net.buffering() && !net.interrupted());
        net.cancel();
        assert!(net.interrupted());
    }

    #[test]
    fn dropping_a_pending_open_interrupts_it() {
        let network = Arc::new(Network::new());
        let (_tx, rx) = mpsc::channel();
        let mut opening = Opening { path: String::new(), network: Some(network.clone()), rx };
        assert!(opening.poll().is_none());
        drop(opening);
        assert!(network.interrupted());
    }
}
