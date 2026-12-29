//! Only visible library items ask for artwork. Decode on a single worker so a
//! fast scroll through a network share cannot start dozens of video decoders.
use std::collections::{HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::Duration;

use crossbeam_channel::{bounded, Receiver, Sender};
use egui::{ColorImage, Context, TextureHandle};

use super::{scan, Details};
use crate::probe;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Request {
    Image { image: Option<String>, video: String, wide: bool },
    Details(String),
}

enum Loaded {
    Image(Option<ColorImage>),
    Details(Details),
}

#[derive(Clone)]
enum Cached {
    Image(Option<TextureHandle>),
    Details(Arc<Details>),
}

impl Cached {
    fn bytes(&self) -> usize {
        match self {
            Self::Image(Some(texture)) => texture.byte_size(),
            _ => 0,
        }
    }
}

fn timing(input: &ffmpeg_next::format::context::Input) -> Details {
    use ffmpeg_next::media::Type;
    let mut quality = Vec::new();
    if let Some(stream) = input.streams().best(Type::Video) {
        let params = stream.parameters();
        let p = unsafe { &*params.as_ptr() };
        if p.width > 0 && p.height > 0 {
            quality.push(match p.width.max(p.height) {
                7680.. => "8K".into(),
                3840.. => "4K".into(),
                _ => probe::res_label(p.width as u32, p.height as u32),
            });
        }
        quality.push(probe::codec_name(p.codec_id));
        if let Some(hdr) = probe::hdr_kind(p) {
            quality.push(hdr.to_owned());
        }
    }
    if let Some(stream) = input.streams().best(Type::Audio) {
        let audio = probe::audio_desc(unsafe { stream.parameters().as_ptr() });
        quality.push(audio.split(" · ").next().unwrap_or_default().to_string());
    }
    Details {
        duration: input.duration().max(0) as f64 / ffmpeg_next::ffi::AV_TIME_BASE as f64,
        chapters: probe::chapters(input),
        quality,
        ..Default::default()
    }
}

// A fixed number of reusable slots bounds disk use without a directory walk.
// The full fingerprint inside each slot distinguishes collisions and changed files.
struct StillCache {
    path: std::path::PathBuf,
    key: u64,
    edge: u32,
}

impl StillCache {
    fn new(root: &Path, video: &str, edge: u32) -> Option<Self> {
        let meta = std::fs::metadata(video).ok()?;
        let mut hash = DefaultHasher::new();
        (video, meta.len(), meta.modified().ok()?, edge).hash(&mut hash);
        let key = hash.finish();
        // At most 256 × 540² + 16 × 1280² RGBA pixels (385 MiB).
        let slot = key % if edge > 540 { 16 } else { 256 };
        let path = root.join("stills").join(format!("{edge}-{slot}.rgba"));
        Some(Self { path, key, edge })
    }

    fn read(&self) -> Option<ColorImage> {
        let mut f = std::fs::File::open(&self.path).ok()?;
        let mut header = [0; 16];
        f.read_exact(&mut header).ok()?;
        if header[..8] != self.key.to_le_bytes() { return None; }
        let w = u32::from_le_bytes(header[8..12].try_into().ok()?);
        let h = u32::from_le_bytes(header[12..16].try_into().ok()?);
        if w.min(h) == 0 || w.max(h) > self.edge { return None; }
        let mut rgba = vec![0; (w * h * 4) as usize];
        f.read_exact(&mut rgba).ok()?;
        Some(ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba))
    }

    fn write(&self, w: usize, h: usize, rgba: &[u8]) -> std::io::Result<()> {
        std::fs::create_dir_all(self.path.parent().unwrap())?;
        let mut f = std::fs::File::create(&self.path)?;
        f.write_all(&self.key.to_le_bytes())?;
        f.write_all(&(w as u32).to_le_bytes())?;
        f.write_all(&(h as u32).to_le_bytes())?;
        f.write_all(rgba)
    }
}

fn artwork(image: Option<&str>, video: &str, wide: bool, last: &mut Option<(String, Details)>) -> Option<ColorImage> {
    let edge = if wide { 1280 } else { 540 };
    if let Some((w, h, rgba)) = image.and_then(probe::local_input).and_then(|input| probe::probe_frame(input, 0.0, edge)?.thumb) {
        return Some(ColorImage::from_rgba_unmultiplied([w, h], &rgba));
    }
    if video.contains("://") || video.contains('\0') { return None; }
    let cache = super::cache_dir().and_then(|root| StillCache::new(&root, video, edge));
    if let Some(still) = cache.as_ref().and_then(StillCache::read) {
        return Some(still);
    }
    let input = probe::local_input(video)?;
    // Reuse this container read for the episode row's duration and badges.
    *last = Some((video.to_owned(), timing(&input)));
    let (w, h, rgba) = probe::probe_frame(input, 0.0, edge)?.thumb?;
    if let Some(cache) = cache {
        let _ = cache.write(w, h, &rgba);
    }
    Some(ColorImage::from_rgba_unmultiplied([w, h], &rgba))
}

fn details(video: &str, last: Option<(String, Details)>) -> Details {
    if video.contains("://") || video.contains('\0') {
        return Details::default();
    }
    let mut info = match last {
        Some((path, info)) if path == video => info,
        _ => probe::local_input(video).as_ref().map(timing).unwrap_or_default(),
    };
    (info.title, _, info.plot) = scan::metadata(&Path::new(video).with_extension("nfo"));
    info
}

pub struct Art {
    tx: Sender<(Weak<()>, Request)>,
    rx: Receiver<(Weak<()>, Request, Loaded)>,
    generation: Arc<()>,
    pending: HashSet<Request>,
    cache: VecDeque<(Request, Cached)>,
    bytes: usize,
}

impl Default for Art {
    fn default() -> Self {
        // Keep a short queue so a fast scroll doesn't leave new visible rows
        // waiting behind an entire screenful of offscreen video probes.
        let (tx, jobs) = bounded::<(Weak<()>, Request)>(4);
        let (done, rx) = bounded(3);
        let worker = std::thread::Builder::new().name("motio-art".into()).spawn(move || {
            let mut previous: Weak<()> = Weak::new();
            let mut last = None;
            while let Ok((generation, request)) = jobs.recv() {
                if generation.strong_count() == 0 {
                    continue;
                }
                if !previous.ptr_eq(&generation) {
                    last = None;
                    previous = generation.clone();
                }
                let result = match &request {
                    Request::Image { image, video, wide } => Loaded::Image(artwork(image.as_deref(), video, *wide, &mut last)),
                    Request::Details(video) => Loaded::Details(details(video, last.take())),
                };
                if done.send((generation, request, result)).is_err() {
                    break;
                }
            }
        });
        if let Err(e) = worker {
            log::warn!("Cannot start library thumbnail worker: {e}");
        }
        Self { tx, rx, generation: Arc::new(()), pending: HashSet::new(), cache: VecDeque::new(), bytes: 0 }
    }
}

impl Art {
    pub fn clear(&mut self) {
        self.generation = Arc::new(());
        self.pending.clear();
        self.cache.clear();
        while self.rx.try_recv().is_ok() {}
        self.bytes = 0;
    }

    pub fn poll(&mut self, ctx: &Context) {
        for (generation, key, result) in self.rx.try_iter().take(3) {
            if generation.strong_count() == 0 {
                continue;
            }
            self.pending.remove(&key);
            let value = match result {
                Loaded::Image(img) => Cached::Image(img.map(|im| ctx.load_texture("library", im, egui::TextureOptions::LINEAR))),
                Loaded::Details(info) => Cached::Details(Arc::new(info)),
            };
            self.bytes += value.bytes();
            self.cache.push_back((key, value));
            // Also cap entries with no texture, including failed lookups.
            while self.cache.len() > 256 || self.bytes > 96 * 1024 * 1024 {
                self.bytes -= self.cache.pop_front().unwrap().1.bytes();
            }
        }
        if !self.pending.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(32));
        }
    }

    fn request(&mut self, key: Request) -> Option<Cached> {
        if let Some(index) = self.cache.iter().position(|(k, _)| *k == key) {
            let item = self.cache.remove(index).unwrap();
            let result = item.1.clone();
            self.cache.push_back(item);
            return Some(result);
        }
        if !self.pending.contains(&key) && self.tx.try_send((Arc::downgrade(&self.generation), key.clone())).is_ok() {
            self.pending.insert(key);
        }
        None
    }

    pub fn texture(&mut self, image: Option<&str>, fallback_video: &str, wide: bool) -> Option<TextureHandle> {
        let key = Request::Image { image: image.map(str::to_owned), video: fallback_video.to_owned(), wide };
        match self.request(key) {
            Some(Cached::Image(texture)) => texture,
            _ => None,
        }
    }

    pub fn details(&mut self, video: &str) -> Option<Arc<Details>> {
        match self.request(Request::Details(video.to_owned())) {
            Some(Cached::Details(info)) => Some(info),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEMO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/demo.mp4");

    #[test]
    fn local_poster_then_video_frame_and_metadata() {
        ffmpeg_next::init().unwrap();
        let logo = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/mark256.png");
        let mut last = None;
        let poster = artwork(Some(logo), DEMO, false, &mut last).unwrap();
        assert_eq!(poster.resolution()[0], poster.resolution()[1]);
        assert!(last.is_none());
        let still = artwork(Some("missing-poster.jpg"), DEMO, true, &mut last).unwrap();
        // The demo stacks two 1280×720 clips vertically.
        let [width, height] = still.resolution();
        assert!(width > 0 && width < height && height <= 1280);
        assert!(last.is_some());
        let info = details(DEMO, last.take());
        assert!(info.duration > 0.0);
        assert!(info.quality.len() >= 2);
        assert_eq!(info.quality[0], "1440p");
        assert!(artwork(None, "https://example.invalid/movie", false, &mut last).is_none());
    }

    #[test]
    fn still_slots_reject_collisions_and_truncated_files() {
        let root = std::env::temp_dir().join(format!("motio-still-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let mut slot = StillCache::new(&root, DEMO, 540).unwrap();
        slot.write(2, 1, &[255; 8]).unwrap();
        assert_eq!(slot.read().unwrap().resolution(), [2, 1]);
        slot.key ^= 1;
        assert!(slot.read().is_none());
        slot.write(2, 1, &[255; 4]).unwrap();
        assert!(slot.read().is_none());
        slot.write(541, 1, &[255; 541 * 4]).unwrap();
        assert!(slot.read().is_none());
        std::fs::remove_file(slot.path).unwrap();
        std::fs::remove_dir(root.join("stills")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn requests_are_coalesced_and_clearing_discards_old_results() {
        let mut art = Art::default();
        let key = Request::Details("https://example.invalid/movie".into());
        art.request(key.clone());
        art.request(key.clone());
        assert_eq!(art.pending.len(), 1);
        let generation = Arc::downgrade(&art.generation);
        art.clear();
        assert!(generation.upgrade().is_none());
        assert!(art.pending.is_empty());
        art.request(key);
        assert_eq!(art.pending.len(), 1);
    }
}
