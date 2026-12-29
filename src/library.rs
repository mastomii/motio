//! Local movie and series collections. All filesystem work runs outside egui.
mod scan;
pub(crate) use scan::{episode, season};
mod art;
mod cache;
mod preview;
mod tmdb;
pub mod token;
pub use art::Art;
pub use preview::Preview;

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

fn app_dir() -> Option<std::path::PathBuf> {
    if cfg!(test) { return None; }
    std::env::var_os("LOCALAPPDATA").filter(|p| !p.is_empty())
        .map(|p| std::path::PathBuf::from(p).join("Motio"))
}

pub(crate) fn cache_dir() -> Option<std::path::PathBuf> {
    app_dir().map(|p| p.join("Cache"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Kind { Movies, Shows }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub name: String,
    pub path: String,
    pub kind: Kind,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Video {
    pub path: String,
    pub title: String,
    pub season: u32,
    pub episode: u32,
    pub thumb: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Title {
    pub name: String,
    pub year: String,
    pub plot: String,
    pub collection: String,
    /// Creation date of the latest local video, in Unix seconds.
    pub added: u64,
    pub poster: Option<String>,
    pub backdrop: Option<String>,
    /// Alternate versions of one movie, or series episodes in playback order.
    pub videos: Vec<Video>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Listing {
    pub titles: Vec<Title>,
    pub skipped: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Details {
    pub duration: f64,
    pub quality: Vec<String>,
    pub chapters: Vec<(f64, String)>,
    pub title: String,
    pub plot: String,
}

#[derive(Clone)]
pub enum State {
    Idle,
    Scanning,
    Ready(Arc<Listing>),
    Failed(String),
}

enum Update {
    Snapshot(Listing),
    Done(std::io::Result<Listing>),
}

struct Task {
    cancel: Arc<AtomicBool>,
    result: mpsc::Receiver<Update>,
}

impl Drop for Task {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub struct Catalog {
    pub sources: Arc<Vec<Source>>,
    pub index: usize,
    pub state: State,
    /// One completed listing per source, in the same order as sources.
    cache: Vec<Option<Arc<Listing>>>,
    task: Option<Task>,
}

impl Catalog {
    pub fn new(sources: Vec<Source>, index: usize) -> Self {
        let index = index.min(sources.len().saturating_sub(1));
        let cache = vec![None; sources.len()];
        Self { sources: Arc::new(sources), index, state: State::Idle, cache, task: None }
    }

    pub fn add(&mut self, path: String, kind: Kind) {
        let sources = Arc::make_mut(&mut self.sources);
        if let Some(index) = sources.iter().position(|s| s.path.eq_ignore_ascii_case(&path)) {
            sources[index].kind = kind;
            self.index = index;
        } else {
            let name = std::path::Path::new(&path).file_name()
                .map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| path.clone());
            self.index = sources.len();
            sources.push(Source { name, path, kind });
            self.cache.push(None);
        }
        self.refresh();
    }

    pub fn remove(&mut self) {
        if !self.sources.is_empty() {
            Arc::make_mut(&mut self.sources).remove(self.index);
            self.cache.remove(self.index);
            self.index = self.index.min(self.sources.len().saturating_sub(1));
            self.load_selected();
        }
    }

    pub fn select(&mut self, index: usize) {
        if index < self.sources.len() && (index != self.index || matches!(self.state, State::Failed(_))) {
            self.index = index;
            self.load_selected();
        }
    }

    pub fn refresh(&mut self) {
        if let Some(slot) = self.cache.get_mut(self.index) {
            *slot = None;
        }
        self.load_selected();
    }

    pub fn metadata_changed(&mut self) {
        // Enriched titles live only in RAM. Disk snapshots are always local.
        self.cache.fill(None);
        self.load_selected();
    }

    fn load_selected(&mut self) {
        // Disconnect the old result immediately, even when a network drive
        // is still blocking its worker in read_dir.
        self.task = None;
        self.state = self.cache.get(self.index).cloned().flatten().map_or(State::Idle, State::Ready);
        self.ensure();
    }

    pub fn ensure(&mut self) {
        if !matches!(self.state, State::Idle) {
            return;
        }
        let Some(source) = self.sources.get(self.index).cloned() else { return };
        // The browser stops polling while a video is playing. Keep at most
        // one intermediate listing alive and drop optional progress updates.
        let (tx, result) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stopped = cancel.clone();
        match std::thread::Builder::new().name("motio-library".into()).spawn(move || {
            let mut result = cache::refresh(&source, &stopped, |old| {
                let _ = tx.send(Update::Snapshot(old));
            });
            if let Ok(list) = &mut result {
                if !list.titles.is_empty() && !stopped.load(Ordering::Relaxed) {
                    if let Some(auth) = token::authorization() {
                        if tx.send(Update::Snapshot(list.clone())).is_err() { return; }
                        tmdb::enrich(&source, list, auth, &stopped, |progress| {
                            let _ = tx.try_send(Update::Snapshot(progress.clone()));
                        });
                    }
                }
            }
            let _ = tx.send(Update::Done(result));
        }) {
            Ok(_) => {
                self.task = Some(Task { cancel, result });
                self.state = State::Scanning;
            }
            Err(e) => self.state = State::Failed(e.to_string()),
        }
    }

    pub fn poll(&mut self) {
        let Some(task) = &self.task else { return };
        self.state = match task.result.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => State::Failed("Library scan interrupted".into()),
            Ok(Update::Snapshot(old)) => {
                // Keep the worker alive until it validates the listing. Never
                // promote a stale snapshot to the in-session source cache.
                self.state = State::Ready(Arc::new(old));
                return;
            }
            Ok(Update::Done(Err(e))) => State::Failed(e.to_string()),
            Ok(Update::Done(Ok(list))) => {
                let listing = Arc::new(list);
                self.cache[self.index] = Some(listing.clone());
                State::Ready(listing)
            }
        };
        self.task = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    fn finish(catalog: &mut Catalog) {
        let start = Instant::now();
        while matches!(catalog.state, State::Scanning) {
            assert!(start.elapsed() < Duration::from_secs(5), "library scan timed out");
            std::thread::sleep(Duration::from_millis(2));
            catalog.poll();
        }
    }

    #[test]
    fn changing_token_invalidates_all_sources_and_restarts_only_the_selection() {
        let path = std::env::temp_dir().join(format!("motio-token-scan-{}", std::process::id()));
        let source = Source { name: "Local".into(), path: path.to_string_lossy().into_owned(), kind: Kind::Movies };
        let mut c = Catalog::new(vec![source.clone(), source], 1);
        c.ensure();
        let old = c.task.as_ref().unwrap().cancel.clone();
        c.cache.fill(Some(Arc::default()));
        c.metadata_changed();
        assert!(old.load(Ordering::Relaxed));
        assert_eq!(c.index, 1);
        assert!(c.cache.iter().all(Option::is_none));
        assert!(matches!(c.state, State::Scanning));
        finish(&mut c);
        assert!(matches!(c.state, State::Failed(_)));
    }

    #[test]
    fn revisiting_a_library_is_instant_until_refresh() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("motio-cache-{nonce}"));
        std::fs::create_dir(&dir).unwrap();
        let mut c = Catalog::new(vec![], 0);
        c.add(dir.to_string_lossy().into_owned(), Kind::Movies);
        finish(&mut c);
        let State::Ready(first) = c.state.clone() else { panic!("expected an empty library") };
        assert!(first.titles.is_empty());
        c.add(dir.join("offline").to_string_lossy().into_owned(), Kind::Shows);
        finish(&mut c);
        let movie = dir.join("New arrival.mkv");
        std::fs::write(&movie, b"fixture").unwrap();
        c.select(0);
        assert!(c.task.is_none());
        assert!(matches!(&c.state, State::Ready(list) if Arc::ptr_eq(list, &first)));
        c.refresh();
        finish(&mut c);
        assert!(matches!(&c.state, State::Ready(list) if list.titles.len() == 1));
        c.remove();
        finish(&mut c);
        assert!(matches!(c.state, State::Failed(_)));
        std::fs::remove_file(movie).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn switching_and_disconnecting_keeps_files_and_ignores_stale_scans() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("motio-catalog-{nonce}"));
        std::fs::create_dir(&dir).unwrap();
        let movie = dir.join("Sample (2020).mkv");
        std::fs::write(&movie, b"fixture").unwrap();

        let mut c = Catalog::new(vec![], 9);
        c.add(dir.to_string_lossy().into_owned(), Kind::Movies);
        let old = c.task.as_ref().unwrap().cancel.clone();
        c.add(dir.join("offline").to_string_lossy().into_owned(), Kind::Shows);
        assert!(old.load(Ordering::Relaxed));
        finish(&mut c);
        assert!(matches!(c.state, State::Failed(_)));
        c.select(0);
        finish(&mut c);
        assert!(matches!(&c.state, State::Ready(list) if list.titles.len() == 1));
        c.add(dir.to_string_lossy().to_uppercase(), Kind::Shows);
        assert_eq!(c.sources.len(), 2);
        assert_eq!(c.sources[c.index].kind, Kind::Shows);
        finish(&mut c);
        c.remove();
        c.remove();
        assert!(c.sources.is_empty() && matches!(c.state, State::Idle));
        assert_eq!(std::fs::read(&movie).unwrap(), b"fixture");
        std::fs::remove_file(&movie).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
