//! Serve the last complete listing immediately, then validate on the worker.
//! Directory mtimes can miss edits to existing files on network drives. Always
//! enumerate entries but only read NFO contents when their file stamps change.
use std::collections::BTreeMap;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use super::{scan, Listing, Source};

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct Stamp {
    length: u64,
    modified: SystemTime,
}

impl Stamp {
    pub fn from_metadata(meta: &fs::Metadata) -> Option<Self> {
        Some(Self { length: meta.len(), modified: meta.modified().ok()? })
    }
}

type Entries = BTreeMap<PathBuf, (Stamp, scan::Fields)>;

#[derive(Default)]
pub(super) struct Index {
    previous: Entries,
    current: Entries,
}

impl Index {
    pub fn fields(&mut self, nfo: Option<&(PathBuf, Option<Stamp>)>) -> scan::Fields {
        let Some((path, stamp)) = nfo else { return Default::default() };
        let Some(stamp) = stamp else { return scan::nfo(path).unwrap_or_default() };
        let fields = self.previous.remove(path).filter(|(old, _)| old == stamp)
            .map(|(_, fields)| fields).or_else(|| scan::nfo(path));
        // Transient errors must be retried even if the file has not changed.
        let Some(fields) = fields else { return Default::default() };
        self.current.insert(path.clone(), (*stamp, fields.clone()));
        fields
    }
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    source: Source,
    listing: Listing,
    entries: Entries,
}

fn save(file: &Path, bytes: &[u8]) -> io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(file.parent().unwrap())?;
    let temp = file.with_extension(format!("{}-{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let result = fs::write(&temp, bytes).and_then(|_| fs::rename(&temp, file));
    if result.is_err() { let _ = fs::remove_file(temp); }
    result
}

pub(super) fn refresh(source: &Source, cancel: &AtomicBool, show: impl FnOnce(Listing)) -> io::Result<Listing> {
    let Some(dir) = super::cache_dir() else {
        return scan::incremental(source, cancel, &mut Index::default());
    };
    let mut key = DefaultHasher::new();
    source.path.hash(&mut key);
    (source.kind as u8).hash(&mut key);
    let file = dir.join(format!("library-v1-{:016x}.json", key.finish()));
    refresh_file(source, cancel, show, &file)
}

fn refresh_file(source: &Source, cancel: &AtomicBool, show: impl FnOnce(Listing), file: &Path) -> io::Result<Listing> {
    let old = fs::read(file).unwrap_or_default();
    let mut index = Index::default();
    if let Ok(snapshot) = serde_json::from_slice::<Snapshot>(&old) {
        if snapshot.source == *source && snapshot.listing.titles.iter().all(|t| !t.videos.is_empty()) {
            index.previous = snapshot.entries;
            if !snapshot.listing.titles.is_empty() {
                show(snapshot.listing);
            }
        }
    }
    let listing = scan::incremental(source, cancel, &mut index)?;
    // A disconnected drive or a partial enumeration must not overwrite a good snapshot.
    if listing.skipped != 0 { return Ok(listing); }
    let snapshot = Snapshot { source: source.clone(), listing, entries: index.current };
    if let Ok(bytes) = serde_json::to_vec(&snapshot) {
        if bytes != old && !cancel.load(Ordering::Relaxed) {
            if let Err(e) = save(file, &bytes) {
                log::debug!("Could not update library cache: {e}");
            }
        }
    }
    Ok(snapshot.listing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::Kind;

    #[test]
    fn fresh_and_changed_entries_replace_cached_listing_but_errors_do_not() {
        let nonce = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("motio-snapshot-{nonce}"));
        let media = root.join("media");
        let file = root.join("cache.json");
        fs::create_dir_all(&media).unwrap();
        let source = Source { name: "Fixture".into(), path: media.to_string_lossy().into_owned(), kind: Kind::Movies };
        let video = media.join("Film.mkv");
        let nfo = media.join("Film.nfo");
        fs::write(&video, b"video").unwrap();
        fs::write(&nfo, "<movie><title>Old</title><set><name>A &amp; B</name></set></movie>").unwrap();
        fs::write(&file, b"partial cache").unwrap();
        let cancel = AtomicBool::new(false);
        let first = refresh_file(&source, &cancel, |_| panic!("bad cache"), &file).unwrap();
        assert_eq!(first.titles[0].collection, "A & B");
        assert!(first.titles[0].added > 0);
        let snapshot: Snapshot = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        let mut index = Index { previous: snapshot.entries, ..Default::default() };
        let stamp = Stamp::from_metadata(&fs::metadata(&nfo).unwrap());
        fs::remove_file(&nfo).unwrap();
        // A matching entry is usable without opening the NFO again.
        assert_eq!(index.fields(Some(&(nfo.clone(), stamp))).0, "Old");
        fs::write(&nfo, "<movie><title>New</title><set>Group</set></movie>").unwrap();
        let mut prior = None;
        let second = refresh_file(&source, &cancel, |old| prior = Some(old), &file).unwrap();
        assert_eq!(prior.unwrap().titles[0].name, "Old");
        assert_eq!(second.titles[0].name, "New");
        assert_eq!(second.titles[0].collection, "Group");
        fs::remove_file(video).unwrap();
        fs::remove_file(nfo).unwrap();
        let before = fs::read(&file).unwrap();
        assert!(refresh_file(&source, &AtomicBool::new(true), |_| {}, &file).is_err());
        assert_eq!(fs::read(&file).unwrap(), before);
        assert!(refresh_file(&source, &cancel, |_| {}, &file).unwrap().titles.is_empty());
        fs::remove_dir(media).unwrap();
        let before = fs::read(&file).unwrap();
        assert!(refresh_file(&source, &cancel, |_| {}, &file).is_err());
        assert_eq!(fs::read(&file).unwrap(), before);
        fs::remove_file(file).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
