//! The active folder or an explicit selection. The UI takes an Arc snapshot,
//! so checking neighbours and drawing the deck never walks the directory.
use std::cmp::Ordering;
use std::hash::{BuildHasher, RandomState};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Repeat {
    #[default]
    Off,
    One,
    All,
}

#[derive(Clone, Default)]
pub struct Playlist {
    pub files: Arc<Vec<String>>,
    pub index: usize,
    pub repeat: Repeat,
    original: Option<Arc<Vec<String>>>,
}

pub fn normalize(path: &str) -> String {
    if path.contains("://") {
        return path.to_owned();
    }
    std::path::absolute(path).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| path.to_owned())
}

/// Compare runs as numbers without converting them to fixed-width integers.
pub(crate) fn natural(a: &str, b: &str) -> Ordering {
    let (mut x, mut y) = (a.as_bytes(), b.as_bytes());
    while let (Some(left), Some(right)) = (x.first(), y.first()) {
        if left.is_ascii_digit() && right.is_ascii_digit() {
            let n = x.iter().take_while(|c| c.is_ascii_digit()).count();
            let m = y.iter().take_while(|c| c.is_ascii_digit()).count();
            let digits_x = &x[x[..n].iter().take_while(|&&c| c == b'0').count()..n];
            let digits_y = &y[y[..m].iter().take_while(|&&c| c == b'0').count()..m];
            let cmp = digits_x.len().cmp(&digits_y.len()).then_with(|| digits_x.cmp(digits_y));
            if cmp != Ordering::Equal {
                return cmp;
            }
            (x, y) = (&x[n..], &y[m..]);
        } else {
            let cmp = left.to_ascii_lowercase().cmp(&right.to_ascii_lowercase());
            if cmp != Ordering::Equal {
                return cmp;
            }
            (x, y) = (&x[1..], &y[1..]);
        }
    }
    x.len().cmp(&y.len()).then_with(|| a.cmp(b))
}

pub fn folder(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if crate::is_video(&p) && p.is_file() {
            files.push(p.to_string_lossy().into_owned());
        }
    }
    files.sort_unstable_by(|a, b| natural(a, b));
    Ok(files)
}

impl Playlist {
    pub fn new(files: Vec<String>) -> Self {
        Self { files: Arc::new(files), ..Self::default() }
    }

    /// Commit a selection only after the media opened successfully.
    pub fn select(&mut self, path: &str) {
        if let Some(i) = self.files.iter().position(|p| p == path) {
            self.index = i;
            return;
        }
        let mut files = if !path.contains("://") && crate::is_video(Path::new(path)) {
            Path::new(path).parent().and_then(|dir| folder(dir).ok()).unwrap_or_default()
        } else {
            vec![]
        };
        *self = match files.iter().position(|p| p.eq_ignore_ascii_case(path)) {
            Some(index) => {
                files[index] = path.to_owned();
                Self { index, ..Self::new(files) }
            }
            None => Self::new(vec![path.to_owned()]),
        };
    }

    pub fn neighbour(&self, step: isize) -> Option<usize> {
        let n = self.files.len();
        if n < 2 {
            return None;
        }
        let i = self.index as isize + step;
        if self.repeat == Repeat::All {
            Some(i.rem_euclid(n as isize) as usize)
        } else {
            (0..n).contains(&(i as usize)).then_some(i as usize)
        }
    }

    pub fn shuffled(&self) -> bool {
        self.original.is_some()
    }

    pub fn toggle_shuffle(&mut self) {
        if self.files.len() < 2 {
            return;
        }
        if let Some(original) = self.original.take() {
            self.index = original.iter().position(|p| p == &self.files[self.index]).unwrap_or_default();
            self.files = original;
        } else {
            self.original = Some(self.files.clone());
            let files = Arc::make_mut(&mut self.files);
            files.swap(0, self.index);
            self.index = 0;
            let random = RandomState::new();
            files[1..].sort_by_cached_key(|p| random.hash_one(p));
        }
    }

    pub fn append(&mut self, files: impl Iterator<Item = String>) {
        let mut seen: std::collections::HashSet<_> = self.files.iter().map(|p| p.to_lowercase()).collect();
        let added: Vec<_> = files.filter(|p| seen.insert(p.to_lowercase())).collect();
        if let Some(original) = &mut self.original {
            Arc::make_mut(original).extend(added.iter().cloned());
        }
        Arc::make_mut(&mut self.files).extend(added);
    }

    pub fn remove(&mut self, index: usize) {
        if index == self.index || index >= self.files.len() {
            return;
        }
        let removed = Arc::make_mut(&mut self.files).remove(index);
        if index < self.index {
            self.index -= 1;
        }
        if let Some(original) = &mut self.original {
            Arc::make_mut(original).retain(|p| p != &removed);
            if original.len() < 2 {
                self.original = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_episode_order() {
        let mut items = ["S2E10", "S10E1", "s2e2", "S2E1", "S2E0003", "S2E10000000000000000000000000"];
        items.sort_by(|a, b| natural(a, b));
        assert_eq!(items, ["S2E1", "s2e2", "S2E0003", "S2E10", "S2E10000000000000000000000000", "S10E1"]);
    }

    #[test]
    fn selection_survives_shuffle_and_missing_files() {
        let mut list = Playlist::new(vec!["1".into(), "2".into(), "10".into()]);
        list.select("2");
        assert_eq!(list.neighbour(1), Some(2));
        list.toggle_shuffle();
        assert_eq!(list.files[0], "2");
        assert_eq!(list.neighbour(-1), None);
        list.repeat = Repeat::All;
        assert_eq!(list.neighbour(-1), Some(2));
        let missing = list.files.iter().position(|p| p == "1").unwrap();
        list.remove(missing);
        list.toggle_shuffle();
        assert_eq!(list.index, 0);
        assert_eq!(list.files.as_slice(), ["2", "10"]);
        list.select("10");
        assert_eq!(list.neighbour(1), Some(0));
        list.repeat = Repeat::One;
        assert_eq!(list.neighbour(1), None);
        assert_eq!(list.neighbour(-1), Some(0));
    }

    #[test]
    fn queued_files_are_unique_and_survive_unshuffle() {
        let mut list = Playlist::new(vec!["a".into(), "b".into()]);
        list.toggle_shuffle();
        list.append(["B", "c", "d", "c"].into_iter().map(String::from));
        list.toggle_shuffle();
        assert_eq!(list.files.as_slice(), ["a", "b", "c", "d"]);
        list.select("c");
        list.remove(0);
        assert_eq!(list.files[list.index], "c");
    }
}
