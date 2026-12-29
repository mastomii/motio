//! Index directory entries, never the media streams. The details pane reads
//! episode metadata on demand so a series scan costs one NFO at most.
use std::collections::HashMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use quick_xml::{events::Event, Reader};

use super::{cache::{Index, Stamp}, Kind, Listing, Source, Title, Video};
use crate::playlist::natural;

/// Common Kodi/Jellyfin NFO fields. Only inspect direct children, since cast,
/// ratings and season entries can contain their own titles and dates.
pub(super) fn metadata(path: &Path) -> (String, String, String) {
    let (title, year, plot, _) = nfo(path).unwrap_or_default();
    (title, year, plot)
}

pub(super) type Fields = (String, String, String, String);

pub(super) fn nfo(path: &Path) -> Option<Fields> {
    let mut xml = String::new();
    fs::File::open(path).ok()?.take(512 * 1024).read_to_string(&mut xml).ok()?;
    let mut reader = Reader::from_str(&xml);
    let (mut title, mut year, mut plot) = (String::new(), String::new(), String::new());
    let mut collection = String::new();
    let mut depth = 0u32;
    while let Ok(event) = reader.read_event() {
        match event {
            Event::Start(tag) if depth == 1 => {
                let field = tag.name();
                let target = match field.as_ref() {
                    b"title" => &mut title,
                    b"plot" => &mut plot,
                    b"year" => &mut year,
                    b"set" => &mut collection,
                    b"premiered" if year.is_empty() => &mut year,
                    _ => { depth += 1; continue; }
                };
                let Ok(text) = reader.read_text(field) else { break };
                let Ok(raw) = text.decode() else { continue };
                let raw = raw.trim();
                // Both <set>Label</set> and <set><name>Label</name>…</set> are common.
                let raw = if field.as_ref() == b"set" && raw.starts_with('<') && !raw.starts_with("<![CDATA[") {
                    raw.split_once("<name>").and_then(|(_, s)| s.split_once("</name>")).map_or("", |(n, _)| n.trim())
                } else { raw };
                *target = if let Some(cdata) = raw.strip_prefix("<![CDATA[").and_then(|s| s.strip_suffix("]]>")) {
                    cdata.trim().to_string()
                } else {
                    quick_xml::escape::unescape(raw).map_or_else(|_| raw.to_string(), |s| s.into_owned())
                };
            }
            Event::Start(_) => depth += 1,
            Event::End(_) if depth > 1 => depth -= 1,
            Event::End(_) | Event::Eof => break,
            _ => {}
        }
    }
    Some((title, year.chars().take(4).collect(), plot, collection))
}

fn separator(c: char) -> bool {
    matches!(c, ' ' | '.' | '_' | '-')
}

fn display_name(s: &str) -> String {
    s.trim_matches(separator).replace(['.', '_'], " ")
}

/// Preserve the year in the grouping key even though we display it separately.
fn name_year(name: &str) -> (String, String) {
    let clean = display_name(name);
    let last = clean.trim_end_matches([')', ']']);
    if let Some((name, year)) = last.rsplit_once([' ', '(', '[']) {
        if year.parse::<u32>().is_ok_and(|y| (1880..=2100).contains(&y)) && !name.trim().is_empty() {
            return (name.trim().to_string(), year.to_string());
        }
    }
    (clean, String::new())
}

fn movie_version(stem: &str) -> (&str, &str) {
    // "Film (2020) - 4K" and "Film (2020).1080p". Don't merge arbitrary
    // suffixes such as "Part 1" and "Part 2".
    for (i, _) in stem.match_indices(separator) {
        let suffix = stem[i..].trim_start_matches(separator);
        let quality = suffix.split(separator).next().unwrap_or("").trim_matches(['[', ']']);
        if matches!(quality.to_ascii_lowercase().as_str(), "4k" | "8k" | "uhd" | "2160p" | "1080p" | "720p" | "480p") {
            let base = stem[..i].trim_end_matches(separator);
            if !base.is_empty() {
                return (base, suffix);
            }
        }
    }
    (stem, stem)
}

pub(crate) fn season(s: &str) -> Option<u32> {
    let s = s.to_ascii_lowercase();
    if matches!(s.as_str(), "specials" | "special") {
        return Some(0);
    }
    let n = s.strip_prefix("season").or_else(|| s.strip_prefix('s'))?.trim_start_matches(separator);
    let (value, suffix) = number(n)?;
    (suffix.is_empty() || suffix.starts_with(separator)).then_some(value)
}

fn number(s: &str) -> Option<(u32, &str)> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    Some((s[..end].parse().ok()?, &s[end..]))
}

/// Show prefix, optional explicit season, episode number and remaining title.
pub(crate) fn episode(stem: &str) -> (&str, Option<u32>, u32, &str) {
    let lower = stem.to_ascii_lowercase();
    for i in std::iter::once(0).chain(lower.match_indices(separator).map(|(i, _)| i + 1)) {
        let token = &lower[i..];
        let tagged = if let Some(after) = token.strip_prefix('s') {
            number(after).and_then(|(s, rest)| Some((Some(s), rest.trim_start_matches(separator).strip_prefix('e')?)))
        } else if let Some(after) = token.strip_prefix("episode").or_else(|| token.strip_prefix("ep")).or_else(|| token.strip_prefix('e')) {
            Some((None, after.trim_start_matches(separator)))
        } else {
            number(token).and_then(|(s, rest)| Some((Some(s), rest.strip_prefix('x')?)))
        };
        if let Some((season, n)) = tagged {
            if let Some((num, rest)) = number(n) {
                return (stem[..i].trim_end_matches(separator), season, num, stem[stem.len() - rest.len()..].trim_matches(separator));
            }
        }
    }
    if let Some((n, rest)) = number(stem) {
        if rest.is_empty() || rest.starts_with(separator) {
            return ("", None, n, rest.trim_matches(separator));
        }
    }
    ("", None, 0, stem)
}

#[derive(Default)]
struct Folder {
    children: Vec<PathBuf>,
    videos: Vec<(PathBuf, u64)>,
    nfos: HashMap<String, (PathBuf, Option<Stamp>)>,
    // Directory inventory avoids a stat for each possible artwork filename
    // on a network share. Keep original case for the eventual file open.
    sidecars: HashMap<String, PathBuf>,
}

impl Folder {
    fn add(&mut self, entry: fs::DirEntry) -> io::Result<()> {
        // DirEntry carries Windows directory attributes from FindFirstFile.
        let meta = entry.metadata()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 { return Ok(()) } // reparse point, including junctions
        }
        let path = entry.path();
        if meta.is_dir() {
            self.children.push(path);
        } else if meta.is_file() {
            if crate::is_video(&path) {
                let added = meta.created().or_else(|_| meta.modified()).ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                self.videos.push((path, added));
            } else if let Some(name) = path.file_name() {
                let name = name.to_string_lossy().to_lowercase();
                if name.ends_with(".nfo") {
                    self.nfos.insert(name, (path, Stamp::from_metadata(&meta)));
                } else {
                    self.sidecars.insert(name, path);
                }
            }
        }
        Ok(())
    }

    fn image(&self, stems: &[&str]) -> Option<String> {
        for stem in stems {
            for ext in ["jpg", "jpeg", "png", "webp"] {
                if let Some(path) = self.sidecars.get(&format!("{stem}.{ext}")) {
                    return Some(path.to_string_lossy().into_owned());
                }
            }
        }
        None
    }

    fn title(&self, fallback: &str, fields: Fields, folder_art: bool) -> Title {
        let (mut name, mut year, plot, collection) = fields;
        let (label, date) = name_year(fallback);
        if name.is_empty() { name = if label.is_empty() { fallback.into() } else { label }; }
        if year.is_empty() { year = date; }
        let mut title = Title { name, year, plot, collection, ..Default::default() };
        if folder_art {
            title.poster = self.image(&["poster", "folder", "cover", "season01-poster"]);
            title.backdrop = self.image(&["fanart", "backdrop", "background"]);
        }
        title
    }

    fn movies(&self, titles: &mut Vec<Title>, cancel: &AtomicBool, index: &mut Index) {
        let mut groups: HashMap<String, (Vec<Video>, u64)> = HashMap::new();
        for (path, added) in &self.videos {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let (base, version) = movie_version(&stem);
            let (videos, latest) = groups.entry(base.to_lowercase()).or_default();
            *latest = (*latest).max(*added);
            videos.push(Video {
                path: path.to_string_lossy().into_owned(), title: version.into(), ..Default::default()
            });
        }
        let single = groups.len() == 1;
        for (key, (mut videos, added)) in groups {
            if cancel.load(Ordering::Relaxed) { break; }
            let mut nfo = self.nfos.get(&format!("{key}.nfo"));
            let mut poster = self.image(&[&format!("{key}-poster"), &key]);
            let mut backdrop = self.image(&[&format!("{key}-fanart"), &format!("{key}-backdrop")]);
            for v in &mut videos {
                let stem = Path::new(&v.path).file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
                nfo = nfo.or_else(|| self.nfos.get(&format!("{stem}.nfo")));
                poster = poster.or_else(|| self.image(&[&format!("{stem}-poster"), &stem]));
                backdrop = backdrop.or_else(|| self.image(&[&format!("{stem}-fanart")]));
                v.thumb = self.image(&[&format!("{stem}-thumb")]);
            }
            if single { nfo = nfo.or_else(|| self.nfos.get("movie.nfo")); }
            let first = Path::new(&videos[0].path).file_stem().unwrap_or_default().to_string_lossy();
            let mut movie = self.title(movie_version(&first).0, index.fields(nfo), single);
            movie.added = added;
            movie.poster = poster.or(movie.poster);
            movie.backdrop = backdrop.or(movie.backdrop);
            movie.videos = videos;
            titles.push(movie);
        }
    }
}

fn folder_name(path: &Path) -> &str {
    path.file_name().and_then(|s| s.to_str()).unwrap_or("")
}

#[cfg(test)]
pub(super) fn scan(source: &Source, cancel: &AtomicBool) -> io::Result<Listing> {
    incremental(source, cancel, &mut Index::default())
}

pub(super) fn incremental(source: &Source, cancel: &AtomicBool, index: &mut Index) -> io::Result<Listing> {
    let root = Path::new(&source.path);
    let mut result = Listing::default();
    let titles = &mut result.titles;
    let mut stack = vec![(root.to_owned(), None, season(folder_name(root)))];
    while let Some((dir, inherited, season_hint)) = stack.pop() {
        if cancel.load(Ordering::Relaxed) { return Err(io::ErrorKind::Interrupted.into()); }
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if dir == root => return Err(e),
            Err(_) => { result.skipped += 1; continue; }
        };
        let mut folder = Folder::default();
        for entry in entries {
            if cancel.load(Ordering::Relaxed) { return Err(io::ErrorKind::Interrupted.into()); }
            if entry.and_then(|e| folder.add(e)).is_err() { result.skipped += 1; }
        }
        folder.videos.sort_unstable_by(|a, b| natural(folder_name(&a.0), folder_name(&b.0)));
        if source.kind == Kind::Movies {
            folder.movies(titles, cancel, index);
            stack.extend(folder.children.into_iter().map(|p| (p, None, None)));
            continue;
        }

        let nfo = folder.nfos.get("tvshow.nfo");
        // Bare "01"/"02" directories are seasons inside a show, but a
        // numeric show name such as "24" at the collection root is a title.
        let numeric = |p: &Path| folder_name(p).parse::<u32>().ok().filter(|n| *n < 100);
        let numbered = nfo.is_some() || (dir != root && !folder.children.is_empty() && folder.children.iter().all(|p| numeric(p).is_some()));
        let hint_for = |p: &Path| season(folder_name(p)).or_else(|| if numbered { numeric(p) } else { None });
        let has_seasons = folder.children.iter().any(|p| hint_for(p).is_some());
        let mut series = inherited;
        let parent = if season_hint.is_some() { dir.parent().unwrap_or(&dir) } else { &dir };
        let label = folder_name(parent);
        if series.is_none() && (has_seasons || nfo.is_some() || season_hint.is_some()) {
            series = Some(titles.len());
            titles.push(folder.title(label, index.fields(nfo), true));
        }
        let mut loose = HashMap::new();
        for (path, added) in &folder.videos {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let (prefix, season_num, episode_num, suffix) = episode(&stem);
            let index = series.unwrap_or_else(|| {
                let name = if prefix.is_empty() || dir != root { label } else { prefix };
                *loose.entry(name.to_lowercase()).or_insert_with(|| {
                    titles.push(folder.title(name, Fields::default(), true));
                    titles.len() - 1
                })
            });
            let key = stem.to_lowercase();
            let show = &mut titles[index];
            show.added = show.added.max(*added);
            if show.poster.is_none() { show.poster = folder.image(&["poster", "folder"]); }
            show.videos.push(Video {
                path: path.to_string_lossy().into_owned(),
                title: if suffix.is_empty() { stem.into_owned() } else { display_name(suffix) },
                season: season_num.or(season_hint).unwrap_or(1),
                episode: episode_num,
                thumb: folder.image(&[&format!("{key}-thumb"), &key]),
            });
        }
        for child in folder.children {
            let hint = hint_for(&child).or(season_hint);
            // A collection can contain both a loose season and separate shows.
            let owner = if hint.is_some() || nfo.is_some() { series } else { None };
            stack.push((child, owner, hint));
        }
    }
    if cancel.load(Ordering::Relaxed) { return Err(io::ErrorKind::Interrupted.into()); }
    titles.retain(|t| !t.videos.is_empty());
    for title in titles.iter_mut() {
        let order = |v: &Video| (v.season, v.episode == 0, v.episode);
        title.videos.sort_by(|a, b| order(a).cmp(&order(b)).then_with(|| natural(&a.path, &b.path)));
        if source.kind == Kind::Shows {
            let mut last = None;
            let mut position = 0u32;
            for v in &mut title.videos {
                if last != Some(v.season) { last = Some(v.season); position = 0; }
                if v.episode == 0 { v.episode = position.saturating_add(1); }
                position = v.episode;
            }
        }
    }
    titles.sort_by(|a, b| natural(&a.name, &b.name).then(a.year.cmp(&b.year)).then_with(|| natural(&a.videos[0].path, &b.videos[0].path)));
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each case owns a newly created empty directory. No media files are
    // needed because discovery only reads file names and sidecar metadata.
    fn fixture(kind: Kind, files: &[(&str, &str)]) -> Listing {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("motio-index-{}-{:?}-{nonce}", std::process::id(), std::thread::current().id()));
        fs::create_dir(&root).unwrap();
        let source = Source { kind, name: "Fixture".into(), path: root.to_string_lossy().into_owned() };
        for &(relative, content) in files {
            let path = root.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
        let listing = scan(&source, &AtomicBool::new(false)).unwrap();
        assert!(scan(&source, &AtomicBool::new(true)).is_err());
        fs::remove_dir_all(root).unwrap();
        assert!(matches!(scan(&source, &AtomicBool::new(false)), Err(e) if e.kind() == io::ErrorKind::NotFound));
        listing
    }

    #[test]
    fn empty_folder_is_a_successful_scan() {
        let listing = fixture(Kind::Movies, &[]);
        assert!(listing.titles.is_empty());
        assert_eq!(listing.skipped, 0);
    }

    #[test]
    fn movie_versions_share_one_card_but_remakes_and_parts_stay_separate() {
        let listing = fixture(Kind::Movies, &[
            ("Wave (2014)/Wave (2014) - 4K.mkv", ""),
            ("Wave (2014)/wave (2014) - 1080p.MKV", ""),
            ("Wave (2014)/wave (2014) - 1080p.nfo", "<movie><title>The Wave</title><plot><![CDATA[A & B]]></plot></movie>"),
            ("Wave (2014)/PoStEr.JPG", ""),
            ("Wave (2014)/fanart.jpg", ""),
            ("Wave (2014)/Wave (2014) - 4K.id.srt", ""),
            ("Wave.2020.1080p.mp4", ""),
            ("Wave.2020-poster.png", ""),
            ("Wave - Part 1.mp4", ""),
            ("Wave - Part 2.mp4", ""),
        ]);
        assert_eq!(listing.titles.len(), 4);
        let wave = listing.titles.iter().find(|t| t.year == "2014").unwrap();
        assert_eq!(wave.name, "The Wave");
        assert_eq!(wave.plot, "A & B");
        assert_eq!(wave.videos.iter().map(|v| v.title.as_str()).collect::<Vec<_>>(), ["4K", "1080p"]);
        assert!(wave.poster.as_ref().unwrap().ends_with("PoStEr.JPG"));
        assert!(wave.backdrop.as_ref().unwrap().ends_with("fanart.jpg"));
        let remake = listing.titles.iter().find(|t| t.year == "2020").unwrap();
        assert_eq!(remake.name, "Wave");
        assert!(remake.poster.as_ref().unwrap().ends_with("Wave.2020-poster.png"));
    }

    #[test]
    fn series_nfo_seasons_specials_and_episode_art() {
        let listing = fixture(Kind::Shows, &[
            ("Drama/Show/tvshow.nfo", "<tvshow><title>One &amp; Two</title><actor><title>Ignored</title></actor><premiered>2020-02-01</premiered></tvshow>"),
            ("Drama/Show/poster.jpg", ""),
            ("Drama/Show/Season 01/S01E10.mp4", ""),
            ("Drama/Show/Season 01/S01E02.mkv", ""),
            ("Drama/Show/Season 01/S01E02-thumb.jpg", ""),
            ("Drama/Show/Season 01/S01E02.id.srt", ""),
            ("Drama/Show/S02/01 - Pilot.mkv", ""),
            ("Drama/Show/Specials/E02.mkv", ""),
        ]);
        assert_eq!(listing.titles.len(), 1);
        let show = &listing.titles[0];
        assert_eq!(show.name, "One & Two");
        assert_eq!(show.year, "2020");
        assert_eq!(show.videos.iter().map(|v| (v.season, v.episode)).collect::<Vec<_>>(), [(0, 2), (1, 2), (1, 10), (2, 1)]);
        assert!(show.videos[1].thumb.as_ref().unwrap().ends_with("S01E02-thumb.jpg"));
        assert_eq!(show.videos[3].title, "Pilot");
    }

    #[test]
    fn loose_episodes_group_by_series_and_single_show_uses_its_root() {
        let listing = fixture(Kind::Shows, &[
            ("North.S1E3.MKV", ""), ("North - 2x01 - Sunset.mp4", ""), ("South.S01E01.avi", ""),
        ]);
        assert_eq!(listing.titles.len(), 2);
        assert_eq!(listing.titles[0].videos[1].title, "Sunset");
        let single = fixture(Kind::Shows, &[
            ("tvshow.nfo", "<tvshow><title>North</title></tvshow>"),
            ("Season 2/03.mp4", ""), ("Season 1/Episode 12.mov", ""),
        ]);
        assert_eq!(single.titles[0].name, "North");
        assert_eq!(single.titles[0].videos[0].episode, 12);
        let numeric = fixture(Kind::Shows, &[("24/02/Episode 6.mkv", ""), ("Other/Season 1/01.mkv", "")]);
        assert_eq!(numeric.titles[0].name, "24");
        assert_eq!(numeric.titles[0].videos[0].season, 2);
    }
}
