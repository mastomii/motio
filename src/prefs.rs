//! One set of explicit overrides per series. Never save a stream number or a
//! sidecar path: track ordering and filenames can change with every episode.
use std::path::Path;
use serde::{Deserialize, Serialize};
use crate::{library, media, subs, App, SubSel, VideoSettings, dsp::DspParams};

pub type Profiles = std::collections::BTreeMap<String, Profile>;

fn series_key(path: &str, sources: &[library::Source]) -> Option<String> {
    if path.contains("://") { return None; }
    let lower = path.to_lowercase();
    let file = Path::new(&lower);
    let dir = file.parent()?;
    let source = sources.iter().filter(|s| dir.starts_with(s.path.to_lowercase())).max_by_key(|s| s.path.len());
    if source.is_some_and(|s| s.kind == library::Kind::Movies) { return None; }
    let root = source.is_some_and(|s| dir == Path::new(&s.path.to_lowercase()));
    let folder = dir.file_name()?.to_str()?;
    let (name, season, _, _) = library::episode(file.file_stem()?.to_str()?);
    if !root && (library::season(folder).is_some()
        || source.is_some_and(|s| folder.parse::<u32>().is_ok_and(|n| n < 100)
            && dir.parent() != Some(Path::new(&s.path.to_lowercase())))) {
        return Some(dir.parent()?.to_string_lossy().into_owned());
    }
    if source.is_none() && season.is_none() { return None; }
    if (root || source.is_none()) && !name.is_empty() {
        return Some(format!("{}|{name}", dir.display()));
    }
    Some(dir.to_string_lossy().into_owned())
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Picture {
    pub color: [f32; 5],
    pub deband: u8,
    pub sharpen: u8,
    pub enhance: bool,
}

impl Picture {
    pub fn from(v: &VideoSettings, enhance: bool) -> Self {
        Self { color: [v.brightness, v.contrast, v.saturation, v.gamma, v.hue],
            deband: v.deband, sharpen: v.sharpen, enhance }
    }

    fn apply(&self, v: &mut VideoSettings, enhance: &mut bool) {
        let [b, c, s, g, h] = self.color;
        v.brightness = b.clamp(-0.5, 0.5);
        v.contrast = c.clamp(0.5, 1.5);
        v.saturation = s.clamp(0.0, 2.0);
        v.gamma = g.clamp(0.5, 2.0);
        v.hue = h.clamp(-180.0, 180.0);
        v.deband = self.deband.min(3);
        v.sharpen = self.sharpen.min(3);
        *enhance = self.enhance;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Choice {
    language: String,
    label: Option<String>,
    external: bool,
}

impl Choice {
    pub fn language(name: &str) -> Self {
        Self { language: name.into(), label: None, external: false }
    }

    pub fn embedded(track: &media::Track) -> Self {
        Self { label: Some(track.1.clone()), ..Self::language(track.2.language.unwrap_or("Automatic")) }
    }

    pub fn external(path: &str, sidecar: &str) -> Option<Self> {
        let flags = subs::external_flags(path, sidecar)?;
        Some(Self { label: Some(subs::external_label(path, sidecar)), external: true,
            ..Self::language(flags.language.unwrap_or("Automatic")) })
    }

    pub fn name(&self) -> &'static str {
        match self.language.as_str() {
            "Off" => "Off",
            "Forced only" => "Forced only",
            lang => subs::language_name(lang).unwrap_or("Automatic"),
        }
    }

    pub fn select(choice: Option<&Self>, tracks: &[media::Track], language: &str) -> Option<usize> {
        if language == "Off" { return None; }
        let label = choice.filter(|c| !c.external).and_then(|c| c.label.as_ref());
        tracks.iter().find(|t| Some(&t.1) == label).map(|t| t.0)
            .or_else(|| subs::preferred_track(tracks, language))
    }

    pub fn sidecar(choice: Option<&Self>, path: &str, files: &[String], language: &str) -> Option<String> {
        if let Some(c) = choice {
            if let Some(label) = &c.label {
                if !c.external { return None; }
                if let Some(file) = files.iter().find(|f| subs::external_label(path, f) == *label) {
                    return Some(file.clone());
                }
            }
        }
        subs::preferred_external(path, files, language)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Profile {
    pub audio: Option<Choice>,
    pub subtitles: Option<Choice>,
    pub picture: Option<Picture>,
    pub dsp: Option<DspParams>,
}

pub struct Active {
    pub key: String,
    pub picture: Picture,
    pub languages: subs::Languages,
    pub dsp: DspParams,
    pub bypass: bool,
    pub pending_audio: Option<usize>,
    pub pending_sub: Option<SubSel>,
}

impl App {
    pub fn leave_series(&mut self) {
        if let Some(active) = self.active_series.take() {
            active.picture.apply(&mut self.settings, &mut self.enhance);
            self.languages = active.languages;
            self.dsp = active.dsp;
            self.dsp_bypass = active.bypass;
        }
    }

    pub fn enter_series(&mut self, path: &str) {
        self.leave_series();
        let Some(key) = series_key(path, &self.catalog.sources) else { return };
        let profile = self.series.get(&key);
        self.active_series = Some(Active {
            key, picture: Picture::from(&self.settings, self.enhance), languages: self.languages,
            dsp: self.dsp.clone(), bypass: self.dsp_bypass, pending_audio: None, pending_sub: None,
        });
        let Some(p) = profile else { return };
        if let Some(v) = &p.picture { v.apply(&mut self.settings, &mut self.enhance); }
        if let Some(d) = &p.dsp {
            self.dsp = DspParams {
                eq: d.eq.map(|x| x.clamp(-12.0, 12.0)), bass: d.bass.clamp(0.0, 12.0),
                dialogue: d.dialogue.clamp(0.0, 1.0), surround: d.surround.clamp(0.0, 1.0),
                night: d.night, leveler: d.leveler,
            };
            self.dsp_bypass = false;
        }
        if let Some(a) = &p.audio { self.languages.audio = a.name(); }
        if let Some(s) = &p.subtitles { self.languages.subtitles = s.name(); }
    }

    pub fn remember_picture(&mut self) {
        if let Some(active) = &self.active_series {
            self.series.entry(active.key.clone()).or_default().picture = Some(Picture::from(&self.settings, self.enhance));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episodes_share_a_key_across_seasons_but_never_across_shows_or_movie_libraries() {
        let sources = [
            library::Source { name: "series".into(), path: r"Z:\media\shows".into(), kind: library::Kind::Shows },
            library::Source { name: "movies".into(), path: r"Z:\media\movies".into(), kind: library::Kind::Movies },
        ];
        let key = |file| series_key(file, &sources);
        let expected = Some(r"z:\media\shows\north".into());
        assert_eq!(key(r"Z:\media\Shows\North\Season 01\S01E02.mkv"), expected);
        assert_eq!(key(r"Z:\media\shows\North\S02\03.mkv"), expected);
        assert_eq!(key(r"Z:\media\shows\North\03\02.mkv"), expected);
        assert_eq!(key(r"Z:\media\shows\North\Specials\01.mkv"), expected);
        assert_ne!(key(r"Z:\media\shows\South\Season 01\S01E02.mkv"), expected);
        assert_ne!(key(r"Z:\media\shows\North.S01E01.mkv"), key(r"Z:\media\shows\South.S01E01.mkv"));
        assert_eq!(key(r"Z:\media\movies\North.S01E01.mkv"), None);
        assert_eq!(key(r"Z:\media\movies2\Movie (2024).mkv"), None);
        assert_eq!(key("https://example.invalid/Show.S01E02.mkv"), None);
    }

    #[test]
    fn selected_track_follows_label_then_language_not_the_previous_stream_number() {
        let english = subs::TrackFlags { language: Some("English"), ..Default::default() };
        let chosen = Choice::embedded(&(1, "English (5.1)".into(), english));
        let tracks = [
            (1, "Japanese".into(), subs::TrackFlags { language: Some("Japanese"), ..Default::default() }),
            (2, "English (stereo)".into(), english),
            (4, "English (5.1)".into(), english),
        ];
        assert_eq!(Choice::select(Some(&chosen), &tracks, chosen.name()), Some(4));
        assert_eq!(Choice::select(Some(&chosen), &tracks[..2], chosen.name()), Some(2));
        assert_eq!(Choice::select(Some(&chosen), &tracks, "Off"), None);
        let files = ["02.id.srt".into(), "02.en.srt".into()];
        let sidecar = Choice::external("01.mkv", "01.en.srt").unwrap();
        assert_eq!(Choice::sidecar(Some(&sidecar), "02.mkv", &files, sidecar.name()).as_deref(), Some("02.en.srt"));
        assert_eq!(Choice::sidecar(Some(&chosen), "02.mkv", &files, "English"), None);
        assert_eq!(Choice::sidecar(Some(&Choice::language("Off")), "02.mkv", &files, "Off"), None);
    }
}
