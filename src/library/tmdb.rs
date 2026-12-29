//! Opt-in metadata on the library worker. Only a title and optional year
//! go to TMDB. The CDN never receives API credentials.
use super::{token::Authorization, Kind, Listing, Source, Title};
use serde::{Deserialize, Serialize};
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

#[derive(Deserialize)]
struct Search {
    results: Vec<Hit>,
}

#[derive(Deserialize, Serialize)]
struct Hit {
    #[serde(alias = "name")]
    title: String,
    #[serde(alias = "original_name")]
    original_title: Option<String>,
    #[serde(alias = "first_air_date")]
    release_date: Option<String>,
    overview: Option<String>,
    poster_path: Option<String>,
    backdrop_path: Option<String>,
}

fn year(date: &str) -> &str {
    date.get(..4).filter(|s| s.bytes().all(|b| b.is_ascii_digit())).unwrap_or("")
}

fn best_match(search: Search, title: &Title) -> Option<Hit> {
    let normalize = |s: &str| s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let name = normalize(&title.name);
    let wanted = year(&title.year);
    // Avoid attaching an unrelated poster to a fuzzy match or a remake.
    let mut matches = search.results.into_iter().filter(|hit| {
        (wanted.is_empty() || year(hit.release_date.as_deref().unwrap_or("")) == wanted)
            && (normalize(&hit.title) == name
                || hit.original_title.as_deref().is_some_and(|s| normalize(s) == name))
    });
    let hit = matches.next()?;
    matches.next().is_none().then_some(hit)
}

fn image_file(path: &str) -> Option<&str> {
    let file = path.strip_prefix('/')?;
    let id = file.strip_suffix(".jpg")?;
    (!id.is_empty() && id.len() <= 96 && id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-')))
        .then_some(file)
}

fn lookup_path(root: &Path, endpoint: &str, title: &Title) -> PathBuf {
    let mut hash = DefaultHasher::new();
    (&title.name, year(&title.year)).hash(&mut hash);
    root.join(format!("{endpoint}-{:016x}.json", hash.finish()))
}

fn save(path: &Path, bytes: &[u8]) -> bool {
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&temp, bytes).and_then(|_| fs::rename(temp, path)).is_ok()
}

struct Client<'a> {
    agent: ureq::Agent,
    authorization: Authorization,
    root: PathBuf,
    cancel: &'a AtomicBool,
    online: bool,
    last: Option<Instant>,
}

impl Client<'_> {
    fn fetch(&mut self, request: ureq::RequestBuilder<ureq::typestate::WithoutBody>, limit: u64) -> Option<Vec<u8>> {
        if !self.online || self.cancel.load(Ordering::Relaxed) { return None; }
        if let Some(last) = self.last {
            std::thread::sleep(Duration::from_millis(150).saturating_sub(last.elapsed()));
        }
        if self.cancel.load(Ordering::Relaxed) { return None; }
        self.last = Some(Instant::now());
        match request.call().and_then(|mut response| response.body_mut().with_config().limit(limit).read_to_vec()) {
            Ok(bytes) => Some(bytes),
            Err(ureq::Error::StatusCode(404)) => None,
            Err(_) => {
                // Avoid retrying a bad token, offline connection, or rate limit
                // for every title. Continue displaying local and cached data.
                self.online = false;
                log::warn!("TMDB unavailable. Using cached metadata for the rest of this scan.");
                None
            }
        }
    }

    fn lookup(&mut self, kind: Kind, title: &Title) -> Option<Hit> {
        let (endpoint, year_key) = match kind {
            Kind::Movies => ("movie", "primary_release_year"),
            Kind::Shows => ("tv", "first_air_date_year"),
        };
        let date = year(&title.year);
        let path = lookup_path(&self.root, endpoint, title);
        // Cache misses as well, so unmatched files don't generate a request
        // on each launch. Keep stale matches usable during an outage.
        let cached = fs::read(&path).ok().and_then(|v| serde_json::from_slice::<Option<Hit>>(&v).ok());
        let age = fs::metadata(&path).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
        if cached.is_some() && age.is_some_and(|d| d < Duration::from_secs(7 * 86400)) {
            return cached.flatten();
        }
        let request = self.agent.get(format!("https://api.themoviedb.org/3/search/{endpoint}"));
        let mut request = match &self.authorization {
            Authorization::ApiKey(key) => request.query("api_key", key),
            Authorization::Bearer(header) => request.header("Authorization", header.clone()),
        }.query("query", &title.name);
        if !date.is_empty() { request = request.query(year_key, date); }
        let Some(search) = self.fetch(request, 512 * 1024).and_then(|v| serde_json::from_slice(&v).ok()) else {
            return cached.flatten();
        };
        let hit = best_match(search, title);
        if let Ok(json) = serde_json::to_vec(&hit) { save(&path, &json); }
        hit
    }

    fn artwork(&mut self, size: &str, remote: Option<&str>) -> Option<String> {
        let file = image_file(remote?)?;
        let path = self.root.join(format!("{size}-{file}"));
        if !path.is_file() {
            let request = self.agent.get(format!("https://image.tmdb.org/t/p/{size}/{file}"));
            let bytes = self.fetch(request, 4 * 1024 * 1024)?;
            if !bytes.starts_with(&[0xff, 0xd8, 0xff]) || !save(&path, &bytes) { return None; }
        }
        path.to_str().map(str::to_owned)
    }

    fn fill(&mut self, kind: Kind, title: &mut Title) -> bool {
        if title.name.len() > 256 || title.name.contains(['/', '\\']) || title.name.chars().any(char::is_control)
            || !title.name.chars().any(char::is_alphanumeric)
            || (!title.plot.is_empty() && !title.year.is_empty() && title.poster.is_some() && title.backdrop.is_some())
        {
            return false;
        }
        let Some(hit) = self.lookup(kind, title) else { return false };
        if title.year.is_empty() { title.year = year(hit.release_date.as_deref().unwrap_or("")).into(); }
        if title.plot.is_empty() { title.plot = hit.overview.unwrap_or_default(); }
        if title.poster.is_none() { title.poster = self.artwork("w500", hit.poster_path.as_deref()); }
        if title.backdrop.is_none() { title.backdrop = self.artwork("w1280", hit.backdrop_path.as_deref()); }
        true
    }
}

pub(super) fn enrich(
    source: &Source, listing: &mut Listing, authorization: Authorization,
    cancel: &AtomicBool, mut publish: impl FnMut(&Listing),
) {
    let Some(root) = super::cache_dir() else { return };
    let root = root.join("tmdb");
    if cancel.load(Ordering::Relaxed) || fs::create_dir_all(&root).is_err() { return; }
    let tls = TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build();
    let agent = ureq::Agent::config_builder().tls_config(tls).https_only(true)
        .max_redirects(0).timeout_global(Some(Duration::from_secs(6))).build().new_agent();
    let mut client = Client { agent, authorization, root, cancel, online: true, last: None };
    let mut last_update = Instant::now();
    for index in 0..listing.titles.len() {
        if cancel.load(Ordering::Relaxed) { return; }
        if client.fill(source.kind, &mut listing.titles[index]) && last_update.elapsed() >= Duration::from_secs(2) {
            publish(listing);
            last_update = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_api_search_receives_the_key_or_sensitive_bearer_header() {
        const KEY: &str = "0123456789ABCDEF0123456789abcdef";
        // Return fixture responses directly, before the network transport.
        fn intercept(req: ureq::http::Request<ureq::SendBody>, _: ureq::middleware::MiddlewareNext)
            -> Result<ureq::http::Response<ureq::Body>, ureq::Error>
        {
            assert_eq!(req.uri().scheme_str(), Some("https"));
            let header = req.headers().get("Authorization");
            let body = if req.uri().host() == Some("api.themoviedb.org") {
                let query = req.uri().query().unwrap();
                if req.uri().path() == "/3/search/movie" {
                    assert!(query.contains(&format!("api_key={KEY}")) && header.is_none());
                } else {
                    assert_eq!(req.uri().path(), "/3/search/tv");
                    assert!(!query.contains("api_key") && !query.contains("fixture-token"));
                    let header = header.unwrap();
                    assert!(header.is_sensitive() && header == "Bearer fixture-token");
                }
                br#"{"results":[{"title":"Example","poster_path":"/fixture.jpg"}]}"#.to_vec()
            } else {
                assert_eq!(req.uri().host(), Some("image.tmdb.org"));
                assert!(header.is_none() && req.uri().query().is_none());
                vec![0xff, 0xd8, 0xff]
            };
            Ok(ureq::http::Response::new(ureq::Body::builder().data(body)))
        }

        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("motio-tmdb-auth-{nonce}"));
        fs::create_dir(&root).unwrap();
        for (kind, value, endpoint) in [(Kind::Movies, KEY, "movie"), (Kind::Shows, "fixture-token", "tv")] {
            let mut client = Client {
                agent: ureq::Agent::config_builder().middleware(intercept).build().new_agent(),
                authorization: Authorization::parse(value).unwrap(), root: root.clone(),
                cancel: &AtomicBool::new(false), online: true, last: None,
            };
            let mut title = Title { name: "Example".into(), ..Default::default() };
            assert!(client.fill(kind, &mut title));
            fs::remove_file(title.poster.as_ref().unwrap()).unwrap();
            fs::remove_file(lookup_path(&root, endpoint, &title)).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn matches_year_and_original_tv_title_without_guessing() {
        let data = r#"{"results":[
            {"name":"The City","original_name":"Kota","first_air_date":"2012-05-06"},
            {"name":"Other","first_air_date":"2020-03-04"},
            {"name":"City","original_name":"Kota","first_air_date":"2020-03-04"}
        ]}"#;
        let lookup = |y: &str| best_match(serde_json::from_str(data).unwrap(), &Title {
            name: "kota".into(), year: y.into(), ..Default::default()
        });
        assert!(lookup("").is_none());
        assert!(lookup("2001").is_none());
        assert_eq!(lookup("2020").unwrap().title, "City");
    }

    #[test]
    fn accepts_only_localizable_cdn_image_names() {
        assert_eq!(image_file("/ABC123.jpg"), Some("ABC123.jpg"));
        for path in ["/../picture.jpg", "/\\picture.jpg", "//host/file.jpg", "https://other/a.jpg", "/file.jpg?q"] {
            assert!(image_file(path).is_none());
        }
    }

    #[test]
    fn offline_movie_cache_fills_only_missing_fields() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("motio-tmdb-{nonce}"));
        fs::create_dir(&root).unwrap();
        let mut title = Title {
            name: "Example".into(), plot: "From local NFO".into(), poster: Some("local.jpg".into()),
            ..Default::default()
        };
        let metadata = lookup_path(&root, "movie", &title);
        let backdrop = root.join("w1280-bg.jpg");
        assert!(save(&metadata, br#"{"title":"Example","overview":"Remote","release_date":"2007-03-01","backdrop_path":"/bg.jpg","poster_path":"/p.jpg"}"#));
        assert!(save(&backdrop, b"cached"));
        let mut client = Client {
            agent: ureq::Agent::new_with_defaults(), authorization: Authorization::parse("offline").unwrap(),
            root: root.clone(), cancel: &AtomicBool::new(false), online: false, last: None,
        };
        assert!(client.fill(Kind::Movies, &mut title));
        assert_eq!(title.year, "2007");
        assert_eq!(title.plot, "From local NFO");
        assert_eq!(title.poster.as_deref(), Some("local.jpg"));
        assert_eq!(title.backdrop.as_deref(), backdrop.to_str());
        fs::remove_file(metadata).unwrap();
        fs::remove_file(backdrop).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
