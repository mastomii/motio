//! TMDB credentials are tied to the current Windows user, outside the
//! portable settings and the disposable library cache.
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use ureq::http::HeaderValue;
use windows_sys::Win32::Foundation::LocalFree;
use windows_sys::Win32::Security::Cryptography::{
    CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Status { Empty, Saved, Environment, Unavailable }

fn file() -> Option<PathBuf> {
    super::app_dir().map(|p| p.join("tmdb.dpapi"))
}

fn valid(value: &str) -> bool {
    !value.is_empty() && value.len() <= 8192 && value.bytes().all(|c| c.is_ascii_graphic())
}

fn dpapi(input: &[u8], encrypt: bool) -> Option<Vec<u8>> {
    let blob = |bytes: &[u8]| CRYPT_INTEGER_BLOB { cbData: bytes.len() as u32, pbData: bytes.as_ptr().cast_mut() };
    let data = blob(input);
    let purpose = blob(b"Motio TMDB");
    let mut out = CRYPT_INTEGER_BLOB::default();
    // DPAPI reads the input blobs synchronously and allocates the result
    // with LocalAlloc. No machine-wide access and no interactive prompts.
    unsafe {
        let ok = if encrypt {
            CryptProtectData(&data, null(), &purpose, null(), null(), CRYPTPROTECT_UI_FORBIDDEN, &mut out)
        } else {
            CryptUnprotectData(&data, null_mut(), &purpose, null(), null(), CRYPTPROTECT_UI_FORBIDDEN, &mut out)
        };
        if ok == 0 || out.pbData.is_null() { return None; }
        let bytes = std::slice::from_raw_parts_mut(out.pbData, out.cbData as usize);
        let result = bytes.to_vec();
        if !encrypt {
            for byte in bytes { std::ptr::write_volatile(byte, 0); }
        }
        LocalFree(out.pbData.cast());
        Some(result)
    }
}

fn resolve(path: Option<&Path>, fallback: impl FnOnce() -> Option<String>) -> (Status, Option<String>) {
    if let Some(path) = path {
        match fs::read(path) {
            Ok(bytes) => {
                let token = dpapi(&bytes, false).and_then(|b| String::from_utf8(b).ok()).filter(|v| valid(v));
                return (if token.is_some() { Status::Saved } else { Status::Unavailable }, token);
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(_) => return (Status::Unavailable, None),
        }
    }
    if let Some(token) = fallback().filter(|v| valid(v.trim())) {
        return (Status::Environment, Some(token));
    }
    (Status::Empty, None)
}

fn current() -> (Status, Option<String>) {
    resolve(file().as_deref(), || {
        if cfg!(test) { None } else { std::env::var("MOTIO_TMDB_TOKEN").ok() }
    })
}

pub fn status() -> Status { current().0 }

// Deliberately no Debug implementation. The v3 key is a query parameter.
pub(super) enum Authorization {
    ApiKey(String),
    Bearer(HeaderValue),
}

impl Authorization {
    pub(super) fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if !valid(value) { return None; }
        if value.len() == 32 && value.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(Self::ApiKey(value.to_owned()));
        }
        let mut header = HeaderValue::from_str(&format!("Bearer {value}")).ok()?;
        header.set_sensitive(true);
        Some(Self::Bearer(header))
    }
}

pub(super) fn authorization() -> Option<Authorization> {
    if cfg!(test) { return None; }
    Authorization::parse(&current().1?)
}

const NO_FOLDER: &str = "Windows local app data is unavailable.";

pub fn save(value: &str) -> Result<(), &'static str> {
    save_to(&file().ok_or(NO_FOLDER)?, value)
}

fn save_to(path: &Path, value: &str) -> Result<(), &'static str> {
    let value = value.trim();
    if !valid(value) { return Err("Enter a TMDB API key or read access token without spaces."); }
    let data = dpapi(value.as_bytes(), true).ok_or("Windows could not protect this token.")?;
    fs::create_dir_all(path.parent().ok_or(NO_FOLDER)?).map_err(|_| NO_FOLDER)?;
    // Replace the working token only after the encrypted file is complete.
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    if fs::write(&temp, data).and_then(|_| fs::rename(&temp, path)).is_err() {
        let _ = fs::remove_file(temp);
        return Err("Could not save the TMDB token.");
    }
    Ok(())
}

pub fn remove() -> Result<(), &'static str> {
    remove_from(&file().ok_or(NO_FOLDER)?)
}

fn remove_from(path: &Path) -> Result<(), &'static str> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(_) => Err("Could not remove the TMDB token."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_settings_override_environment_until_removed() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("motio-tmdb-token-{nonce}"));
        let path = dir.join("tmdb.dpapi");
        let fallback = || Some("fixture-env".to_owned());
        let load = || resolve(Some(&path), fallback);
        assert_eq!(resolve(Some(&path), || None).0, Status::Empty);
        assert_eq!(load().0, Status::Environment);
        save_to(&path, "  fixture-token  ").unwrap();
        let stored = fs::read(&path).unwrap();
        assert!(!stored.windows(b"fixture-token".len()).any(|s| s == b"fixture-token"));
        assert_eq!(load(), (Status::Saved, Some("fixture-token".into())));
        assert!(save_to(&path, "  ").is_err());
        assert!(save_to(&path, "invalid\nvalue").is_err());
        assert_eq!(load().1.as_deref(), Some("fixture-token"));
        save_to(&path, "replacement").unwrap();
        assert_eq!(load().1.as_deref(), Some("replacement"));
        fs::write(&path, b"broken").unwrap();
        assert_eq!(load(), (Status::Unavailable, None));
        remove_from(&path).unwrap();
        assert_eq!(load(), (Status::Environment, Some("fixture-env".into())));
        remove_from(&path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
