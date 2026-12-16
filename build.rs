//! Copies the bundled FFmpeg DLLs next to the built executable so `cargo run`
//! works without any FFmpeg installed on the system, and embeds the Motio icon
//! so Explorer, shortcuts and the taskbar show it for the exe itself.

use std::path::PathBuf;

fn main() {
    embed_icon();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let bin = manifest.join("vendor").join("ffmpeg").join("bin");
    println!("cargo:rerun-if-changed=vendor/ffmpeg/bin");

    // OUT_DIR lives somewhere under target/<profile>/build/...; the exe goes in
    // target/<profile>. Walk up to the `build` dir rather than assuming a depth
    // (the layout differs between Cargo versions).
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let profile_dir = out
        .ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(|p| p.parent())
        .expect("target profile dir")
        .to_path_buf();

    // RIFE: ONNX Runtime, DirectML and the model. Optional — without them the
    // player interpolates with optical flow.
    let rife = manifest.join("vendor").join("rife");
    println!("cargo:rerun-if-changed=vendor/rife");
    let Ok(entries) = std::fs::read_dir(&bin) else {
        panic!("bundled FFmpeg not found at {} — see README", bin.display());
    };
    let rife_files = std::fs::read_dir(&rife).into_iter().flatten();
    for e in entries.chain(rife_files).flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("dll") || x.eq_ignore_ascii_case("onnx")) {
            let dst = profile_dir.join(p.file_name().unwrap());
            let stale = std::fs::metadata(&dst)
                .and_then(|d| Ok(d.len() != e.metadata()?.len()))
                .unwrap_or(true);
            if stale {
                std::fs::copy(&p, &dst).expect("copy ffmpeg dll");
            }
        }
    }
}

/// Compiles `assets/motio.ico` into a Windows resource with the SDK's rc.exe
/// and links it into the binary. Missing SDK = build without the file icon
/// (the window still sets its own icon at runtime).
fn embed_icon() {
    println!("cargo:rerun-if-changed=assets/motio.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let Some(rc) = find_rc() else {
        println!("cargo:warning=rc.exe not found (Windows SDK); motio.exe will have no file icon");
        return;
    };
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let ico = manifest.join("assets").join("motio.ico");
    let rc_file = out.join("motio.rc");
    let res = out.join("motio.res");
    let ico_path = ico.display().to_string().replace('\\', "\\\\");
    std::fs::write(&rc_file, format!("1 ICON \"{ico_path}\"\n")).unwrap();
    let ok = std::process::Command::new(&rc)
        .args(["/nologo", "/fo"])
        .arg(&res)
        .arg(&rc_file)
        .status()
        .is_ok_and(|s| s.success());
    if ok {
        println!("cargo:rustc-link-arg-bins={}", res.display());
    } else {
        println!("cargo:warning=rc.exe failed; motio.exe will have no file icon");
    }
}

/// Newest rc.exe from the installed Windows 10/11 SDKs.
fn find_rc() -> Option<PathBuf> {
    let arch = if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") { "arm64" } else { "x64" };
    let kits = PathBuf::from(std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into()))
        .join("Windows Kits")
        .join("10")
        .join("bin");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("10.")))
        .collect();
    versions.sort();
    versions.into_iter().rev().map(|v| v.join(arch).join("rc.exe")).find(|p| p.exists())
}
