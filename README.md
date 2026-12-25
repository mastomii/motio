<div align="center">
<br />
<img src="assets/mark256.png" width="96" alt="" />

# Motio

**A fast, GPU-first video player for Windows that plays everything at 60 fps.**

**[Download](#download)** &nbsp;·&nbsp; **[Features](#features)** &nbsp;·&nbsp; **[Screenshots](#screenshots)** &nbsp;·&nbsp; **[Shortcuts](#keyboard-shortcuts)** &nbsp;·&nbsp; **[Build](#building-from-source)**

<br />

<img src="docs/screenshots/player.png" width="900" alt="Motio playing Big Buck Bunny, with the seek bar and playback controls along the bottom" />

</div>

<br />

Motio is one Rust program built on [FFmpeg](https://ffmpeg.org), [wgpu](https://wgpu.rs) and
[egui](https://github.com/emilk/egui). Films are made at 24 frames per second; Motio fills in the
frames between them in real time with the [RIFE](https://github.com/hzwer/Practical-RIFE) neural
network, so pans and motion look as smooth as your display allows, even for 4K HDR. Everything it
needs ships with it: no codec packs, no FFmpeg install, no runtime to set up.

https://github.com/user-attachments/assets/0af4aa6f-d82a-4246-bcd5-5086b78ff963

<div align="center">
<sub>The same seconds twice: the original 24 fps above, Motio at 60 fps below, at full speed and
then slowed to 40%. The 60 fps half was rendered with Motio's own interpolation, the same RIFE
network and full-size warp the player runs. Best on a 60 Hz or faster display
(<a href="docs/demo.mp4">download the MP4</a>).<br />
Footage: <i>Big Buck Bunny</i> © Blender Foundation, <a href="https://peach.blender.org">peach.blender.org</a>, CC BY 3.0.</sub>
</div>

## Features

- **Real-time frame interpolation** - RIFE v4.26 on the GPU through ONNX Runtime and DirectML.
  The network only works out the motion on a small copy of each frame; the in-between frames are
  then built at full resolution in a shader, so they stay as sharp as the real ones. Scene cuts
  show real frames instead of a blend. Plays at your display's refresh rate or a rate you pick.
  NVIDIA Optical Flow (`fruc_vulkan`) takes over if RIFE can't load.
- **Hardware decoding** - Vulkan Video decoding of H.264, HEVC, AV1 and more, with HDR10 tone
  mapped to your SDR display.
- **Enhancement** - high-quality GPU scaling (EWA Lanczos and friends), debanding, adaptive
  sharpening and picture presets (Natural, Vivid, Cinema, Bright, Soft), with brightness,
  contrast, saturation, gamma and hue. Press **B** to compare with the original.
- **Sound** - a 10-band equalizer with presets, dialogue boost, night mode, a volume leveler and
  virtual surround, all applied live, with a spectrum of what you hear.
- **Subtitles** - embedded and external SRT, ASS, VTT and PGS, with your own font, size, colour,
  outline and position, a delay control, and **auto-sync** that lines a subtitle file up with the
  speech.
- **Made for watching** - resume where you left off, the next file in the folder plays on its own,
  TV episode intros are detected automatically so a **Skip intro** button appears during them,
  and replay starts the video over when it finishes. Pick a window size (Real size, 720p, 1080p,
  1440p or 2160p) from the view or right-click menu, keep playback speed with pitch kept, choose
  audio and subtitle tracks, keep the video's shape when you resize it, use a mini player, stay
  always on top, take screenshots and open URLs. The title bar uses macOS-style window buttons.
- **Standalone** - FFmpeg 9.1, ONNX Runtime and the model are bundled and the C runtime is linked
  statically. Nothing to install besides a GPU driver.

## Screenshots

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/settings-video.png" alt="The video settings panel: frame interpolation, enhancement and picture controls" />
      <p align="center"><sub><b>Video</b> - interpolation, enhancement and picture</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/settings-audio.png" alt="The audio settings panel: spectrum, equalizer and effects" />
      <p align="center"><sub><b>Audio</b> - equalizer, effects and spectrum</sub></p>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/screenshots/home.png" width="70%" alt="Motio's start screen with a recently played file" />
      <p align="center"><sub><b>Start screen</b> - continue watching, or drop a file</sub></p>
    </td>
  </tr>
</table>

## Download

Get the latest build from [Releases](https://github.com/mastomii/motio/releases):

- **`motio-<version>-setup.exe`** - installer. Installs for your account without admin rights
  (or for everyone if you choose) and can add Motio to "Open with" for video files without
  changing your default player.
- **`motio-<version>-windows-x64-portable.zip`** - unzip anywhere and run `motio.exe`.

`SHA256SUMS.txt` lists the checksums of both.

### Requirements

- Windows 10 or 11, 64-bit.
- A GPU whose driver supports Vulkan Video decoding (current NVIDIA, AMD and Intel drivers do).
  Interpolation and enhancement use it; without it Motio still plays, decoding on the CPU.
- Frame interpolation of 4K video is demanding. It was developed and measured on an NVIDIA
  RTX 3090, where RIFE takes about 9 ms per frame at 4K; slower GPUs drop to a smaller network
  automatically. Reports from other hardware are welcome.

## Using Motio

Open a file from the start screen, drag one onto the window, or start Motio with it:

```
motio.exe video.mkv
motio.exe video.mkv --start 90     # start at 1:30
motio.exe video.mkv --fps 120      # interpolate to 120 fps instead of the display rate
motio.exe video.mkv --no-interp    # play the source frame rate
motio.exe video.mkv --no-enhance   # skip GPU scaling and enhancement
```

Move the mouse to show the controls; they hide again on their own. Right-click the video for the
menu (including **Window size** presets), double-click for fullscreen, and use the mouse wheel for
volume (5% a notch). Settings live in `%APPDATA%\Motio\motio.ini`.

### Keyboard shortcuts

| Key | Action | Key | Action |
|---|---|---|---|
| Space | Play, pause | I | Frame interpolation on/off |
| ← → | Seek 5 s (Ctrl: 30 s) | E | Enhancement on/off |
| ↑ ↓ | Volume | B | Compare with the original |
| M | Mute | Ctrl+P | Video settings |
| [ ] Backspace | Slower, faster, normal speed | Tab | Statistics |
| C / A | Cycle subtitles / audio tracks | F, F11 | Fullscreen |
| Z X | Subtitle delay | Ctrl+M | Mini player |
| Home, S | Go to start, stop | T | Always on top |
| PgUp PgDn, N | Previous, next file | Ctrl+S | Screenshot |
| 1 - 9 | Open a recent file | Ctrl+O / Ctrl+U | Open file / URL |
| F1 | All shortcuts | Esc | Leave fullscreen |

## How it works

```
demux ─▶ audio: decode ─▶ resample ─▶ effects ─▶ WASAPI                    (the master clock)
     └─▶ video: Vulkan decode ─▶ libplacebo (scale, deband, tone-map, sharpen, colour)
              ─▶ RIFE: motion + blend mask at ≤ 832 px for each in-between frame
              ─▶ wgpu: in-between built at full size from the two real frames ─▶ present at vsync
```

- `src/media.rs` runs demuxing, decoding and the FFmpeg filter graphs; `src/media/rife.rs` the
  interpolation stage and `src/warp.wgsl` the full-size warp; `src/render.rs` presents frames.
- `src/audio.rs` and `src/dsp.rs` play the sound and run the equalizer and effects;
  `src/subs.rs` and `src/sync.rs` handle subtitles and auto-sync; `src/ui.rs` is the interface.
- If a GPU stage fails, Motio steps down by itself: without enhancement, then without
  interpolation.

Environment variables for testing: `MOTIO_INTERP=fruc` (use NVIDIA Optical Flow),
`MOTIO_RIFE_W=<px>` (RIFE network width, default 832), `MOTIO_TITLE_STATS=1` (statistics in the
window title) and `RUST_LOG=motio=debug` (logs to stderr).

## Building from source

You need Rust (MSVC toolchain), Visual Studio Build Tools with the Windows SDK, and LLVM (for
`libclang`, used by the FFmpeg bindings at build time; expected in `C:\Program Files\LLVM`).

```powershell
git clone https://github.com/mastomii/motio
cd motio
powershell -ExecutionPolicy Bypass -File scripts\fetch-deps.ps1   # FFmpeg 9.1 + ONNX Runtime into vendor\
cargo run --release -- path\to\video.mkv
```

`scripts\fetch-deps.ps1` downloads the LGPL FFmpeg build from
[BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds) and ONNX Runtime with DirectML
from PyPI. The RIFE model is in the repository (`vendor/rife`); `tools/rife_flow_export.py`
shows how it was made from the original network.

To build the installer and the portable zip as the release does (needs
[Inno Setup 6](https://jrsoftware.org/isinfo.php)):

```powershell
powershell -ExecutionPolicy Bypass -File packaging\package.ps1
```

Pushing a tag such as `v0.2.0` runs the same build on GitHub Actions and puts both downloads in
a draft release.

## License

Motio is MIT licensed, see [LICENSE](LICENSE). It bundles FFmpeg (LGPL), ONNX Runtime and the
RIFE weights (MIT), and the Outfit and Quicksand fonts (OFL); see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
