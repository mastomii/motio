<div align="center">
<br />
<img src="assets/mark256.png" width="96" alt="" />

# Motio

**A Windows video player with a local movie and TV library and real-time GPU frame interpolation.**

**[Website](https://motio.ship.ai.id/)** &nbsp;·&nbsp; **[Download](#download)** &nbsp;·&nbsp; **[Features](#features)** &nbsp;·&nbsp; **[Screenshots](#screenshots)** &nbsp;·&nbsp; **[Shortcuts](#keyboard-shortcuts)** &nbsp;·&nbsp; **[Build](#building-from-source)**

**[New in v0.3.1](docs/release-notes/v0.3.1.md)**<br />
Sync embedded text subtitles to the selected audio track without extracting a subtitle file.

**[New in v0.3.0](docs/release-notes/v0.3.0.md)**<br />
Browse your local movies and TV shows in a [library](#creating-a-library) with posters and silent previews.<br />
Open one video and Motio builds a [folder playlist](#navigating-videos) in natural order (episode 2 before 10).

<img src="docs/screenshots/player.png" width="900" alt="Motio playing Big Buck Bunny, with the seek bar and playback controls along the bottom" />

</div>

<br />

Motio is one Rust program built on [FFmpeg](https://ffmpeg.org), [wgpu](https://wgpu.rs) and
[egui](https://github.com/emilk/egui). It uses the [RIFE](https://github.com/hzwer/Practical-RIFE)
neural network to generate frames between the originals, for example when watching a 24 fps
film on a 60 Hz display. The codecs, runtime and model ship with the player.

https://github.com/user-attachments/assets/0af4aa6f-d82a-4246-bcd5-5086b78ff963

<div align="center">
<sub>The same seconds twice: the original 24 fps above, Motio at 60 fps below, at full speed and
then slowed to 40%. The 60 fps half was rendered with Motio's own interpolation, the same RIFE
network and full-size warp the player runs. Best on a 60 Hz or faster display
(<a href="docs/demo.mp4">download the MP4</a>).<br />
Footage: <i>Big Buck Bunny</i> © Blender Foundation, <a href="https://peach.blender.org">peach.blender.org</a>, CC BY 3.0.</sub>
</div>

## Features

- **Library** - browse Recently added, Watchlist and Collections, search by title or year,
  and choose a movie version, season, episode or chapter. Motio uses local artwork and NFO
  files by default. TMDB lookup is optional.
- **Playlists** - open a folder or select several files. See durations, jump to another file,
  add or remove items, shuffle, or repeat one file or the whole list.
- **Playback** - resume local videos, skip detected intros, jump to chapters or saved bookmarks,
  loop a section and step through frames. Open URLs, change speed with pitch preserved, take
  screenshots or switch to the always-on-top mini player.
- **Frame interpolation** - RIFE v4.26 estimates motion on smaller frames through ONNX Runtime
  and DirectML. A shader builds the intermediate frames at full size. Detected scene cuts use
  the original frames.
- **Video** - Vulkan Video decoding for supported formats, automatic deinterlacing, HDR10 and HLG
  tone mapping to SDR, GPU scaling, rotation, zoom and crop. **Natural** starts with neutral
  colours, sharpening and debanding off. Try **Vivid**, **Cinema**, **Bright** or **Soft**,
  then press **B** to compare with the original.
- **Sound** - start with **Original** or choose **Cinema**, **Dialogue**, **Night** or **Music**.
  Adjust the 10-band equalizer, dialogue boost, volume leveler and virtual surround. Bypass
  effects to compare, choose an output device or adjust audio delay by up to ±2 seconds.
- **Tracks** - set preferred audio and subtitle languages, including **Off** and **Forced only**
  for subtitles. Adjust subtitle styling and delay, or use **Sync to audio** with an external
  subtitle file or an embedded text track (SRT, ASS, VTT). Sync uses the selected audio track
  and never modifies the video. Bitmap subtitles such as PGS support manual delay.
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

Get the [latest Windows release](https://github.com/mastomii/motio/releases/latest).

- **`motio-<version>-setup.exe`** - installer. Installs for your account without admin rights
  (or for everyone if you choose) and can add Motio to "Open with" for video files without
  changing your default player.
- **`motio-<version>-windows-x64-portable.zip`** - unzip anywhere and run `motio.exe`.

`SHA256SUMS.txt` lists the checksums of both.

### Requirements

- Windows 10 or 11, 64-bit.
- Interpolation and enhancement require a compatible Vulkan GPU and driver. Motio can fall back
  to CPU decoding when Vulkan Video cannot decode the source format.

## Using Motio

Open a file from the start screen, drag one onto the window, or start Motio with it:

```
motio.exe video.mkv
motio.exe video.mkv --start 90     # start at 1:30
motio.exe video.mkv --fps 120      # interpolate to 120 fps instead of the display rate
motio.exe video.mkv --no-interp    # play the source frame rate
motio.exe video.mkv --no-enhance   # skip GPU scaling and enhancement
```

Move the mouse to show the controls. Right-click for playback shortcuts, double-click for
fullscreen and scroll for volume (5% a notch). Open **Settings** with the sliders button
at the top right or **Ctrl+P**. In narrow windows, **Menu** contains File, Playback, View
and Help. Motio uses `motio.ini` next to `motio.exe` if present, otherwise
`%APPDATA%\Motio\motio.ini`.

### Creating a library

Open **Library** from Home or the **File** menu. Choose **Create library**, pick **Movies**
or **Series / TV Shows**, then select a local folder or mapped drive. Repeat for other
folders. Use the folder selector to switch libraries.

- **Movies** groups files such as `Film (2024) - 1080p.mkv` and `Film (2024) - 4K.mkv`
  in the same folder. Open the poster to choose a version.
- **Series / TV Shows** recognises layouts such as `Show/Season 01/S01E02.mkv`.
  Select a season and episode to start playback. Chapters appear when embedded in the file.

Hover over a poster for a short silent preview. Open a title to see the available version,
video and audio formats, or add it to **Watchlist**. Collections come from the movie NFO
`<set>` or `<set><name>` field. Rows with no titles stay hidden.

Motio reads local NFO metadata, `poster.jpg`, `fanart.jpg` and episode images such as
`S01E02-thumb.jpg`. For missing artwork, it compares up to three frames from the video.
Library snapshots and generated stills are cached in `%LOCALAPPDATA%\Motio\Cache`.
On restart, cached titles appear while a worker checks directory entries and reads changed
NFO files. Use **••• → Refresh library** after changing files during a session.
**Remove library** disconnects the folder and leaves its files in place.

For optional online artwork and metadata, open **Settings → Library** and save a
[TMDB API key or read access token](https://developer.themoviedb.org/docs/authentication-application).
Motio looks up missing data by title and year, preserves local artwork and metadata,
and caches matches. **Replace** and **Remove** take effect without restarting.

Windows protects the saved credential for your account in `%LOCALAPPDATA%\Motio\tmdb.dpapi`.
It stays out of the portable folder. If you remove the saved credential, Motio falls back to
`MOTIO_TMDB_TOKEN` when set. Unset that variable and restart to return to local-only mode.

### Watching without interruptions

- **View → Distraction-free mode** hides routine playback notices, idle progress and the
  floating intro button. Subtitles, errors and controls remain available.
- **Settings → Video → Ambient light** uses the colours at the edges of the picture to light unused
  screen space. **View → Rotate, zoom & crop → Crop → Auto remove black bars** detects
  stable black borders inside the video. These options are saved independently.
- Motio remembers your audio and subtitle choices, picture settings and sound profile for each series.

### Navigating videos

Drop a folder onto Motio or choose **File → Open folder** to play from the first video.
To queue just the files you want, press **Ctrl+O** and select several videos.
Use **File → Add to playlist** to add more while watching.

With multiple videos, use **Previous** and **Next** beside the playback controls. Click
**Playlist** above the timeline to see file names, durations and the current video.
Select a row to play it or press **Esc** to close the panel.

**Playback → Auto-play next file** is on by default. Motio checks the next local file in
the last five seconds of playback and starts decoding it when the current video ends.
The playlist lasts for the session. Libraries and local bookmarks survive a restart.
Seeking, frame stepping and A–B loops require a seekable source.

### Comparing presets

Open **Settings → Video → Picture → Preset**. **Vivid** adds colour and sharpness, **Cinema** darkens
midtones and reduces saturation, **Bright** lifts midtones, and **Soft** reduces contrast
and smooths colour bands. Vivid and Soft turn on Enhancement for sharpening and debanding.
Press **B** to compare with the original picture.

In **Settings → Audio**, select a **Profile** to replace the EQ and effects together.
**Cinema** brings dialogue forward, **Music** adds warmth, **Dialogue** reduces low-end
rumble and **Night** reduces sudden volume changes. The **Equalizer** preset changes only
the ten bands. Use **Bypass audio effects** to compare without losing your settings.
Reselecting a picture preset or audio profile leaves its comparison mode.

### Interpolation quality

By default Motio targets the display refresh rate. **Auto** starts with a RIFE input width of
up to 832 pixels, lowers it under load and raises it again when there is room. If interpolation
still falls behind at the minimum width, Motio plays the original frames for eight seconds
before trying again. **Fast**, **Balanced** and **Best** cap the width at 512, 640 and 832
pixels respectively.

Interpolation skips late frames and turns off above 1× speed. If RIFE cannot load, Motio tries
NVIDIA Optical Flow (`fruc_vulkan`) where available. Press **Tab** to check playback statistics.

### Keyboard shortcuts

| Key | Action | Key | Action |
|---|---|---|---|
| Space | Play, pause or replay | I | Frame interpolation on/off |
| ← → | Seek 5 s (Ctrl: 30 s) | E | Enhancement on/off |
| ↑ ↓ | Volume | B | Compare with the original |
| M | Mute | Ctrl+P | Settings |
| [ ] Backspace | Slower, faster, normal speed | Tab | Statistics |
| C / A | Cycle subtitles / audio tracks | F, F11 | Fullscreen |
| Z / X | Subtitle delay −0.1 s / +0.1 s | Ctrl+M | Mini player |
| Home, S | Go to start, stop | T | Always on top |
| PgUp / PgDn or N | Previous / next file | Ctrl+S | Screenshot |
| , / . | Step back / forward one frame | Ctrl+G | Go to time |
| L | Set loop start, end, then clear | Ctrl+B | Add local bookmark |
| 1 - 9 | Open a recent file | Ctrl+O / Ctrl+U | Open file / URL |
| Ctrl+W / Ctrl+Q | Close file / quit | Esc | Cancel opening, close menu or panel, exit fullscreen |
| F1 | Show shortcuts | Enter | Retry after a file fails to open |

Media keys also work while the player has focus.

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
- If a GPU stage fails to start, Motio retries with enhancement or interpolation disabled,
  keeping the other stage active where possible.

Environment variables for testing: `MOTIO_INTERP=fruc` (use NVIDIA Optical Flow),
`MOTIO_RIFE_W=<px>` (override the RIFE width cap), `MOTIO_TITLE_STATS=1` (statistics in the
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

Pushing a tag such as `v0.3.0` runs the same build on GitHub Actions and puts both downloads in
a draft release.

## License

Motio is MIT licensed, see [LICENSE](LICENSE). It bundles FFmpeg (LGPL), ONNX Runtime and the
RIFE weights (MIT), and the Outfit and Quicksand fonts (OFL); see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
