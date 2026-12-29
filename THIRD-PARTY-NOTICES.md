# Third-party notices

Motio's own code is under the MIT license (see `LICENSE`). The downloads also ship the
following software and data, each under its own license. Their license texts are in the
`licenses` folder next to `motio.exe`.

| Component | Version | License | Source |
|---|---|---|---|
| FFmpeg (`avcodec`, `avformat`, `avfilter`, `avutil`, `swresample`, `swscale` DLLs) | 9.1, LGPL build | LGPL-3.0-or-later | [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds), source at [ffmpeg.org](https://ffmpeg.org/download.html) |
| ONNX Runtime with DirectML (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `DirectML.dll`) | 1.24.4 | MIT, see its third-party notices | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime), from the `onnxruntime-directml` wheel |
| RIFE v4.26 network weights (`rife_v4.26_flow.onnx`) | 4.26 | MIT | [hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE); ONNX conversion from [AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt/releases/tag/external-models), cut down to its motion outputs by `tools/rife_flow_export.py` |
| Outfit font | | SIL Open Font License 1.1 | [Outfitio/Outfit-Fonts](https://github.com/Outfitio/Outfit-Fonts) |
| Quicksand font | | SIL Open Font License 1.1 | [andrew-paglinawan/QuicksandFamily](https://github.com/andrew-paglinawan/QuicksandFamily) |

FFmpeg is used as separate, unmodified shared libraries, so it can be replaced with another
FFmpeg 9.x LGPL build by swapping the DLLs next to `motio.exe`.

The Rust crates Motio is built from are listed in `Cargo.lock`; each is under its own license
(mostly MIT or Apache-2.0).

This product uses the TMDB API but is not endorsed or certified by TMDB.
The [TMDB logo](https://files.readme.io/29c6fee-blue_short.svg) in About Motio is from
the [TMDB developer site](https://developer.themoviedb.org/docs/faq).

The demo video and screenshots in this repository show *Big Buck Bunny* (© Blender Foundation,
[peach.blender.org](https://peach.blender.org)), licensed under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
