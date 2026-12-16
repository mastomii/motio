# Downloads the native libraries Motio is built against and ships with into vendor\:
#   vendor\ffmpeg  FFmpeg 9.1, LGPL, shared DLLs + headers + import libs (BtbN/FFmpeg-Builds)
#   vendor\rife    ONNX Runtime 1.24.4 with DirectML (from the onnxruntime-directml wheel on PyPI)
# The RIFE model itself (vendor\rife\rife_v4.26_flow.onnx) is part of the repository.
# Parts that are already there are left alone; -Force downloads them again.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\fetch-deps.ps1 [-Force]

param([switch]$Force)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with the progress bar
$root = Split-Path -Parent $PSScriptRoot
$tmp = Join-Path ([IO.Path]::GetTempPath()) "motio-deps-$PID"
New-Item -ItemType Directory -Force $tmp | Out-Null

# FFmpeg: the 9.1 release branch, rebuilt daily by BtbN. The DLL names (avcodec-63 ...) only change
# with a new major version, so any 9.1 build works.
$ffmpegUrl = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-lgpl-shared-9.1.zip'
# ONNX Runtime: one fixed wheel, checked against PyPI's published SHA-256.
$ortWheel = 'onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl'
$ortSha256 = 'f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614'

try {
    $ff = Join-Path $root 'vendor\ffmpeg'
    if ($Force -or -not (Test-Path (Join-Path $ff 'bin\avcodec-63.dll'))) {
        Write-Host "FFmpeg 9.1 <- $ffmpegUrl"
        $zip = Join-Path $tmp 'ffmpeg.zip'
        Invoke-WebRequest $ffmpegUrl -OutFile $zip
        Expand-Archive $zip (Join-Path $tmp 'ffmpeg')
        $src = Get-ChildItem (Join-Path $tmp 'ffmpeg') -Directory | Select-Object -First 1
        if (Test-Path $ff) { Remove-Item -Recurse -Force $ff }
        New-Item -ItemType Directory -Force (Join-Path $ff 'bin') | Out-Null
        # Only what the build and the player use: DLLs, headers, import libraries, the license.
        Copy-Item (Join-Path $src.FullName 'bin\*.dll') (Join-Path $ff 'bin')
        Copy-Item (Join-Path $src.FullName 'include') $ff -Recurse
        Copy-Item (Join-Path $src.FullName 'lib') $ff -Recurse
        Copy-Item (Join-Path $src.FullName 'LICENSE.txt') $ff
    } else { Write-Host 'FFmpeg: already in vendor\ffmpeg' }

    $rife = Join-Path $root 'vendor\rife'
    if ($Force -or -not (Test-Path (Join-Path $rife 'onnxruntime.dll'))) {
        # Ask PyPI where the wheel lives instead of hard-coding its storage path.
        $meta = Invoke-RestMethod 'https://pypi.org/pypi/onnxruntime-directml/1.24.4/json'
        $ortUrl = ($meta.urls | Where-Object filename -eq $ortWheel).url
        if (-not $ortUrl) { throw "$ortWheel is not on PyPI" }
        Write-Host "ONNX Runtime 1.24.4 (DirectML) <- $ortUrl"
        $whl = Join-Path $tmp 'ort.zip'   # a wheel is a zip
        Invoke-WebRequest $ortUrl -OutFile $whl
        $hash = (Get-FileHash $whl -Algorithm SHA256).Hash.ToLower()
        if ($hash -ne $ortSha256) { throw "${ortWheel}: SHA-256 $hash does not match $ortSha256" }
        Expand-Archive $whl (Join-Path $tmp 'ort')
        $capi = Join-Path $tmp 'ort\onnxruntime\capi'
        New-Item -ItemType Directory -Force $rife | Out-Null
        foreach ($dll in 'onnxruntime.dll', 'onnxruntime_providers_shared.dll', 'DirectML.dll') {
            Copy-Item (Join-Path $capi $dll) $rife -Force
        }
        Copy-Item (Join-Path $tmp 'ort\onnxruntime\LICENSE') (Join-Path $rife 'onnxruntime-LICENSE.txt') -Force
        Copy-Item (Join-Path $tmp 'ort\onnxruntime\ThirdPartyNotices.txt') (Join-Path $rife 'onnxruntime-ThirdPartyNotices.txt') -Force
    } else { Write-Host 'ONNX Runtime: already in vendor\rife' }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host 'Dependencies ready.'
