# Builds the release binary and the Windows downloads into dist\:
#   motio-<version>-setup.exe                  installer (Inno Setup 6)
#   motio-<version>-windows-x64-portable.zip   unzip and run
#   SHA256SUMS.txt                             checksums of both
# Both hold the same files: motio.exe, the FFmpeg and ONNX Runtime DLLs, the RIFE model and the
# licenses. Nothing else needs to be installed; the C runtime is linked statically.
# Usage: powershell -ExecutionPolicy Bypass -File packaging\package.ps1 [-SkipBuild] [-NoInstaller]

param([switch]$SkipBuild, [switch]$NoInstaller)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
& (Join-Path $root 'scripts\fetch-deps.ps1')
if (-not $SkipBuild) { cargo build --release --locked; if ($LASTEXITCODE) { exit $LASTEXITCODE } }

$dist = Join-Path $root 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
Get-ChildItem $dist -File | Where-Object { $_.Name -like 'motio-*' -or $_.Name -eq 'SHA256SUMS.txt' } | Remove-Item -Force

# Stage the program folder once; the zip and the installer are both made from it.
$stage = Join-Path $dist 'Motio'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
$lic = Join-Path $stage 'licenses'
New-Item -ItemType Directory -Force $lic | Out-Null
Copy-Item 'target\release\motio.exe' $stage
# avdevice is not used by Motio (nor by the other FFmpeg DLLs), so it is left out.
Get-ChildItem 'vendor\ffmpeg\bin\*.dll' | Where-Object Name -notlike 'avdevice*' | Copy-Item -Destination $stage
# RIFE interpolation: ONNX Runtime, DirectML and the model (without them Motio falls back to optical flow).
Get-ChildItem 'vendor\rife\*' -Include *.dll, *.onnx | Copy-Item -Destination $stage
Copy-Item LICENSE (Join-Path $stage 'LICENSE.txt')
Copy-Item THIRD-PARTY-NOTICES.md (Join-Path $stage 'THIRD-PARTY-NOTICES.md')
Copy-Item 'vendor\ffmpeg\LICENSE.txt' (Join-Path $lic 'FFmpeg-LICENSE.txt')
Copy-Item 'vendor\rife\*.txt' $lic
Copy-Item 'assets\fonts\OFL-*.txt' $lic

$zip = Join-Path $dist "motio-$version-windows-x64-portable.zip"
Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal

if (-not $NoInstaller) {
    $iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw 'Inno Setup 6 not found. Install it with: winget install --id JRSoftware.InnoSetup -e   (or run with -NoInstaller)' }
    & $iscc /Q "/DAppVersion=$version" "/DStage=$stage" "/DOutDir=$dist" packaging\motio.iss
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

Get-ChildItem $dist -File | Where-Object Name -like 'motio-*' | ForEach-Object {
    $hash = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()
    '{0}  {1}' -f $hash, $_.Name
} | Set-Content -Encoding ascii (Join-Path $dist 'SHA256SUMS.txt')
Get-ChildItem $dist -File | Format-Table Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } }
