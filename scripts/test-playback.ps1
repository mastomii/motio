# Run from the repo root after cargo build --release on an unlocked Windows desktop.
# An audio endpoint must be active. All tracks and the generated clips are silent.
param([string]$FFmpeg = 'vendor\ffmpeg\bin\ffmpeg.exe')
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath 'target\release\motio.exe').Path
if (Test-Path -LiteralPath 'target\release\motio.ini') { throw 'Portable config would override test isolation.' }
if (!(Test-Path -LiteralPath $FFmpeg)) { throw 'Supply -FFmpeg with the path to ffmpeg.exe (the dependency script copies only DLLs).' }
$FFmpeg = (Resolve-Path -LiteralPath $FFmpeg).Path
$sandbox = New-Item -ItemType Directory -Path (Join-Path (Resolve-Path -LiteralPath 'target').Path "motio-smoke-$([guid]::NewGuid())")
Write-Host "Fixtures and logs in $sandbox"

function New-TestClip([string]$File, [int]$AudioSeconds) {
    $audio = @()
    if ($AudioSeconds) { $audio = @('-f','lavfi','-i',"anullsrc=r=48000:cl=stereo:d=$AudioSeconds",'-c:a','aac') }
    & $FFmpeg -nostdin -loglevel error -f lavfi -i 'testsrc2=size=640x360:rate=24:duration=6' @audio -c:v mpeg4 -q:v 7 $File
    if ($LASTEXITCODE) { throw "Failed to generate $File" }
}

function Test-Playback([string]$Name, [int]$AudioSeconds) {
    $dir = (New-Item -ItemType Directory -Path (Join-Path $sandbox.FullName $Name)).FullName
    New-TestClip "$dir\1.mp4" $AudioSeconds
    foreach ($i in 2,10) { Copy-Item -LiteralPath "$dir\1.mp4" -Destination "$dir\$i.mp4" }
    [IO.File]::WriteAllLines("$dir\10.id.srt", @('1','00:00:01,000 --> 00:00:04,000','Episode ten',''))

    $start = [Diagnostics.ProcessStartInfo]::new($exe, ('"{0}\1.mp4" --no-interp --no-enhance' -f $dir))
    $start.UseShellExecute = $false
    $start.WindowStyle = 'Hidden'
    $start.WorkingDirectory = $dir
    $start.RedirectStandardError = $true
    foreach ($key in 'APPDATA','LOCALAPPDATA','TEMP','TMP') { $start.EnvironmentVariables[$key] = $dir }
    $start.EnvironmentVariables['MOTIO_TITLE_STATS'] = '1'
    $start.EnvironmentVariables['RUST_LOG'] = 'motio=info'
    $player = [Diagnostics.Process]::Start($start)
    $log = $player.StandardError.ReadToEndAsync()
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $first = $null
    $lastSecond = -1
    $next = ''
    try {
        while (!$player.HasExited -and $timer.Elapsed.TotalSeconds -lt 35) {
            Start-Sleep -Milliseconds 100
            $player.Refresh()
            $title = $player.MainWindowTitle
            if ($title -match ' (2|10)\.mp4 \|') { $next = $Matches[1]; break }
            if ($title -match ' 1\.mp4 \|.*shown (\d+) fps.*\| 0:(\d+) /') {
                if ($null -eq $first -and [int]$Matches[1] -gt 0) { $first = $timer.Elapsed.TotalSeconds }
                $lastSecond = [int]$Matches[2]
            }
        }
        $elapsed = $timer.Elapsed.TotalSeconds - $first
    } finally {
        if (!$player.HasExited) {
            $null = $player.CloseMainWindow()
            if (!$player.WaitForExit(5000)) { $player.Kill(); $player.WaitForExit() }
        }
        $text = $log.GetAwaiter().GetResult()
        [IO.File]::WriteAllText("$dir\motio.log", $text)
        $exitCode = $player.ExitCode
        $player.Dispose()
    }
    if ($exitCode) { throw "$Name exited with $exitCode. See $dir\motio.log" }
    if ($text -match 'audio disabled:|No audio output available') { throw "$Name needs a working audio device." }
    $audio = [bool]$AudioSeconds
    if ($text -notmatch "opened .*[\\/]1\.mp4: .*audio=$audio") { throw "$Name expected audio=$audio. Check $dir\motio.log" }
    if ($text -match 'subtitles .*[\\/]10\.id\.srt:') { throw "$Name loaded episode 10 subtitles before episode 2." }
    if ($null -eq $first -or $lastSecond -lt 5) { throw "$Name stalled or skipped frames at second $lastSecond." }
    if ($next -ne '2') { throw "$Name did not advance from 1 to 2. Last title was $title" }
    if ($elapsed -lt [math]::Max(6,$AudioSeconds) - 1) { throw "$Name ended prematurely after $elapsed seconds." }
    Write-Host ('PASS {0}  1 -> 2 in {1:N1} seconds after first frame sample' -f $Name,$elapsed)
}

Test-Playback 'equal' 6
Test-Playback 'video-only' 0
Test-Playback 'audio-short' 2
Test-Playback 'audio-long' 8
