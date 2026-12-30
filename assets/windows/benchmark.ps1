# How fast siri-ru speaks the Russian text on this machine, and whether it comes out
# right: on one core, then on more and more, and against the baseline, Apple's own
# recording of the same text.  benchmark.bat runs this script; by hand:
#
#   powershell -File benchmark.ps1                # 1, 2, 4, ... threads, then every core
#   powershell -File benchmark.ps1 -Threads 1,4,12
#   powershell -File benchmark.ps1 -Runs 3        # the best of three runs per thread count
#
# The exe, the `assets` folder and russian.txt must sit next to this script.  Every run
# writes russian-<threads>.wav there.

param(
    [string]$Text = "russian.txt",
    [string]$Threads = "",
    [int]$Runs = 1
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$exe = Join-Path $root "siri-ru.exe"
if (-not (Test-Path $exe)) { Write-Host "siri-ru.exe is not next to this script."; exit 1 }
$textPath = Join-Path $root $Text
if (-not (Test-Path $textPath)) { Write-Host "$Text is not next to this script."; exit 1 }

# Apple's own `say` of the opening of Ruslan and Lyudmila, the text in russian.txt:
# 1,328,822 samples at 24 kHz, 55.37 s.  The test suite lets ours differ by 1 percent.
$baseline = 1328822
$rate = 24000

function Get-Samples([string]$path) {
    # siri-ru writes RIFF, the fmt chunk, then the data chunk: its size in bytes is at 40
    $bytes = [System.IO.File]::ReadAllBytes($path)
    return [BitConverter]::ToUInt32($bytes, 40) / 2
}

function Invoke-Say([string]$out, [int]$threads) {
    # siri-ru with the clock around it; what it printed is returned, not shown
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo.FileName = $exe
    $p.StartInfo.WorkingDirectory = $root
    $p.StartInfo.Arguments = "--threads $threads --seed 42 -i `"$textPath`" -o `"$out`""
    $p.StartInfo.UseShellExecute = $false
    $p.StartInfo.RedirectStandardError = $true
    $p.StartInfo.RedirectStandardOutput = $true
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    [void]$p.Start()
    $log = $p.StandardError.ReadToEnd()
    [void]$p.StandardOutput.ReadToEnd()
    $p.WaitForExit()
    $clock.Stop()
    return @{ Seconds = $clock.Elapsed.TotalSeconds; Code = $p.ExitCode; Log = $log }
}

$cores = [Environment]::ProcessorCount
$counts = @()
foreach ($part in ($Threads -split "[,; ]+")) {
    if ($part -eq "") { continue }
    $n = 0
    if (-not [int]::TryParse($part, [ref]$n) -or $n -lt 1) { Write-Host "Not a number of threads: $part (for instance -Threads `"1,4,12`")"; exit 1 }
    $counts += $n
}
if ($counts.Count -eq 0) {
    # one core, then 2, 4, 8, ..., then every core there is
    for ($t = 1; $t -lt $cores; $t *= 2) { $counts += $t }
    if ($counts[$counts.Count - 1] -ne $cores) { $counts += $cores }
}
if ($Runs -lt 1) { $Runs = 1 }
# the table always with a decimal point, whatever the machine's language
$ci = [System.Globalization.CultureInfo]::InvariantCulture

Write-Host ([string]::Format($ci, "siri-ru on {0} logical processors, {1}", $cores, [Environment]::OSVersion))
Write-Host ([string]::Format($ci, "Text {0}: Apple's own say of it is {1:N2} s long; the test suite lets ours differ by 1 percent.", $Text, ($baseline / $rate)))
Write-Host ""
Write-Host ([string]::Format($ci, "{0,8}   {1,11}   {2,7}   {3,10}   {4,13}   {5}", "threads", "wall time", "speed", "audio", "vs baseline", "same audio as 1 thread"))
Write-Host ([string]::Format($ci, "{0,8}   {1,11}   {2,7}   {3,10}   {4,13}   {5}", "-------", "---------", "-----", "-----", "-----------", "--------------------"))

$reference = $null
$allSame = $true
foreach ($n in $counts) {
    $out = Join-Path $root ("russian-{0}.wav" -f $n)
    $best = [double]::MaxValue
    for ($r = 0; $r -lt $Runs; $r++) {
        $run = Invoke-Say $out $n
        if ($run.Code -ne 0) { Write-Host $run.Log; Write-Host "siri-ru failed with $n threads."; exit 1 }
        if ($run.Seconds -lt $best) { $best = $run.Seconds }
    }
    $samples = Get-Samples $out
    $seconds = $samples / $rate
    $speed = $seconds / $best
    $delta = 100.0 * ($samples - $baseline) / $baseline
    $sign = "-"
    if ($delta -ge 0) { $sign = "+" }
    $hash = (Get-FileHash $out -Algorithm SHA256).Hash
    $same = "-"
    if ($null -eq $reference) { $reference = $hash }
    elseif ($hash -eq $reference) { $same = "yes" }
    else { $same = "NO"; $allSame = $false }
    Write-Host ([string]::Format($ci, "{0,8}   {1,8:N2} s   {2,6:N2}x   {3,7:N2} s   {4}{5,8:N2} %   {6}", $n, $best, $speed, $seconds, $sign, [Math]::Abs($delta), $same))
}

Write-Host ""
if ($allSame) { Write-Host "Every run made the same audio as on one thread, sample for sample." }
else { Write-Host "NOT every run made the audio of one thread: something is wrong." }
if (Test-Path (Join-Path $root "assets\stress-ru.txt")) {
    Write-Host "Stress dictionary assets\stress-ru.txt is there, so the stress is Apple's for the words it has."
} else {
    Write-Host "No assets\stress-ru.txt: the stress comes from the overrides and from suffix rules, which are often wrong."
}
