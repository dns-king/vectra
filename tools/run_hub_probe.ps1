param(
    [string]$Artifact = 'model.safetensors',
    [string]$CacheDir = '.hf-e5-watchdog',
    [int]$MaximumSeconds = 360,
    [int]$IdleSeconds = 30
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$cachePath = Join-Path $repoRoot $CacheDir
New-Item -ItemType Directory -Path $cachePath -Force | Out-Null
$binary = Join-Path $repoRoot 'target/release/examples/hub_probe.exe'
if (-not (Test-Path -LiteralPath $binary)) { throw 'Build with cargo build --release --example hub_probe first.' }
$env:HF_HOME = $cachePath
$logPath = Join-Path $cachePath 'probe.log'
$outPath = Join-Path $cachePath 'probe.stdout.log'
$process = Start-Process -FilePath $binary -ArgumentList $Artifact -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru -RedirectStandardError $logPath -RedirectStandardOutput $outPath
$started = Get-Date
$lastGrowth = $started
$lastBytes = 0L
while (-not $process.HasExited) {
    $partFiles = @(Get-ChildItem -LiteralPath (Join-Path $cachePath 'hub') -Recurse -File -Filter '*.part' -ErrorAction SilentlyContinue)
    $bytes = ($partFiles | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $bytes) { $bytes = 0L }
    if ($bytes -gt $lastBytes) {
        $lastBytes = $bytes
        $lastGrowth = Get-Date
        Write-Host "Progress: $bytes bytes"
    }
    $elapsedSeconds = [int]((Get-Date) - $started).TotalSeconds
    $idleSeconds = [int]((Get-Date) - $lastGrowth).TotalSeconds
    if ($elapsedSeconds -gt $MaximumSeconds -or $idleSeconds -gt $IdleSeconds) {
        Stop-Process -Id $process.Id -Force
        Write-Host "Stopped probe after $elapsedSeconds total seconds, $idleSeconds seconds without part-file growth; $lastBytes bytes observed. Partial data retained."
        Get-Content -LiteralPath $logPath
        exit 124
    }
    Start-Sleep -Seconds 1
    $process.Refresh()
}
$process.Refresh()
Get-Content -LiteralPath $logPath
exit $process.ExitCode
