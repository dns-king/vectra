param([string]$OutputDir = '.hf-e5-2-3')

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$output = if ([IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $root $OutputDir }
New-Item -ItemType Directory -Path $output -Force | Out-Null
$log = Join-Path $output 'lhm-telemetry.jsonl'
if (Test-Path -LiteralPath $log) { throw 'Choose a fresh OutputDir; LHM telemetry already exists.' }
$collector = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $PSScriptRoot 'log_lhm_cpu.ps1'),'-OutputPath',$log) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $output 'lhm.stderr.log')
try {
    Start-Sleep -Seconds 4
    if ($collector.HasExited -or -not (Test-Path -LiteralPath $log)) { throw 'LHM logger did not start; inspect lhm.stderr.log.' }
    & (Join-Path $PSScriptRoot 'run_e5_medium_telemetry.ps1') -OutputDir $OutputDir -BaselineSeconds 30 -PauseSeconds 10 -CooldownSeconds 30 -BlockCount 4
    if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) { throw "Benchmark failed with exit code $LASTEXITCODE" }
} finally {
    if (-not $collector.HasExited) { Stop-Process -Id $collector.Id -Force }
    $collector.Refresh()
    [pscustomobject]@{ cpu_seconds = $collector.CPU; exit_code = $collector.ExitCode } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $output 'lhm-monitor-process.json')
}
