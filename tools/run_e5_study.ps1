param(
    [string]$ModelDir = '.hf-e5/artifacts',
    [string]$OutputDir = '.hf-e5-study',
    [int]$Warmup = 5
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$modelCandidate = if ([System.IO.Path]::IsPathRooted($ModelDir)) { $ModelDir } else { Join-Path $repoRoot $ModelDir }
$modelPath = (Resolve-Path -LiteralPath $modelCandidate).Path
$outPath = if ([System.IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $repoRoot $OutputDir }
New-Item -ItemType Directory -Path $outPath -Force | Out-Null
$binary = Join-Path $repoRoot 'target/release/vectra.exe'
if (-not (Test-Path -LiteralPath $binary)) { throw 'Build the release binary first.' }

$orders = @('1,2,4,8', '2,4,8,1', '4,8,1,2', '8,1,2,4')
$groups = @(
    @{ Name = 'short'; Iterations = 10 },
    @{ Name = 'medium'; Iterations = 4 },
    @{ Name = 'long'; Iterations = 2 }
)
$memory = @()
foreach ($group in $groups) {
    $inputPath = Join-Path $repoRoot "benchmarks/fixtures/e5_$($group.Name).txt"
    for ($index = 0; $index -lt $orders.Count; $index++) {
        $resultPath = Join-Path $outPath "e5-$($group.Name)-order$($index + 1).jsonl"
        if (Test-Path -LiteralPath $resultPath) { throw "Result already exists: $resultPath. Choose a new OutputDir." }
        $args = @('bench', '--model', 'multilingual-e5-small', '--model-dir', $modelPath,
            '--offline', '--role', 'passage', '--input-file', $inputPath,
            '--batch-sizes', $orders[$index], '--warmup', "$Warmup",
            '--iterations', "$($group.Iterations)", '--trials', '1', '--output', $resultPath)
        Write-Host "Running $($group.Name) order $($index + 1): $($orders[$index])"
        $process = Start-Process -FilePath $binary -ArgumentList $args -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru
        $peak = 0L
        while (-not $process.HasExited) {
            $process.Refresh()
            if ($process.PeakWorkingSet64 -gt $peak) { $peak = $process.PeakWorkingSet64 }
            Start-Sleep -Milliseconds 500
        }
        $process.Refresh()
        if ($process.PeakWorkingSet64 -gt $peak) { $peak = $process.PeakWorkingSet64 }
        if ($process.ExitCode -ne 0) { throw "Benchmark failed: $($group.Name) order $($index + 1), exit $($process.ExitCode)" }
        $memory += [pscustomobject]@{ group = $group.Name; order = $index + 1; peak_working_set_bytes = $peak }
        Write-Host "Completed $($group.Name) order $($index + 1), peak working set $peak bytes"
    }
}
$memory | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outPath 'peak-working-set.json') -Encoding UTF8
