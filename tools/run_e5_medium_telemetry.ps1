param(
    [string]$OutputDir = '.hf-e5-2-2',
    [int]$BaselineSeconds = 120,
    [int]$PauseSeconds = 15,
    [int]$CooldownSeconds = 60,
    [int]$BlockCount = 8
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$outputPath = if ([IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $repoRoot $OutputDir }
New-Item -ItemType Directory -Path $outputPath -Force | Out-Null
$telemetryPath = Join-Path $outputPath 'telemetry.csv'
$eventsPath = Join-Path $outputPath 'events.jsonl'
if ((Test-Path -LiteralPath $telemetryPath) -or (Test-Path -LiteralPath $eventsPath)) {
    throw 'Telemetry output already exists. Choose a fresh OutputDir.'
}
$binary = Join-Path $repoRoot 'target/release/vectra.exe'
$modelPath = Join-Path $repoRoot '.hf-e5/artifacts'
$datasetPath = Join-Path $repoRoot 'benchmarks/fixtures/e5_medium.txt'
if (-not (Test-Path -LiteralPath $binary)) { throw 'Build the release binary first.' }
if (-not (Test-Path -LiteralPath $modelPath)) { throw 'Pinned local E5 model directory is missing.' }
$datasetHash = (Get-FileHash -LiteralPath $datasetPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($datasetHash -ne '8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080') {
    throw 'Medium dataset fingerprint differs from Milestone 2.1.'
}

$processor = Get-Counter -ListSet 'Processor Information'
$findTotal = {
    param([string]$name)
    $processor.PathsWithInstances | Where-Object {
        $_.ToLowerInvariant().EndsWith("(_total)\$($name.ToLowerInvariant())")
    } | Select-Object -First 1
}
$required = @('Actual Frequency', '% Processor Utility', '% Processor Time',
    'Performance Limit Flags', '% Performance Limit')
$counterPaths = @()
foreach ($name in $required) {
    $path = & $findTotal $name
    if (-not $path) { throw "Required Windows counter unavailable: $name" }
    $counterPaths += $path
}
$perLogical = @($processor.PathsWithInstances | Where-Object {
    $_ -match '\(0,\d+\)\\Actual Frequency$'
} | Sort-Object)
$counterPaths += $perLogical
$thermalSet = Get-Counter -ListSet 'Thermal Zone Information' -ErrorAction SilentlyContinue
$acpiPath = @($thermalSet.PathsWithInstances | Where-Object { $_ -match '\\Temperature$' -and $_ -notmatch 'Precision' } | Select-Object -First 1)
if ($acpiPath.Count -gt 0) { $counterPaths += $acpiPath[0] }
$counterPaths = @($counterPaths | Select-Object -Unique)

function Get-PowerState {
    $battery = Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus -ErrorAction SilentlyContinue | Select-Object -First 1
    $scheme = (& powercfg.exe /getactivescheme) -join ' '
    return [pscustomobject]@{ power_online = if ($null -eq $battery) { $null } else { [bool]$battery.PowerOnline }; scheme = $scheme.Trim() }
}
function Write-Event {
    param([string]$Phase, [int]$Block = 0, [object]$Extra = $null)
    $now = [DateTimeOffset]::UtcNow
    [pscustomobject]@{
        phase = $Phase
        block = $Block
        utc = $now.ToString('o')
        unix_ms = $now.ToUnixTimeMilliseconds()
        detail = $Extra
    } | ConvertTo-Json -Compress -Depth 6 | Add-Content -LiteralPath $eventsPath -Encoding UTF8
}

$initialPower = Get-PowerState
$environment = [ordered]@{
    model_id = 'intfloat/multilingual-e5-small'
    revision = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
    artifact_fingerprint = 'bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133'
    dataset_sha256 = $datasetHash
    role = 'passage'
    precision = 'F32'
    warmup_batches = 5
    minimum_measured_batches = 4
    documents_per_configuration = 36
    sample_interval_seconds = 1
    baseline_seconds = $BaselineSeconds
    pause_seconds = $PauseSeconds
    cooldown_seconds = $CooldownSeconds
    counter_paths = $counterPaths
    acpi_zone_is_cpu_package = $false
    cpu_package_temperature_available = $false
    cpu_package_power_available = $false
    initial_power_state = $initialPower
    cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfLogicalProcessors)
    ram_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    os = (Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber)
    rustc = ((& rustc --version) -join ' ')
}
$environment | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $outputPath 'environment.json') -Encoding UTF8

$orders = @('1,2,4,8', '2,4,8,1', '4,8,1,2', '8,1,2,4',
    '8,4,2,1', '4,2,1,8', '2,1,8,4', '1,8,4,2')
if ($BlockCount -lt 1 -or $BlockCount -gt $orders.Count) { throw "BlockCount must be between 1 and $($orders.Count); received $BlockCount." }
$counterFile = Join-Path $outputPath 'counters.txt'
$counterPaths | Set-Content -LiteralPath $counterFile -Encoding ASCII
$typeperfArgs = @('-cf', $counterFile, '-si', '1', '-f', 'CSV', '-y', '-o', $telemetryPath)
$monitor = Start-Process -FilePath 'typeperf.exe' -ArgumentList $typeperfArgs -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $outputPath 'typeperf.stdout.log') -RedirectStandardError (Join-Path $outputPath 'typeperf.stderr.log')
try {
    Start-Sleep -Seconds 3
    if ($monitor.HasExited -or -not (Test-Path -LiteralPath $telemetryPath)) {
        throw 'typeperf did not create telemetry.csv; inspect its stdout and stderr logs.'
    }
    Write-Event 'idle_baseline_start' 0 $initialPower
    Write-Host "Collecting $BaselineSeconds seconds of idle baseline..."
    Start-Sleep -Seconds $BaselineSeconds
    Write-Event 'idle_baseline_end' 0 (Get-PowerState)
    for ($index = 0; $index -lt $BlockCount; $index++) {
        $block = $index + 1
        $power = Get-PowerState
        if ($power.power_online -ne $initialPower.power_online -or $power.scheme -ne $initialPower.scheme) {
            throw "Power source or scheme changed before block $block."
        }
        $resultPath = Join-Path $outputPath "medium-block$block.jsonl"
        if (Test-Path -LiteralPath $resultPath) { throw "Result already exists: $resultPath" }
        $args = @('bench', '--model', 'multilingual-e5-small', '--model-dir', $modelPath,
            '--offline', '--role', 'passage', '--input-file', $datasetPath,
            '--batch-sizes', $orders[$index], '--warmup', '5', '--iterations', '4',
            '--trials', '1', '--output', $resultPath)
        Write-Event 'block_start' $block ([pscustomobject]@{ order = $orders[$index]; power = $power })
        Write-Host "Block $block of $BlockCount`: $($orders[$index])"
        $process = Start-Process -FilePath $binary -ArgumentList $args -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru
        $peak = 0L
        while (-not $process.HasExited) {
            $process.Refresh()
            if ($process.PeakWorkingSet64 -gt $peak) { $peak = $process.PeakWorkingSet64 }
            Start-Sleep -Milliseconds 500
        }
        $process.Refresh()
        if ($process.PeakWorkingSet64 -gt $peak) { $peak = $process.PeakWorkingSet64 }
        Write-Event 'block_end' $block ([pscustomobject]@{ exit_code = $process.ExitCode; peak_working_set_bytes = $peak; power = (Get-PowerState) })
        if ($process.ExitCode -ne 0) { throw "Benchmark block $block failed: $($process.ExitCode)" }
        $rows = @(Get-Content -LiteralPath $resultPath | ConvertFrom-Json)
        if ($rows.Count -ne 4) { throw "Benchmark block $block has $($rows.Count) records." }
        foreach ($row in $rows) {
            if ($row.dataset_sha256 -ne $datasetHash -or
                $row.model.artifacts.overall_sha256 -ne $environment.artifact_fingerprint -or
                $row.total_measured_documents -ne 36 -or $row.total_measured_tokens -ne 3939) {
                throw "Benchmark block $block fingerprint or workload mismatch."
            }
        }
        if ($block -lt $BlockCount) {
            Write-Event 'inter_block_start' $block
            Start-Sleep -Seconds $PauseSeconds
            Write-Event 'inter_block_end' $block
        }
    }
    Write-Event 'cooldown_start'
    Start-Sleep -Seconds $CooldownSeconds
    Write-Event 'cooldown_end' 0 (Get-PowerState)
} finally {
    if (-not $monitor.HasExited) { Stop-Process -Id $monitor.Id -Force }
    $monitor.Refresh()
    Write-Event 'monitor_stop' 0 ([pscustomobject]@{ cpu_seconds = $monitor.CPU; exit_code = $monitor.ExitCode })
}
