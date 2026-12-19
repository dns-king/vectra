param(
    [string]$OutputDir = '.hf-e5-sensor-pilot',
    [int]$Samples = 45
)

# Run with Windows PowerShell 5.1. This only reads the already-installed PawnIO device.
$ErrorActionPreference = 'Stop'
if ($Samples -lt 10 -or $Samples -gt 300) { throw 'Samples must be between 10 and 300.' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$output = if ([IO.Path]::IsPathRooted($OutputDir)) { $OutputDir } else { Join-Path $root $OutputDir }
New-Item -ItemType Directory -Path $output -Force | Out-Null
$rawPath = Join-Path $output 'lhm-idle.jsonl'
$summaryPath = Join-Path $output 'summary.json'
if ((Test-Path -LiteralPath $rawPath) -or (Test-Path -LiteralPath $summaryPath)) {
    throw 'Choose a fresh OutputDir; pilot results already exist.'
}
$library = Join-Path $root '.hf-e5-2-3\lhm-libs\LibreHardwareMonitorLib.dll'
if (-not (Test-Path -LiteralPath $library)) { throw "LibreHardwareMonitor library copy is missing: $library" }
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
$isAdministrator = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

$devicePath = '\\?\GLOBALROOT\Device\PawnIO'
try {
    $handle = [System.IO.File]::Open($devicePath, [System.IO.FileMode]::Open,
        [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::ReadWrite)
    $handle.Dispose()
} catch {
    [pscustomobject]@{ status = 'device_access_denied'; is_administrator = $isAdministrator;
        detail = $_.Exception.Message;
        device = $devicePath; utc = [DateTimeOffset]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    throw "PawnIO device access denied (administrator token: $isAdministrator). The monitor cannot read CPU hardware sensors. See $summaryPath."
}

Add-Type -Path $library
$computer = New-Object LibreHardwareMonitor.Hardware.Computer
$computer.IsCpuEnabled = $true
$computer.IsMotherboardEnabled = $false
$computer.IsGpuEnabled = $false
$computer.IsMemoryEnabled = $false
$computer.IsStorageEnabled = $false
$temperature = New-Object System.Collections.Generic.List[double]
$power = New-Object System.Collections.Generic.List[double]
$monitorStart = (Get-Process -Id $PID).CPU
try {
    $computer.Open()
    for ($sample = 0; $sample -lt $Samples; $sample++) {
        $started = [DateTimeOffset]::UtcNow
        $values = @()
        foreach ($hardware in $computer.Hardware) {
            $hardware.Update()
            foreach ($sensor in $hardware.Sensors) {
                $value = $sensor.Value
                $values += [pscustomobject]@{ hardware = $hardware.Name; name = $sensor.Name;
                    type = [string]$sensor.SensorType; id = [string]$sensor.Identifier; value = $value }
                if ($sensor.Name -eq 'CPU Package' -and $sensor.SensorType -eq 'Temperature' -and $null -ne $value) {
                    $temperature.Add([double]$value)
                }
                if ($sensor.Name -eq 'CPU Package' -and $sensor.SensorType -eq 'Power' -and $null -ne $value) {
                    $power.Add([double]$value)
                }
            }
        }
        [pscustomobject]@{ utc = $started.ToString('o'); unix_ms = $started.ToUnixTimeMilliseconds();
            sensors = $values } | ConvertTo-Json -Depth 6 -Compress |
            Add-Content -LiteralPath $rawPath -Encoding UTF8
        $remaining = 1000 - [int]([DateTimeOffset]::UtcNow - $started).TotalMilliseconds
        if ($remaining -gt 0 -and $sample -lt $Samples - 1) { Start-Sleep -Milliseconds $remaining }
    }
} finally {
    $computer.Close()
}
$validTemp = @($temperature | Where-Object { $_ -gt 0 -and $_ -lt 110 })
$validPower = @($power | Where-Object { $_ -gt 0 -and $_ -lt 150 })
$summary = [pscustomobject]@{
    status = if ($validTemp.Count -ge 10 -and $validPower.Count -ge 10) { 'temperature_and_power_valid' }
        elseif ($validTemp.Count -ge 10) { 'temperature_only' } else { 'no_valid_cpu_package_feed' }
    samples = $Samples
    is_administrator = $isAdministrator
    temperature_nonnull = $temperature.Count
    temperature_valid = $validTemp.Count
    temperature_min_c = if ($validTemp.Count) { ($validTemp | Measure-Object -Minimum).Minimum } else { $null }
    temperature_max_c = if ($validTemp.Count) { ($validTemp | Measure-Object -Maximum).Maximum } else { $null }
    power_nonnull = $power.Count
    power_positive_valid = $validPower.Count
    power_min_w = if ($validPower.Count) { ($validPower | Measure-Object -Minimum).Minimum } else { $null }
    power_max_w = if ($validPower.Count) { ($validPower | Measure-Object -Maximum).Maximum } else { $null }
    monitor_cpu_seconds = (Get-Process -Id $PID).CPU - $monitorStart
}
$summary | ConvertTo-Json | Set-Content -LiteralPath $summaryPath -Encoding UTF8
$summary | Format-List
