param([Parameter(Mandatory=$true)][string]$OutputPath)

$ErrorActionPreference = 'Stop'
$library = Join-Path $PSScriptRoot '..\.hf-e5-2-3\lhm-libs\LibreHardwareMonitorLib.dll'
Add-Type -Path $library
$computer = New-Object LibreHardwareMonitor.Hardware.Computer
$computer.IsCpuEnabled = $true
$computer.IsMotherboardEnabled = $false
$computer.IsGpuEnabled = $false
$computer.IsMemoryEnabled = $false
$computer.IsStorageEnabled = $false
try {
    $computer.Open()
    while ($true) {
        $started = [DateTimeOffset]::UtcNow
        $values = @()
        foreach ($hardware in $computer.Hardware) {
            $hardware.Update()
            foreach ($sensor in $hardware.Sensors) {
                $values += [pscustomobject]@{
                    hardware = $hardware.Name
                    name = $sensor.Name
                    type = [string]$sensor.SensorType
                    id = [string]$sensor.Identifier
                    value = $sensor.Value
                }
            }
        }
        $processes = @(Get-Process vectra -ErrorAction SilentlyContinue | ForEach-Object {
            [pscustomobject]@{ pid = $_.Id; cpu_seconds = $_.CPU; working_set_bytes = $_.WorkingSet64 }
        })
        [pscustomobject]@{
            utc = $started.ToString('o')
            unix_ms = $started.ToUnixTimeMilliseconds()
            sensors = $values
            vectra_processes = $processes
        } | ConvertTo-Json -Depth 6 -Compress | Add-Content -LiteralPath $OutputPath -Encoding UTF8
        $remaining = 1000 - [int]([DateTimeOffset]::UtcNow - $started).TotalMilliseconds
        if ($remaining -gt 0) { Start-Sleep -Milliseconds $remaining }
    }
} finally {
    $computer.Close()
}
