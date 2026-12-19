# Run with Windows PowerShell 5.1. The installed LHM 0.9.6 library targets .NET Framework.
$ErrorActionPreference = 'Stop'
$library = Join-Path $PSScriptRoot '..\.hf-e5-2-3\lhm-libs\LibreHardwareMonitorLib.dll'
Add-Type -Path $library
Write-Output "PAWNIO IsInstalled=$([LibreHardwareMonitor.PawnIo.PawnIo]::IsInstalled) Version=$([LibreHardwareMonitor.PawnIo.PawnIo]::Version)"
$computer = New-Object LibreHardwareMonitor.Hardware.Computer
$computer.IsCpuEnabled = $true
$computer.IsMotherboardEnabled = $false
$computer.IsGpuEnabled = $false
$computer.IsMemoryEnabled = $false
$computer.IsStorageEnabled = $false
try {
    $computer.Open()
    $computer.GetReport() | Set-Content -Path (Join-Path $PSScriptRoot '..\.hf-e5-2-3\lhm-report.txt')
    foreach ($hardware in $computer.Hardware) {
        $hardware.Update()
        Write-Output "HARDWARE $($hardware.Name) [$($hardware.HardwareType)]"
        foreach ($sensor in $hardware.Sensors) {
            Write-Output "SENSOR $($sensor.Name) | $($sensor.SensorType) | $($sensor.Value) | $($sensor.Identifier)"
        }
    }
} finally {
    $computer.Close()
}
