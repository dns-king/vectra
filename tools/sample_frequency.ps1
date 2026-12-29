# Optional Windows counter sidecar. Start before the study, stop with Ctrl+C.
param(
    [Parameter(Mandatory=$true)][string]$OutputPath,
    [int]$MaxSamples = 1800,
    [string]$Counter = '\Processor Information(*)\Processor Frequency'
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputPath) { throw 'Choose a new counter log.' }
Get-Counter $Counter -SampleInterval 1 -MaxSamples $MaxSamples | ForEach-Object {
    $processors = @($_.CounterSamples | Where-Object InstanceName -Match '^0,\d+$' |
        Sort-Object { [int]$_.InstanceName.Split(',')[1] })
    if (-not $processors.Count) { throw 'No processor group zero counters available.' }
    for ($i = 0; $i -lt $processors.Count; $i++) {
        if ($processors[$i].InstanceName -ne "0,$i" -or $processors[$i].Status -gt 1) {
            throw 'Missing or invalid processor counter.'
        }
    }
    [pscustomobject]@{
        ms = ([DateTimeOffset]$_.Timestamp).ToUnixTimeMilliseconds()
        mhz = @($processors.CookedValue)
    } | ConvertTo-Json -Compress | Add-Content -LiteralPath $OutputPath -Encoding UTF8
}
