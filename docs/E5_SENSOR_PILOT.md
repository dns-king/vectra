# CPU temperature and power sensor idle pilot

Status on 2026-12-19: **elevated idle pilot succeeded**. The earlier non-elevated zero power and null temperature readings remain invalid hardware telemetry.

The first `-OutputDir .hf-e5-sensor-pilot-elevated` attempt wrote `summary.json` with `device_access_denied` and no samples. A second run to that same directory correctly refused to overwrite it. The script now records whether its process has an administrator token. Use a **new** output directory for every attempt; never delete an existing pilot to rerun it. A subsequent elevated invocation used `.hf-e5-sensor-pilot-attempt3` and succeeded.

## Findings before elevation

- Intel Core i5-12450H on Windows 11; LibreHardwareMonitor 0.9.6 and PawnIO 2.2.0 are installed. The `PawnIO` kernel service is running.
- The current process has Medium integrity. LibreHardwareMonitor recognizes PawnIO as installed, and CPU load sensors work, but package/core temperature and P/E-core clock sensor values are null. CPU power entries are all zero and are unverified. The library report shows TjMax equal to zero.
- Directly opening `\\?\GLOBALROOT\Device\PawnIO` with the access mode used by the monitor returns **Access denied**. An unprivileged run of `tools/pilot_lhm_cpu.ps1` recorded `device_access_denied` in ignored `.hf-e5-sensor-pilot-unprivileged/summary.json`. This establishes an access blocker for the current process; it does not yet establish that elevated access will yield valid sensors.
- `root\wmi MSAcpi_ThermalZoneTemperature` did not expose a CPU package sensor. The available Windows Power Meter counter did not identify a CPU package source. Neither is substituted for a real package temperature/power feed.

## Successful bounded manual pilot

The user ran the pilot from an elevated **Windows PowerShell 5.1** process. The prior milestone prohibited automatic elevation, so the agent did not trigger UAC or install a driver. For a repeat, change to the repository directory first and choose a fresh output name:

```powershell
Set-Location 'C:\path\to\vectra'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/pilot_lhm_cpu.ps1 -OutputDir .hf-e5-sensor-pilot-new-run -Samples 45
```

The script opened the already-running PawnIO device, read CPU sensors once per second for 45 samples, and wrote raw JSONL plus `summary.json` in the Git-ignored output directory. It did not alter power settings, drivers, fan controls, or VECTRA inference. It refuses to overwrite prior pilot results. The basic success criterion is at least ten plausible CPU package temperature samples (0–110 °C) and ten positive plausible package-power samples (0–150 W). These ranges are only plausibility screens; the observed variation and sample spacing were checked separately.

| Pilot observation | Verified result |
| :--- | :--- |
| Administrator token | `True` |
| Package temperature | 45/45 non-null and plausible; 47–55 °C; mean 50.4 °C; nine distinct values |
| Package power | 45/45 positive and plausible; 0.846–9.966 W; mean 3.724 W; 45 distinct values |
| P/E-core temperatures | Eight named core sensors, 45/45 non-null each |
| P/E-core clocks | Eight named core sensors, 45/45 non-null each |
| UTC period | 12:33:12.244–12:33:56.734 on 2026-12-19 |
| Sample spacing | 1,001–1,030 ms; median 1,011.5 ms |
| Monitor CPU time | 1.203 seconds over 44.49 seconds of sample span, approximately 2.7% of one logical CPU |

The readings establish a working **elevated, read-only idle telemetry feed** on this machine. They do not yet prove sensor calibration accuracy or what happens under sustained benchmark load. An elevated collector should retain exact sensor identifiers and timestamps and be started before the next fixed medium workload. The earlier unprivileged benchmark's null and zero readings must not be retroactively interpreted as temperatures or watts.

The next controlled benchmark should verify that elevated sensor access remains available throughout baseline, warm-up, measurement, and cooldown, and should record the monitor's CPU cost alongside VECTRA timing. A newer LHM build is unnecessary for this access path: the installed 0.9.6 produced valid readings once the user launched the pilot with an administrator token. The [official releases](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor/releases) list 0.9.6 as the stable release.
