"""Render Milestone 2.2 figures from the validated ignored analysis files."""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
source = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / ".hf-e5-2-2"
suffix = sys.argv[2] if len(sys.argv) > 2 else "e5_medium"
data = json.loads((source / "analysis.json").read_text())
telemetry = [json.loads(line) for line in (source / "telemetry-normalized.jsonl").read_text().splitlines()]
out = root / "docs/figures"
out.mkdir(exist_ok=True)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
times = [datetime.fromisoformat(s["utc"]) for s in telemetry]
for axis, key, ylabel in [(axes[0], "frequency_mhz", "Actual Frequency counter (MHz)"),
                          (axes[1], "utility_percent", "Processor Utility counter (%)")]:
    axis.plot(times, [s[key] for s in telemetry], linewidth=0.8, color="#175b83")
    for block in data["blocks"]:
        for config in block["configurations"]:
            start = datetime.fromtimestamp(config["start_unix_ms"] / 1000, tz=times[0].tzinfo)
            end = datetime.fromtimestamp(config["end_unix_ms"] / 1000, tz=times[0].tzinfo)
            axis.axvspan(start, end, color={1: "#edc948", 2: "#b07aa1", 4: "#59a14f", 8: "#e15759"}[config["batch_size"]], alpha=0.13)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=times[0].tzinfo))
axes[-1].set_xlabel("UTC, 2026-12-19 (colored bands: measured batch sizes 1/2/4/8)")
fig.savefig(out / f"{suffix}_telemetry.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
for batch, color in [(1, "#edc948"), (2, "#b07aa1"), (4, "#59a14f"), (8, "#e15759")]:
    configs = [next(c for c in block["configurations"] if c["batch_size"] == batch) for block in data["blocks"]]
    axes[0].plot(range(1, len(configs) + 1), [c["documents_per_second"] for c in configs], "o-", label=f"Batch {batch}", color=color)
    axes[1].plot(range(1, len(configs) + 1), [c["mean_batch_ms"] for c in configs], "o-", label=f"Batch {batch}", color=color)
axes[0].set_ylabel("Documents/s")
axes[1].set_ylabel("Mean batch latency (ms)")
axes[1].set_xlabel("Experimental block (fixed counterbalanced order)")
for axis in axes:
    axis.grid(alpha=0.25)
    axis.legend(ncol=4)
fig.savefig(out / f"{suffix}_block_results.png", dpi=160)
plt.close(fig)
