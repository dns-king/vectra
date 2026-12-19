"""Validate and summarize the Milestone 2.2 medium E5 experiment (stdlib only)."""

import csv
import hashlib
import json
import statistics as stats
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / ".hf-e5-2-2"
ORDERS = ([1, 2, 4, 8], [2, 4, 8, 1], [4, 8, 1, 2], [8, 1, 2, 4],
          [8, 4, 2, 1], [4, 2, 1, 8], [2, 1, 8, 4], [1, 8, 4, 2])
env = json.loads((DIR / "environment.json").read_text())
assert hashlib.sha256((ROOT / "benchmarks/fixtures/e5_medium.txt").read_bytes()).hexdigest() == env["dataset_sha256"]

with (DIR / "telemetry.csv").open(newline="") as handle:
    rows = list(csv.reader(handle))
header = rows[0]
assert "(-120)" in header[0]
columns = {name.lower(): idx for idx, name in enumerate(header)}
def col(suffix):
    matches = [idx for name, idx in columns.items() if name.endswith(suffix.lower())]
    assert len(matches) == 1, (suffix, matches)
    return matches[0]
freq = col("processor information(_total)\\actual frequency")
util = col("processor information(_total)\\% processor utility")
busy = col("processor information(_total)\\% processor time")
flags = col("processor information(_total)\\performance limit flags")
limit = col("processor information(_total)\\% performance limit")
zone = col("thermal zone information(\\_tz.tz00)\\temperature")
def number(value):
    return float(value) if value.strip() else None
telemetry = []
for row in rows[1:]:
    if not row or len(row) != len(header):
        continue
    local = datetime.strptime(row[0], "%m/%d/%Y %H:%M:%S.%f")
    utc = local.replace(tzinfo=timezone(timedelta(hours=2))).astimezone(timezone.utc)
    telemetry.append({"unix_ms": round(utc.timestamp() * 1000), "utc": utc.isoformat(),
                      "frequency_mhz": number(row[freq]), "utility_percent": number(row[util]),
                      "processor_time_percent": number(row[busy]), "performance_limit_flags_raw": number(row[flags]),
                      "performance_limit_percent_raw": number(row[limit]), "acpi_zone_raw": number(row[zone])})

def summary(samples):
    out = {"samples": len(samples)}
    for key in ("frequency_mhz", "utility_percent", "processor_time_percent", "performance_limit_flags_raw", "performance_limit_percent_raw", "acpi_zone_raw"):
        vals = [s[key] for s in samples if s[key] is not None]
        out[key] = ({"mean": stats.mean(vals), "median": stats.median(vals), "min": min(vals),
                     "max": max(vals), "stdev": stats.stdev(vals) if len(vals) > 1 else 0} if vals else None)
    return out

def between(start, end):
    return [s for s in telemetry if start <= s["unix_ms"] <= end]

events = [json.loads(line) for line in (DIR / "events.jsonl").read_text().splitlines()]
baseline_start = next(e["unix_ms"] for e in events if e["phase"] == "idle_baseline_start")
baseline_end = next(e["unix_ms"] for e in events if e["phase"] == "idle_baseline_end")
cooldown_start = next(e["unix_ms"] for e in events if e["phase"] == "cooldown_start")
cooldown_end = next(e["unix_ms"] for e in events if e["phase"] == "cooldown_end")
result = {"environment": env, "telemetry_start_utc": telemetry[0]["utc"],
          "telemetry_end_utc": telemetry[-1]["utc"], "telemetry_rows": len(telemetry),
          "idle_baseline": summary(between(baseline_start, baseline_end)),
          "cooldown": summary(between(cooldown_start, cooldown_end)), "blocks": []}
block_files = sorted(DIR.glob("medium-block*.jsonl"))
assert 1 <= len(block_files) <= len(ORDERS)
for block, order in enumerate(ORDERS[:len(block_files)], start=1):
    records = [json.loads(line) for line in (DIR / f"medium-block{block}.jsonl").read_text().splitlines()]
    assert len(records) == 4
    block_result = {"block": block, "order": order, "configurations": []}
    for position, (record, batch) in enumerate(zip(records, order), start=1):
        assert record["batch_size"] == batch and record["configuration_order"] == order
        assert record["configuration_position"] == position
        assert record["dataset_sha256"] == env["dataset_sha256"]
        assert record["model"]["artifacts"]["overall_sha256"] == env["artifact_fingerprint"]
        assert record["model"]["artifact_equivalent_revision"] == env["revision"]
        assert record["embedding_role"] == "passage" and record["build_profile"] == "release"
        assert record["warmup_iterations"] == 5 and record["trial_count"] == 1
        assert record["total_measured_documents"] == 36 and record["total_measured_tokens"] == 3939
        assert sum(map(len, record["batch_input_indices"])) == 36
        assert len(record["trials"][0]["latencies_ms"]) == len(record["batch_input_indices"])
        start, end = record["measurement_start_unix_ms"], record["measurement_end_unix_ms"]
        samples = between(start, end)
        assert len(samples) >= 2, (block, batch, len(samples))
        block_result["configurations"].append({"batch_size": batch, "position": position,
            "start_unix_ms": start, "end_unix_ms": end, "elapsed_ms": record["trials"][0]["elapsed_ms"],
            "latencies_ms": record["trials"][0]["latencies_ms"], "mean_batch_ms": record["average_ms"],
            "p50_batch_ms": record["p50_ms"], "p95_batch_ms": record["p95_ms"],
            "mean_document_ms": record["average_document_latency_ms"],
            "documents_per_second": record["documents_per_second"], "tokens_per_second": record["tokens_per_second"],
            "documents": 36, "tokens": 3939, "batch_count": len(record["batch_input_indices"]),
            "padding_ratio": record["padding_ratio"], "telemetry": summary(samples)})
    result["blocks"].append(block_result)

result["aggregate"] = []
for batch in (1, 2, 4, 8):
    configs = [next(c for c in b["configurations"] if c["batch_size"] == batch) for b in result["blocks"]]
    latencies = [v for c in configs for v in c["latencies_ms"]]
    throughput = [c["documents_per_second"] for c in configs]
    result["aggregate"].append({"batch_size": batch, "blocks": len(configs), "documents": 36 * len(configs),
        "tokens": 3939 * len(configs), "batch_observations": len(latencies),
        "pooled_documents_per_second": 36000 * len(configs) / sum(c["elapsed_ms"] for c in configs),
        "median_block_documents_per_second": stats.median(throughput),
        "min_block_documents_per_second": min(throughput), "max_block_documents_per_second": max(throughput),
        "block_throughput_cv": stats.stdev(throughput) / stats.mean(throughput),
        "global_mean_batch_ms": stats.mean(latencies), "global_p50_batch_ms": sorted(latencies)[(len(latencies)-1)//2],
        "global_p95_batch_ms": sorted(latencies)[int(0.95 * len(latencies) + 0.999999)-1],
        "mean_padding_ratio": stats.mean(c["padding_ratio"] for c in configs)})

(DIR / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
(DIR / "telemetry-normalized.jsonl").write_text("".join(json.dumps(s) + "\n" for s in telemetry))
print(json.dumps({"telemetry_rows": len(telemetry), "idle": result["idle_baseline"],
                  "aggregate": result["aggregate"],
                  "blocks": [{"block": b["block"], "order": b["order"],
                              "configs": [{"batch": c["batch_size"], "dps": round(c["documents_per_second"], 2),
                                           "freq": round(c["telemetry"]["frequency_mhz"]["mean"]),
                                           "util": round(c["telemetry"]["utility_percent"]["mean"], 1)}
                                          for c in b["configurations"]]} for b in result["blocks"]]}, indent=2))
