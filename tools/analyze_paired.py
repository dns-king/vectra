"""Audit paired.py output and report per-workload statistics. Standard library only."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean, median, quantiles

from paired import BACKENDS, CONFIGS, SEED, schedule, validate


def bootstrap(values, seed=SEED):
    rng = random.Random(seed)
    draws = sorted(median(rng.choices(values, k=len(values))) for _ in range(10000))
    return draws[249], draws[9749]


def amdahl(p, acceleration, observed):
    predicted = 1 / (1 - p + p / acceleration)
    return {
        "fraction": p,
        "acceleration": acceleration,
        "predicted": predicted,
        "ceiling": 1 / (1 - p),
        "observed": observed,
        "residual": observed - predicted,
    }


def break_even(extra_ms, saved_ms):
    return extra_ms / saved_ms if extra_ms > 0 and saved_ms > 0 else None


def compare(f, q):
    return {
        "ratio": q["documents_per_second"] / f["documents_per_second"],
        "latency_ratio": q["average_ms"] / f["average_ms"],
        "tail_ratio": q["p95_ms"] / f["p95_ms"],
    }


def distribution(xs):
    center = median(xs)
    low, _, high = quantiles(xs, method="inclusive")
    return {
        "median": center,
        "geometric_mean": geometric_mean(xs),
        "min": min(xs),
        "max": max(xs),
        "mad": median(abs(v - center) for v in xs),
        "iqr": high - low,
        "wins": sum(v > 1 for v in xs),
        "losses": sum(v < 1 for v in xs),
        "percent": (center - 1) * 100,
        "ci95": bootstrap(xs),
    }


def components(records):
    samples = defaultdict(list)
    layers = []
    shapes = set()
    elapsed = transformer = 0
    for r in records:
        trial = r["trials"][0]
        elapsed += trial["elapsed_ms"]
        transformer += trial["pipeline_stage_ms"]["transformer"]
        for trace, lengths in zip(trial["traces"], r["batch_sequence_lengths"], strict=True):
            if (trace["batch"], trace["sequence"], trace["hidden"], trace["intermediate"]) != (
                len(lengths),
                max(lengths),
                384,
                1536,
            ):
                raise ValueError("invalid projection geometry")
            shapes.add(len(lengths) * max(lengths))
            samples["embedding_mask"].append(trace["embedding_ms"])
            if [layer["index"] for layer in trace["layers"]] != list(range(6)):
                raise ValueError("invalid encoder")
            for layer in trace["layers"]:
                ms = layer["ms"]
                if len(ms) != 14 or sum(ms.values()) > layer["inclusive_ms"] + 1e-5:
                    raise ValueError("invalid component attribution")
                layers.append(layer["inclusive_ms"])
                for name, value in ms.items():
                    samples[name].append(value)
    summary = {}
    for key, xs in samples.items():
        if any(not math.isfinite(v) or v < 0 for v in xs):
            raise ValueError(key)
        summary[key] = {
            "total": sum(xs),
            "mean": mean(xs),
            "median": median(xs),
            "transformer_pct": 100 * sum(xs) / transformer,
            "pipeline_pct": 100 * sum(xs) / elapsed,
        }
    return {
        "ms": summary,
        "elapsed": elapsed,
        "transformer": transformer,
        "rows": sorted(shapes),
        "inclusive_layer_ms": sum(layers),
        "residual": transformer - sum(map(sum, samples.values())),
    }


def read_runs(root):
    plan = json.loads((root / "plan.json").read_text())
    jobs = list(schedule())
    if plan["jobs"] != jobs or plan["seed"] != SEED or plan["rayon"] != 4:
        raise ValueError("incompatible schedule")
    files = sorted(p for p in root.glob("*.json") if p.name != "plan.json")
    if [p.name for p in files] != [f"{i:03}.json" for i in range(len(jobs))]:
        raise ValueError("missing or extra runs")
    runs = {}
    previous = 0
    for job, file in zip(jobs, files, strict=True):
        row = json.loads(file.read_text())
        if row["job"] != job or row["exit_code"] != 0 or row["affinity"] != plan["cpus"]:
            raise ValueError(file)
        r = row["result"]
        validate(job, r)
        if runs:
            first = next(iter(runs.values()))["result"]
            for key in (
                "rustc_version",
                "cpu_model",
                "architecture",
                "logical_processors",
                "operating_system",
            ):
                if r[key] != first[key]:
                    raise ValueError(f"incompatible {key} in {file}")
        if not (
            previous
            <= row["start"]
            <= r["measurement_start_unix_ms"] / 1000
            <= r["measurement_end_unix_ms"] / 1000
            <= row["end"] + 0.002
        ):
            raise ValueError("overlapping or inconsistent timestamps")
        previous = row["end"]
        runs[tuple(job)] = row
    return runs


def telemetry(row, clocks):
    r = row["result"]
    start, end = (r[k + "_unix_ms"] for k in ("measurement_start", "measurement_end"))
    points = [s for s in row["samples"] if start <= s[0] * 1000 <= end]
    freq = [c["mhz"] for c in clocks if start <= c["ms"] <= end]
    return {
        "peak_mib": max((s[1] / 2**20 for s in row["samples"]), default=None),
        "steady_mib": median(s[1] / 2**20 for s in points) if points else None,
        "host_pct": mean(s[3] for s in points) if points else None,
        "cpu_cores": (points[-1][2] - points[0][2]) / (points[-1][0] - points[0][0])
        if len(points) > 1
        else None,
        "samples": len(points),
        "clocks": len(freq),
        "mhz": [mean(core) for core in zip(*freq)],
    }


def analyze(runs, group, size, clocks):
    def select(mode, backend):
        return [
            row
            for (m, g, b, _, k), row in runs.items()
            if (m, g, b, k) == (mode, group, size, backend)
        ]

    base, candidate = [select("paired", k) for k in BACKENDS]
    observations = []
    for left, right in zip(base, candidate, strict=True):
        f, q = left["result"], right["result"]
        observations.append(
            dict(
                first="F" if left["start"] < right["start"] else "Q",
                fps=f["documents_per_second"],
                qps=q["documents_per_second"],
                **compare(f, q),
            )
        )
    ratios = [o["ratio"] for o in observations]
    midpoint = len(ratios) // 2
    result = {
        "blocks": observations,
        "throughput": distribution(ratios),
        "order": {k: median(o["ratio"] for o in observations if o["first"] == k) for k in "FQ"},
        "halves": [median(ratios[:midpoint]), median(ratios[midpoint:])],
        "tail_ratio": median(o["tail_ratio"] for o in observations),
    }
    for backend, rows in zip(BACKENDS, (base, candidate)):
        records = [row["result"] for row in rows]
        details = [row["result"] for row in select("detail", backend)]
        plain = [row["result"] for row in select("overhead", backend)]
        summary = components(details)
        latencies = sorted(v for r in records for v in r["trials"][0]["latencies_ms"])
        result[backend] = dict(
            profile=summary,
            telemetry=[telemetry(row, clocks) for row in rows],
            profile_ratios=[
                a["trials"][0]["elapsed_ms"] / b["trials"][0]["elapsed_ms"]
                for a, b in zip(details, plain, strict=True)
            ],
            p50=median(latencies),
            p95=latencies[math.ceil(0.95 * len(latencies)) - 1],
            conversion=median(r["model"]["weight_conversion_ms"] for r in records),
            first_batch=median(r["load_ms"] + r["first_warmup_ms"] for r in records),
            **{
                k: median(r[k] for r in records)
                for k in ("load_ms", "documents_per_second", "tokens_per_second")
            },
        )
    f, q = [result[k]["profile"] for k in BACKENDS]
    a, b = [p["ms"]["contraction"]["total"] for p in (f, q)]
    result["amdahl"] = amdahl(a / f["elapsed"], a / b, median(ratios))
    extra = median(y["result"]["load_ms"] - x["result"]["load_ms"] for x, y in zip(base, candidate))
    saved = median(1000 / o["fps"] - 1000 / o["qps"] for o in observations)
    result.update(extra_ms=extra, saved_ms=saved, break_even=break_even(extra, saved))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--clocks", type=Path)
    parser.add_argument("--chart", action="store_true", help="write assets/components.svg")
    args = parser.parse_args()
    runs = read_runs(args.root)
    clocks = (
        []
        if not args.clocks
        else [json.loads(line) for line in args.clocks.read_text(encoding="utf-8-sig").splitlines()]
    )
    results = {f"{group}{size}": analyze(runs, group, size, clocks) for group, size in CONFIGS}
    if args.chart:
        from generate_readme_charts import GOLD, GREEN, OUT, figure

        OUT.mkdir(exist_ok=True)
        profiles = [results["long4"][k]["profile"]["ms"] for k in BACKENDS]
        names = sorted(profiles[0], key=lambda name: -profiles[0][name]["pipeline_pct"])[:6]
        limit = 5 * math.ceil(max(p[name]["pipeline_pct"] for name in names for p in profiles) / 5)
        columns = [
            (label, limit, [f"{p[name]['pipeline_pct']:.2f}" for name in names], color)
            for label, color, p in zip(
                ["Controlled F32", "Q8 contraction"], [GREEN, GOLD], profiles
            )
        ]
        figure(
            "components",
            "MiniLM   /   Share of measured pipeline time",
            f"Long inputs   ·   Batch 4   ·   Top six F32 stages   ·   Both scales 0–{limit}%",
            [name.replace("_", " ").capitalize() for name in names],
            columns,
            [],
        )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
