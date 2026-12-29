"""Sequential offline MiniLM experiments. Requires psutil only for capture."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

SEED = 7341
MODEL = "4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a"
DATA = {
    "long": (
        "long_sentences.txt",
        "37c6ef02f0dfa5e3edca933a6677e614cd5d59fbb4c039134e754c9f16213eb5",
        [194, 194, 218, 206, 182, 256, 170, 194],
    ),
    "short": (
        "sentences.txt",
        "be0e403cca676d22911a0944556d45f943008344042be6dd3cd900bf8687cd3b",
        [12, 12, 13, 14, 11, 13, 12, 13],
    ),
}
BACKENDS = ["controlled-f32", "controlled-q8-contraction"]
CONFIGS = [("long", 4), ("long", 1), ("short", 4), ("short", 1)]


def schedule(smoke=False):
    rng = random.Random(SEED)
    modes = ["smoke"] if smoke else ["paired", "detail", "overhead", "reference"]
    for mode in modes:
        for group, size in CONFIGS:
            if mode in ("smoke", "reference") and (group, size) != CONFIGS[0]:
                continue
            count = (12 if (group, size) == CONFIGS[0] else 6) if mode == "paired" else 2
            order = [1, -1] * (count // 2)
            rng.shuffle(order)
            for block, direction in enumerate(order):
                for backend in ["candle"] if mode == "reference" else BACKENDS[::direction]:
                    yield [mode, group, size, block, backend]


def validate(job, r):
    mode, group, size, _, backend = job
    _, digest, lengths = DATA[group]
    n = 32 if mode == "paired" else 8
    seq = lengths * (size * n // 8)
    batches = [seq[i : i + size] for i in range(0, len(seq), size)]
    model = r["model"]
    q = backend == BACKENDS[1]
    (trial,) = r["trials"]
    checks = {
        "pin": model["artifact_equivalent_revision"] == "0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8"
        and model["device"] == "cpu"
        and model["model_name"] == "minilm",
        "identity": model["artifacts"]["overall_sha256"] == MODEL and r["dataset_sha256"] == digest,
        "kernel": model["backend"] == ("candle-f32" if backend == "candle" else backend)
        and model["precision_policy"] == ("q8_0-ffn-contraction-f32-other" if q else "f32")
        and model["quantized_projection_count"] == (6 if q else 0)
        and model["q8_weight_bytes"] == (3760128 if q else 0),
        "config": r["build_profile"] == "release"
        and r["batching_strategy"] == "sequential"
        and r["pooling_kernel"] == "candle_masked_mean"
        and r["warmup_iterations"] == 5
        and r["bucket_window_size"] == 64
        and r["trial_count"] == 1
        and r["batch_size"] == size
        and r["embedding_role"] == "passage",
        "inputs": r["input_sequence_lengths"] == seq
        and r["batch_sequence_lengths"] == batches
        and r["batch_input_indices"]
        == [[j % 8 for j in range(i, i + size)] for i in range(0, len(seq), size)],
        "counts": r["total_measured_documents"] == len(seq)
        and r["total_measured_tokens"] == sum(seq)
        and r["padded_tokens_per_trial"] == sum(max(b) * size for b in batches)
        and r["measured_batch_count_per_trial"] == len(trial["latencies_ms"]) == n,
        "profile": len(trial.get("traces", [])) == (n if mode == "detail" else 0),
        "timing": abs(r["documents_per_second"] * trial["elapsed_ms"] - len(seq) * 1000) < 1e-5
        and all(0 < x < float("inf") for x in trial["latencies_ms"]),
    }
    for key, valid in checks.items():
        if not valid:
            raise ValueError((job, key))


def capture(args, job):
    import psutil

    mode, group, size, _, backend = job
    fixture = Path("benchmarks/fixtures") / DATA[group][0]
    command = [
        args.exe,
        "--offline",
        "--model-dir",
        args.model,
        "bench",
        "--input-file",
        fixture,
        "--role",
        "passage",
        "--batch-sizes",
        str(size),
        "--warmup",
        "5",
        "--trials",
        "1",
        "--iterations",
        "32" if mode == "paired" else "8",
        "--experimental-backend",
        backend,
    ]
    if mode == "detail":
        command.append("--profile-transformer")
    samples = []
    start = time.time()
    psutil.cpu_percent()
    with psutil.Popen(
        command, stdout=subprocess.PIPE, env=dict(os.environ, RAYON_NUM_THREADS="4")
    ) as p:
        try:
            affinity = p.cpu_affinity()
            if affinity != args.cpus:
                raise ValueError(affinity)
            while True:
                try:
                    out, _ = p.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if time.time() - start > 300:
                        raise TimeoutError(job)
                    try:
                        cpu = p.cpu_times()
                        samples.append(
                            [
                                time.time(),
                                p.memory_info().rss,
                                cpu.user + cpu.system,
                                psutil.cpu_percent(),
                                p.num_threads(),
                            ]
                        )
                        if p.cpu_affinity() != affinity:
                            raise ValueError("affinity changed")
                    except psutil.NoSuchProcess:
                        pass
            if p.returncode:
                raise RuntimeError((job, p.returncode))
        finally:
            if p.poll() is None:
                p.kill()
    result = json.loads(out)
    validate(job, result)
    return {
        "job": job,
        "result": result,
        "samples": samples,
        "affinity": affinity,
        "pid": p.pid,
        "start": start,
        "end": time.time(),
        "exit_code": p.returncode,
    }


def main():
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--exe", default="target/release/vectra.exe")
    parser.add_argument("--cpus", required=True, type=lambda s: sorted(map(int, s.split(","))))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not sys.platform.startswith("win"):
        parser.error("this study uses the Windows release executable and CPU Sets")
    if not args.cpus or len(set(args.cpus)) != len(args.cpus):
        parser.error("supply distinct logical processors")
    jobs = list(schedule(args.smoke))
    plan = {
        "seed": SEED,
        "jobs": jobs,
        "cpus": args.cpus,
        "rayon": 4,
        "binary": hashlib.sha256(Path(args.exe).read_bytes()).hexdigest(),
    }
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "plan.json"
    if not manifest.exists():
        with manifest.open("x") as f:
            json.dump(plan, f)
    if json.loads(manifest.read_text()) != plan:
        raise ValueError("schedule or binary changed")
    # Child processes inherit the explicitly requested affinity before startup.
    psutil.Process().cpu_affinity(args.cpus)
    for i, job in enumerate(jobs):
        if hashlib.sha256(Path(args.exe).read_bytes()).hexdigest() != plan["binary"]:
            raise ValueError("executable changed")
        path = root / f"{i:03}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["job"] != job or saved["exit_code"] or saved["affinity"] != args.cpus:
                raise ValueError(path)
            validate(job, saved["result"])
            continue
        print(i, *job, flush=True)
        record = capture(args, job)
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.rename(path)


if __name__ == "__main__":
    main()
