"""Summarize JSONL from the release quant_matmul_probe example."""

import json
import math
import sys
from statistics import median


def summarize(row):
    if row["execution"] != "QMatMul::QTensor":
        raise ValueError("expected Q8_0 kernel")
    result = {"shape": row["shape"], "bytes": [row["f32_weight_bytes"], row["q8_stored_bytes"]]}
    for key in ("f32", "quantized_kernel", "reconstructed_f32"):
        stats = row[key]
        samples = sorted(stats["latency_ms"])
        if not samples or not all(0 < t < math.inf for t in samples):
            raise ValueError("invalid latency")
        result[key] = {
            "median": median(samples),
            "p95": samples[math.ceil(0.95 * len(samples)) - 1],
            "max_abs": stats.get("max_abs"),
            "cosine": stats.get("cosine"),
        }
    result["ratio"] = result["f32"]["median"] / result["quantized_kernel"]["median"]
    return result


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(summarize(json.loads(line)), allow_nan=False))
