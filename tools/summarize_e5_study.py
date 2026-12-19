"""Print measured E5 study rows; never infer a result from missing files."""

import argparse
import json
from pathlib import Path
from statistics import median


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--group", choices=["short", "medium", "long"])
    args = parser.parse_args()
    memory_path = args.directory / "peak-working-set.json"
    memory = json.loads(memory_path.read_text(encoding="utf-8-sig")) if memory_path.exists() else []
    expected_fingerprint = "bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133"
    expected_datasets = {
        "short": "488ce338cc825ae83c938162b55a5aba75d54bb34384147cb3d4b062b5849421",
        "medium": "8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080",
        "long": "e2432e25a4f113322071156f03902c29749f081e4d9a0e9aa01d6710254f4390",
    }
    for group in ([args.group] if args.group else ("short", "medium", "long")):
        print(f"\n## {group}")
        print("| Order | Batch | Documents | Tokens | Mean ms | P50 ms | P95 ms | Docs/s | Tokens/s | Padding % | Peak MB |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        grouped = {size: [] for size in (1, 2, 4, 8)}
        for order in range(1, 5):
            path = args.directory / f"e5-{group}-order{order}.jsonl"
            if not path.exists():
                print(f"MISSING {path}")
                continue
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if len(rows) != 4:
                raise ValueError(f"{path}: expected four configurations")
            if len({row["total_measured_documents"] for row in rows}) != 1:
                raise ValueError(f"{path}: inconsistent document counts")
            peak = next((item["peak_working_set_bytes"] for item in memory
                         if item["group"] == group and item["order"] == order), None)
            for row in rows:
                if row["trial_count"] != 1:
                    raise ValueError(f"{path}: expected one independent trial")
                if row["build_profile"] != "release":
                    raise ValueError(f"{path}: non-release result")
                if row["model"]["artifacts"]["overall_sha256"] != expected_fingerprint:
                    raise ValueError(f"{path}: model artifact mismatch")
                if row["dataset_sha256"] != expected_datasets[group]:
                    raise ValueError(f"{path}: dataset mismatch")
                if row["embedding_role"] != "passage" or row["configuration_order"] != [
                    [1, 2, 4, 8], [2, 4, 8, 1], [4, 8, 1, 2], [8, 1, 2, 4]
                ][order - 1]:
                    raise ValueError(f"{path}: role or configuration order mismatch")
                trial = row["trials"][0]
                size = row["batch_size"]
                grouped[size].append(row)
                peak_text = f"{peak/1e6:.1f}" if peak is not None else "NA"
                print(f"| {order} | {size} | {row['total_measured_documents']} | {row['total_measured_tokens']} | "
                      f"{trial['average_ms']:.2f} | {trial['p50_ms']:.2f} | {trial['p95_ms']:.2f} | "
                      f"{trial['documents_per_second']:.2f} | {trial['tokens_per_second']:.2f} | "
                      f"{100*row['padding_ratio']:.2f} | {peak_text} |")
        print("Median and range of independent trial throughput:")
        for size, rows in grouped.items():
            if rows:
                rates = [row["trials"][0]["documents_per_second"] for row in rows]
                total_docs = sum(row["total_measured_documents"] for row in rows)
                total_elapsed_ms = sum(row["trials"][0]["elapsed_ms"] for row in rows)
                pooled_rate = total_docs * 1000 / total_elapsed_ms
                latencies = sorted(value for row in rows for value in row["trials"][0]["latencies_ms"])
                p95 = latencies[max(0, (len(latencies) * 95 + 99) // 100 - 1)]
                print(f"  batch {size}: pooled {pooled_rate:.2f}, median trial {median(rates):.2f}, "
                      f"range {min(rates):.2f}-{max(rates):.2f} docs/s; global P95 {p95:.2f} ms")


if __name__ == "__main__":
    main()
