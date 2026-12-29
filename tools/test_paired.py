"""Run with python -m unittest discover -s tools."""

import json
import tempfile
import unittest
from pathlib import Path

from analyze_paired import amdahl, bootstrap, break_even, compare, components, read_runs
from paired import BACKENDS, CONFIGS, DATA, MODEL, SEED, schedule, validate


class Analysis(unittest.TestCase):
    def test_ratios(self):
        f = {"documents_per_second": 10, "average_ms": 100, "p95_ms": 150}
        q = {"documents_per_second": 12, "average_ms": 90, "p95_ms": 180}
        self.assertEqual(compare(f, q), {"ratio": 1.2, "latency_ratio": 0.9, "tail_ratio": 1.2})
        self.assertAlmostEqual(amdahl(0.5, 2, 1.25)["predicted"], 4 / 3)
        self.assertEqual(amdahl(0.5, 2, 1.25)["ceiling"], 2)
        self.assertEqual(break_even(30, 2), 15)
        for extra, saved in [(0, 1), (-1, 1), (30, 0), (30, -1)]:
            self.assertIsNone(break_even(extra, saved))
        self.assertEqual(bootstrap([1, 1, 1]), (1, 1))
        self.assertEqual(bootstrap([1, 2, 3, 4]), bootstrap([1, 2, 3, 4]))

    def test_schedule(self):
        for g, b in CONFIGS:
            jobs = [j for j in schedule() if j[:3] == ["paired", g, b]]
            self.assertEqual(len(jobs), 24 if (g, b) == CONFIGS[0] else 12)
            self.assertEqual(len({tuple(j) for j in jobs}), len(jobs))
            self.assertEqual(sum(j[-1] == BACKENDS[0] for j in jobs[::2]), len(jobs) // 4)

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "plan.json").write_text(
                json.dumps({"seed": SEED, "rayon": 4, "jobs": list(schedule())})
            )
            with self.assertRaisesRegex(ValueError, "missing"):
                read_runs(root)
            for i in range(len(list(schedule()))):
                (root / f"{i:03}.json").write_text(
                    json.dumps({"job": next(iter(schedule())), "affinity": [], "exit_code": 0})
                )
            with self.assertRaisesRegex(ValueError, "schedule"):
                plan = json.loads((root / "plan.json").read_text())
                plan["jobs"][1] = plan["jobs"][0]
                (root / "plan.json").write_text(json.dumps(plan))
                read_runs(root)

    def test_identity(self):
        _, digest, seq = DATA["short"]
        row = {
            "model": {
                "artifact_equivalent_revision": "0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8",
                "model_name": "minilm",
                "device": "cpu",
                "artifacts": {"overall_sha256": MODEL},
                "backend": BACKENDS[0],
                "precision_policy": "f32",
                "quantized_projection_count": 0,
                "q8_weight_bytes": 0,
            },
            "bucket_window_size": 64,
            "trial_count": 1,
            "dataset_sha256": digest,
            "build_profile": "release",
            "batching_strategy": "sequential",
            "pooling_kernel": "candle_masked_mean",
            "warmup_iterations": 5,
            "batch_size": 1,
            "embedding_role": "passage",
            "input_sequence_lengths": seq,
            "batch_sequence_lengths": [[n] for n in seq],
            "batch_input_indices": [[i] for i in range(8)],
            "total_measured_documents": 8,
            "total_measured_tokens": sum(seq),
            "padded_tokens_per_trial": sum(seq),
            "measured_batch_count_per_trial": 8,
            "trials": [{"latencies_ms": [1] * 8, "elapsed_ms": 8}],
            "documents_per_second": 1000,
        }
        job = ["overhead", "short", 1, 0, BACKENDS[0]]
        validate(job, row)
        for bad in [
            {"dataset_sha256": "bad"},
            {"batch_size": 4},
            {"total_measured_tokens": 1},
            {"model": {**row["model"], "artifacts": {"overall_sha256": "bad"}}},
        ]:
            with self.assertRaises(ValueError):
                validate(job, {**row, **bad})
        with self.assertRaisesRegex(ValueError, "kernel"):
            validate(job[:-1] + [BACKENDS[1]], row)

    def test_components(self):
        layers = [
            {"index": i, "inclusive_ms": 15, "ms": {str(k): 1 for k in range(14)}} for i in range(6)
        ]
        trace = {
            "batch": 4,
            "sequence": 12,
            "hidden": 384,
            "intermediate": 1536,
            "embedding_ms": 3,
            "layers": layers,
        }
        trial = {"traces": [trace], "elapsed_ms": 120, "pipeline_stage_ms": {"transformer": 100}}
        record = {"trials": [trial], "batch_sequence_lengths": [[10, 11, 12, 9]]}
        report = components([record])
        self.assertEqual(report["rows"], [48])
        self.assertEqual(report["residual"], 13)
        self.assertEqual(report["ms"]["0"]["pipeline_pct"], 5)
        trace["sequence"] = 11
        with self.assertRaises(ValueError):
            components([record])
