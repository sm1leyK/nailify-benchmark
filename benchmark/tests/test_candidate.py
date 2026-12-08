import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from algorithms.baselines.obamify import PixelProblem, validate_assignment
from benchmark.dataset import (REAL, load_manifest, save_case, select_suite,
                               synthetic_case)
from benchmark.evaluation import Config, evaluate, gmsd
from benchmark.motion import motion_metrics
from benchmark.references import sequential_exact
from benchmark.runner import MIB, run_solver


class CandidateTests(unittest.TestCase):
    def test_manifest_and_deterministic_cases(self):
        manifest = load_manifest()
        self.assertEqual(len(manifest), 36)
        self.assertEqual(len({row["id"] for row in manifest}), 36)
        for suite, expected in (("quick", 6), ("development", 36)):
            self.assertEqual(len(select_suite(manifest, suite)), expected)
        self.assertEqual({row["split"] for row in manifest}, {"development"})
        self.assertEqual(sum(row["type"] in REAL for row in manifest), 12)
        materialized = 0
        for row in manifest:
            if row["type"] in REAL:
                self.assertEqual(row["state"], "bundled")
                self.assertTrue(Path(row["source"]).is_file())
                continue
            source, targets, assignments = synthetic_case(row)
            again = synthetic_case(row)
            np.testing.assert_array_equal(source, again[0])
            np.testing.assert_array_equal(targets, again[1])
            if assignments is not None:
                np.testing.assert_array_equal(assignments, again[2])
                for target, assignment in zip(targets, assignments):
                    validate_assignment(assignment, source.shape[0] ** 2)
                    np.testing.assert_array_equal(source.reshape(-1, 3)[assignment], target.reshape(-1, 3))
            else:
                self.assertTrue(np.max(source[..., 0]) < np.min(targets[..., 0]))
            materialized += 1
        self.assertEqual(materialized, 24)

    def test_metric_examples(self):
        ident = [0, 1, 2]
        swap = [1, 0, 2]
        rows = np.array([ident, swap, ident])
        actual = motion_metrics(rows, 1, 3, np.tile(ident, (3, 1)))
        self.assertAlmostEqual(actual["interframe_mean_move_pixels"], 2 / 3)
        self.assertAlmostEqual(actual["local_motion_difference_pixels"], 1.5)
        self.assertAlmostEqual(actual["second_order_mean_pixels"], 4 / 3)
        self.assertAlmostEqual(actual["epe_pixels"], 2 / 9)
        self.assertAlmostEqual(actual["epe_normalized"], 2 / (9 * np.sqrt(10)))
        source = np.full((1, 3, 3), 42, dtype=np.uint8)
        targets = np.repeat(source[None], 3, axis=0)
        stationary = np.tile(ident, (3, 1))
        old = evaluate(source, targets, stationary, Config(), stationary)
        new = evaluate(source, targets, rows, Config(), stationary)
        self.assertEqual(new["rgb_mse"], old["rgb_mse"])
        self.assertEqual(new["ssim"], old["ssim"])
        self.assertGreater(new["epe_pixels"], old["epe_pixels"])
        self.assertGreater(new["local_motion_difference_pixels"], old["local_motion_difference_pixels"])

        # Fixed random identity exchanges within a single color class.
        rng = np.random.default_rng(23)
        random_rows = np.vstack([ident, rng.permutation(ident), rng.permutation(ident)])
        random_score = evaluate(source, targets, random_rows, Config(), stationary)
        self.assertEqual(random_score["rgb_mse"], 0)
        self.assertGreater(random_score["epe_pixels"], 0)

        slides = np.array([ident, [2, 0, 1], [1, 2, 0]])
        # A cyclic shift has a different physical displacement at the seam.
        motion = motion_metrics(slides, 1, 3, slides)
        self.assertAlmostEqual(motion["local_motion_difference_pixels"], 1.5)
        self.assertEqual(motion["epe_pixels"], 0)
        # Adjacent pixels moving the same way have zero local difference on their edge.
        pair = motion_metrics(np.array([[0, 1, 2, 3], [2, 3, 0, 1]]), 2, 2)
        self.assertEqual(pair["local_motion_difference_pixels"], 1)
        static = motion_metrics(np.array([ident]), 1, 3)
        self.assertTrue(all(value is None for value in static.values()))

    def test_gmsd_identity_and_edge_distortion(self):
        target = np.zeros((16, 16, 3), dtype=np.uint8)
        target[:, 8:] = 255
        self.assertEqual(gmsd(target, target), 0)
        self.assertGreater(gmsd(np.roll(target, 2, axis=1), target), 0)

    def test_sequential_exact_uses_previous_positions(self):
        source = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
        targets = np.stack([source[:, ::-1], np.zeros_like(source)])
        config = Config(13)
        rows = sequential_exact(source, targets, config)
        np.testing.assert_array_equal(rows, [[1, 0], [1, 0]])
        self.assertEqual(evaluate(source, targets, rows, config)["interframe_mean_move_pixels"], 0)
        np.testing.assert_array_equal(PixelProblem(source, targets[1], 13).exact(), [0, 1])

    def test_reference_artifact(self):
        row = select_suite(load_manifest(), "quick")[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.npz"
            source, targets, reference = synthetic_case(row)
            save_case(path, source, targets, reference)
            with np.load(path, allow_pickle=False) as artifact:
                np.testing.assert_array_equal(artifact["reference_assignments"], reference)
                for t, positions in enumerate(artifact["reference_trajectory"]):
                    np.testing.assert_array_equal(reference[t][positions[:, 0] * row["resolution"]
                                                               + positions[:, 1]], np.arange(source.shape[0] ** 2))

    def test_worker_failures_and_isolation(self):
        source = np.zeros((16, 16, 3), dtype=np.uint8)
        targets = source[None].copy()
        prefix = "benchmark.tests.solver_fixtures:"
        for method, status, seconds in (("slow", "timeout", .15),
                                        ("invalid", "invalid_assignment", 2),
                                        ("crash", "algorithm_error", 2)):
            with self.subTest(method=method):
                record, assignment = run_solver(source, targets, prefix + method, Config(), seconds, 512 * MIB, 1)
                self.assertEqual(record["status"], status)
                self.assertTrue(record["failure_reason"])
                self.assertIsNone(assignment)
        baseline, _ = run_solver(source, targets, "stationary", Config(), 5, 512 * MIB, 1)
        self.assertEqual(baseline["status"], "ok")
        budget = baseline["peak_rss_bytes"] + 65 * MIB
        record, _ = run_solver(source, targets, prefix + "child_memory", Config(), 5, budget, 1)
        self.assertEqual(record["status"], "memory_limit")
        self.assertGreater(record["observed_descendants"], 0)
        self.assertGreater(record["sampled_descendant_peak_rss_bytes"], 0)
        self.assertGreater(record["sampled_tree_peak_rss_bytes"], budget)

        record, assignment = run_solver(source, targets, prefix + "change_input", Config(), 2, 512 * MIB, 1)
        self.assertEqual(record["status"], "ok")
        self.assertFalse(source.any())
        self.assertFalse(targets.any())
        self.assertEqual(evaluate(source, targets, assignment, Config())["rgb_mse"], 0)

        large = np.zeros((128, 128, 3), dtype=np.uint8)
        record, _ = run_solver(large, large[None], "exact", Config(), 60, 1024 * MIB, 1)
        self.assertEqual(record["status"], "memory_preflight")

    def test_failure_json_and_repeated_custom_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, good = Path(tmp) / "bad", Path(tmp) / "good"
            command = [sys.executable, "-m", "benchmark", "--algorithm"]
            run = subprocess.run(command + ["benchmark.tests.solver_fixtures:invalid",
                                           "--output-dir", str(bad)], capture_output=True, timeout=15)
            self.assertEqual(run.returncode, 1)
            failure = json.loads((bad / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "invalid_assignment")
            self.assertTrue(failure["failure_reason"])
            self.assertFalse(failure["pixel_conservation"])
            subprocess.run(command + ["solution:solve", "--output-dir", str(good),
                                     "--repeats", "3"], check=True, capture_output=True, timeout=15)
            summary = json.loads((good / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overall"]["completed_runs"], 3)
            self.assertEqual(summary["overall"]["completed_instances"], 1)
            self.assertEqual(summary["overall"]["metrics_on_success"]["rgb_mse"]["sample_stddev"], 0)
            self.assertTrue((good / "generated-debug" / "run-3" / "assignments.npy").exists())


if __name__ == "__main__":
    unittest.main()
