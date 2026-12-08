import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from algorithms.baselines.obamify import PixelProblem
from benchmark.evaluation import Config, evaluate
from benchmark.inputs import generated_case, local_case
from benchmark import references


class BenchmarkTests(unittest.TestCase):
    def test_static_objective_matches_t003(self):
        source, targets = generated_case(3, 1, "debug")
        config = Config()
        for method in (references.stationary, references.exact, references.obamify_style):
            with self.subTest(method=method.__name__):
                assignment = method(source, targets, config)
                score = evaluate(source, targets, assignment, config)
                original = PixelProblem(source, targets[0], config.proximity)
                self.assertEqual(score["objective"], original.objective(assignment[0]) / 9)
                self.assertTrue(score["pixel_conservation"])
                self.assertIsNone(score["interframe_mean_move_pixels"])

    def test_tracks_pixel_ids_across_frames(self):
        # A three-cycle is not its inverse. The repeated frame has zero motion.
        source = np.array([[[0, 0, 0], [30, 30, 30], [60, 60, 60]]], dtype=np.uint8)
        rows = np.array([[2, 0, 1], [2, 0, 1], [0, 1, 2]])
        targets = source.reshape(-1, 3)[rows].reshape(3, 1, 3, 3)
        score = evaluate(source, targets, rows, Config(proximity=2))
        self.assertEqual(score["objective"], (16 + 1 + 1) * 4 * 2 / 9)
        self.assertEqual(score["initial_mean_move_pixels"], 4 / 3)
        self.assertEqual(score["interframe_mean_move_pixels"], 2 / 3)
        self.assertEqual(score["rgb_mse"], 0)
        self.assertAlmostEqual(score["ssim"], 1)

    def test_illegal_permutations(self):
        source, targets = generated_case(2, 2, "debug")
        valid = [0, 1, 2, 3]
        for row in ([0, 1, 1, 3], [0, 1, 2, 4], [0, 1, 2, -1], [0., 1., 2., 3.]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                evaluate(source, targets, [valid, row], Config())
        with self.assertRaises(ValueError):
            evaluate(source, targets, [valid], Config())

    def test_debug_seed_is_reproducible(self):
        debug, _ = generated_case(2, 1, "debug")
        np.testing.assert_array_equal(debug, generated_case(2, 1, "debug")[0])
        with self.assertRaises(KeyError):
            generated_case(2, 1, "test")

    def test_local_gif_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_file, target_file = Path(tmp) / "source.png", Path(tmp) / "target.gif"
            Image.new("RGBA", (3, 2), (0, 0, 0, 0)).save(source_file)
            images = [Image.new("RGB", (3, 2), (value, 0, 0)) for value in (10, 20, 30)]
            images[0].save(target_file, save_all=True, append_images=images[1:], duration=50)
            source, targets, info = local_case(source_file, target_file, 16, 2)
            self.assertEqual(info["target_frame_indices"], [0, 2])
            self.assertTrue((source == 255).all())
            np.testing.assert_array_equal(targets[:, 0, 0, 0], [10, 30])
            self.assertEqual(local_case(source_file, target_file, 16, 1)[2]["target_frame_indices"], [0])

    def test_cli_static_and_dynamic(self):
        for frames, algorithm in ((1, "exact"), (8, "obamify-style"), (8, "solution:solve")):
            with self.subTest(frames=frames), tempfile.TemporaryDirectory() as tmp:
                subprocess.run(
                    [sys.executable, "-m", "benchmark", "--algorithm", algorithm,
                     "--frames", str(frames), "--output-dir", tmp, "--render"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
                directory = Path(tmp)
                result = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(result["frames"], frames)
                self.assertTrue(result["pixel_conservation"])
                self.assertGreaterEqual(result["solve_seconds"], 0)
                with (directory / "metrics.csv").open(encoding="utf-8", newline="") as handle:
                    self.assertEqual(int(next(csv.DictReader(handle))["frames"]), frames)
                with Image.open(directory / "result.png") as image:
                    self.assertEqual(image.n_frames, frames)
                    if algorithm == "solution:solve":
                        first = np.asarray(image.convert("RGB"))
                        for index in range(1, frames):
                            image.seek(index)
                            np.testing.assert_array_equal(np.asarray(image.convert("RGB")), first)


if __name__ == "__main__":
    unittest.main()
