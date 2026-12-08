import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import psutil

from benchmark.evaluation import Config
from benchmark.runner import MIB, run_solver


class CrossPlatformTests(unittest.TestCase):
    def test_normal_failure_and_timeout_clean_process_tree(self):
        source = np.zeros((16, 16, 3), dtype=np.uint8)
        for name, expected, seconds in (("leave_children", "ok", 10),
                                        ("crash_with_children", "algorithm_error", 10),
                                        ("timeout_with_children", "timeout", 4)):
            with self.subTest(solver=name), tempfile.TemporaryDirectory(prefix="测试 空格 ") as tmp:
                marker = Path(tmp) / "子进程.txt"
                with patch.dict(os.environ, {"NAILIFY_TEST_PID_PATH": str(marker)}):
                    record, _ = run_solver(source, source[None], "benchmark.tests.solver_fixtures:" + name,
                                           Config(), seconds, 512 * MIB, 1)
                self.assertEqual(record["status"], expected, record)
                self.assertGreaterEqual(record["observed_descendants"], 2)
                self.assertGreater(record["sampled_descendant_peak_rss_bytes"], 0)
                if sys.platform == "win32":
                    self.assertIn(record["process_tree_backend"], ("windows_job_object", "psutil_fallback"))
                    self.assertIsNone(record["reaped_child_peak_rss_bytes"])
                else:
                    self.assertEqual(record["process_tree_backend"], "posix_process_group")

                def alive(pid):
                    try:
                        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
                    except psutil.NoSuchProcess:
                        return False

                pids = list(map(int, marker.read_text(encoding="utf-8").split()))
                deadline = time.monotonic() + 3
                while any(map(alive, pids)) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertFalse(any(map(alive, pids)), pids)

    def test_unicode_manifest_assets_worker_temp_and_output(self):
        with tempfile.TemporaryDirectory(prefix="数据 空格 ") as tmp:
            root = Path(tmp)
            images = root / "本地 素材"
            images.mkdir()
            Image.new("RGB", (24, 24), (3, 8, 20)).save(images / "源 图.jpg")
            frames = [Image.new("RGB", (24, 24), (i * 10, 20, 40)) for i in range(8)]
            frames[0].save(images / "目标 动画.gif", save_all=True, append_images=frames[1:], duration=100)
            case = "development-real-dynamic-00"
            manifest = root / "评测 清单.json"
            manifest.write_text(json.dumps({case: {
                "source": "本地 素材/源 图.jpg", "target": "本地 素材/目标 动画.gif",
                "provenance": "测试来源", "license": "测试许可",
            }}, ensure_ascii=False), encoding="utf-8")
            output = root / "评测 输出"
            environment = os.environ | {key: str(root) for key in ("TMP", "TEMP", "TMPDIR")}
            subprocess.run([sys.executable, "-m", "benchmark", "--case", case, "--assets-manifest",
                            str(manifest), "--output-dir", str(output), "--render"],
                           check=True, capture_output=True, env=environment, timeout=60)
            record = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(record["instance"]["provenance"], "测试来源")
            self.assertTrue(record["pixel_conservation"])
            self.assertGreater(record["sampled_tree_peak_rss_bytes"], 0)
            if sys.platform == "win32":
                self.assertIsNone(record["reaped_child_peak_rss_bytes"])
            with (output / "metrics.csv").open(encoding="utf-8", newline="") as file:
                row = next(csv.DictReader(file))
                self.assertEqual(json.loads(row["instance"])["license"], "测试许可")
            with Image.open(output / "result.png") as image:
                self.assertEqual(image.n_frames, 8)
            self.assertFalse(list(root.glob("nailify-worker-*")))


if __name__ == "__main__":
    unittest.main()
