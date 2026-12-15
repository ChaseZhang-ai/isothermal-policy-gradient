"""Small regression and negative tests. None loads model weights or benchmarks."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("analysis", "experiments")]
import mbpp_runner
from common import integrity, read
from run import catalogue, command


class ArtifactTests(unittest.TestCase):
    def test_input_manifest(self):
        integrity()

    def test_update_counts(self):
        from updates import check_updates, from_logs, validate

        rows = check_updates(ROOT / "data", archive=True)
        self.assertEqual(len(rows), 60)
        d = {"task_seq": ["arc"], "steps": 2,
             "logs": {"t1_arc": [{"step": 0}, {"step": 1, "skipped": True}]}}
        counts = list(from_logs("example", d))
        self.assertEqual(validate(counts, {"example": d}), (2, 1, 1, 1))
        with self.assertRaises(ValueError):
            validate(counts * 2, {"example": d})
        counts[0]["optimizer_updates"] = 2
        with self.assertRaises(ValueError):
            validate(counts, {"example": d})

    def test_bar_label_rounding(self):
        from tables import human

        self.assertEqual(human(81.25, 1), "81.3")
        self.assertEqual(human(55.05, 1), "55.1")

    def test_configurations(self):
        configs = catalogue()
        self.assertEqual(len(configs), 24)
        self.assertEqual(len({d["output"] for d in configs.values()}), 24)
        for tag, d in configs.items():
            self.assertIn(d["script"], command(d)[2])
            self.assertTrue(d["output"].startswith("build/fresh/"))

    def test_mbpp_requires_isolation(self):
        with patch("mbpp_runner.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                mbpp_runner.preflight()
        with patch("mbpp_runner._worker", return_value=True):
            with self.assertRaises(RuntimeError):
                mbpp_runner.preflight()

    def test_per_prompt_metrics(self):
        from tables import check_run

        d = read(ROOT / "data/exp2_q15b_lipg.json")
        self.assertEqual(check_run(d), {"acc1": 59.28, "acc8": 79.43})
        v = d["evals"]["base"]["arc"]["per_prompt_correct"]
        v[0] = (v[0] + 1) % 9
        with self.assertRaises(ValueError):
            check_run(d)

    def test_alignment(self):
        from tables import check_alignment

        d = read(ROOT / "data/exp1_qwen25_1.5b.json")
        self.assertAlmostEqual(check_alignment(d)["global_cross_domain_cos_e"], 0.27587252)
        d["layer_cos_e"]["layer_00"] += 0.1
        with self.assertRaises(ValueError):
            check_alignment(d)

    def test_arithmetic(self):
        from arithmetic import arithmetic

        self.assertEqual(arithmetic("(4+2)*3"), 18)
        for expr in ("abs(-5)", "2**9999", "x", "open('data')"):
            with self.assertRaises(ValueError):
                arithmetic(expr)


if __name__ == "__main__":
    unittest.main()
