"""Documented command-line smoke tests; --help never starts an experiment."""

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_documented_help_commands(self):
        targets = [
            ["-m", "src.train"], ["-m", "src.evaluate"],
            ["scripts/train_member_20261211.py"],
            ["scripts/eval_aligned_ensemble_20261211.py"],
            ["scripts/bellinge_retrain_20261211.py"],
            ["scripts/eval_newparams_20261211.py"],
            ["scripts/runtime_benchmark_20261213.py"],
            ["scripts/obs_comparison_20261211.py"],
            ["scripts/check_release_inputs.py"],
            ["scripts/pernode_coverage_retrain_20261211.py"],
            ["scripts/interval_transfer_retrain_20261211.py"],
            ["scripts/eval_independent2025_20261213.py"],
            ["scripts/conformal_event_sensitivity_m8_20261213.py"],
            ["-m", "src.analysis.generate_fig5_ablation_8seed_20261214"],
            ["-m", "src.analysis.generate_fig6_typical_sample_20261214"],
            ["-m", "src.analysis.generate_fig7_retrain_20261211"],
            ["-m", "src.analysis.generate_fig9_retrain_20261211"],
            ["scripts/run_timecorrected_entrypoint.py", "scripts/train_member_20261211.py"],
            ["scripts/prepare_timecorrected_rainfall_v2.py"],
            ["scripts/run_full_swmm_ensemble_timecorrected_v2.py"],
            ["scripts/evaluate_calibration_timecorrected_v2.py"],
        ]
        for target in targets:
            with self.subTest(target=target):
                result = subprocess.run([sys.executable, "-B", *target, "--help"],
                                        cwd=ROOT, capture_output=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                self.assertIn(b"usage:", result.stdout.lower())



if __name__ == "__main__":
    unittest.main()
