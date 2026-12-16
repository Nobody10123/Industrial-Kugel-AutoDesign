"""Known exported answers and a real public-command-line reconstruction."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from verify_demo import DEFAULT_RESULT, verify_result


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DemoWorkflowTests(unittest.TestCase):
    def test_bundled_nonlinear_result_matches_its_reported_answers(self):
        checked = verify_result(DEFAULT_RESULT, require_test=True)
        self.assertEqual(checked["counts"], {"design": 15, "validation": 40, "test": 40})
        self.assertLess(checked["errors"]["test"]["joint_nrmse"], 1e-3)

    def test_a_tampered_report_is_rejected(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "tampered"
            output.mkdir()
            shutil.copy2(DEFAULT_RESULT / "reconstruction.npz", output / "reconstruction.npz")
            report = json.loads((DEFAULT_RESULT / "summary.json").read_text(encoding="utf-8"))
            report["forward"]["validation"]["rmse_si"][0] = -1.0
            (output / "summary.json").write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation RMSE"):
                verify_result(output, require_test=True)

    def test_default_cli_reconstructs_and_exports_a_verifiable_result(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "demo"
            inputs = PROJECT_ROOT / "examples" / "regularized15" / "selection_targets.npz"
            command = [sys.executable, "-B", str(PROJECT_ROOT / "main.py"), str(inputs),
                       "--output", str(output)]
            process = subprocess.run(command, cwd=directory, capture_output=True, text=True,
                                     errors="replace", timeout=45, check=False)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertTrue((output / "summary.json").is_file())
            checked = verify_result(output)
            self.assertEqual(checked["counts"], {"design": 15, "validation": 40})
            report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["objective_mode"], "penalized")
            self.assertTrue(report["fit"]["converged"])
            verification = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "verify_demo.py"), "--result", str(output)],
                cwd=directory, capture_output=True, text=True, errors="replace", timeout=15, check=False,
            )
            self.assertEqual(verification.returncode, 0, verification.stdout + verification.stderr)


if __name__ == "__main__":
    unittest.main()
