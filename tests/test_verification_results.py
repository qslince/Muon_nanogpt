"""Reproduce the published verification files on CPU, without overwriting them."""
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SAVED = RESULTS / "verification"


class VerificationResults(unittest.TestCase):
    def run_script(self, script, *args):
        process = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, *args],
            cwd=ROOT, capture_output=True, encoding="utf-8",
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        return process.stdout

    def test_saved_console_output(self):
        # Allow roundoff in long decimal representations across platforms.
        decimal = r"(?<![\w.])(\d+\.\d{10,})(?![\w.])"
        for script, name in [
            ("b1/verify.py", "verify_15m.txt"),
            ("b2/verify.py", "verify_both.txt"),
            ("b1/report_check.py", "report_check.txt"),
        ]:
            with self.subTest(script=script):
                saved = (SAVED / name).read_text(encoding="utf-8")
                current = self.run_script(script)
                old, new = (re.split(decimal, s) for s in (saved, current))
                self.assertEqual(old[::2], new[::2])
                for a, b in zip(old[1::2], new[1::2]):
                    self.assertTrue(math.isclose(float(a), float(b), rel_tol=1e-12), (a, b))

    def test_evidence_and_validation_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tables"
            self.run_script("scripts/report_tables.py", out)
            for name in ("evidence.md", "validation.csv"):
                self.assertEqual((out / name).read_text(encoding="utf-8"),
                                 (SAVED / "report_tables" / name).read_text(encoding="utf-8"))
            with (out / "validation.csv").open(encoding="utf-8", newline="") as stream:
                steps = {}
                for row in csv.DictReader(stream):
                    step = int(row["step"])
                    steps.setdefault(row["run"], []).append(step)
                    self.assertEqual(int(row["tokens"]), step * 524288)
                    self.assertTrue(math.isfinite(float(row["val_loss"])))
            self.assertEqual(steps, {
                "AdamW": [*range(0, 9536, 128), 9536],
                "Muon": [*range(0, 6200, 125), 6200],
                "Пилот": list(range(0, 501, 50)),
            })

    def test_pilot_and_microbatch_probe(self):
        for folder, steps, loss, peak in [
            ("asis-bs8-it500-20261028-212152", 500, "3.8560", 5979),
            ("probe-bs16-it30-20261028-223141", 30, "6.2094", 9528),
        ]:
            with self.subTest(folder=folder):
                log = (RESULTS / folder / "stdout.log").read_text(encoding="utf-8")
                train = re.findall(rf"^step:(\d+)/{steps} train_loss:", log, re.M)
                self.assertEqual(list(map(int, train)), list(range(1, steps + 1)))
                self.assertRegex(log, rf"(?m)^step:{steps}/{steps} val_loss:{re.escape(loss)}\s")
                self.assertIn(f"peak memory consumption: {peak} MiB", log)
                self.assertRegex(log, r"(?m)^EXIT 0\b")

    def test_sanity_archive(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                folder = RESULTS / "ns-sanity-20261029" / device
                report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
                self.assertFalse(report["errors"])
                self.assertEqual(report["successful_cases"], 240)
                self.assertEqual(report["spectral_oracle_checks"], 60)
                self.assertEqual(report["original_bf16_equivalence_checks"], 60)
                with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 240)
                keys = ("case", "rows", "cols", "steps", "dtype")
                self.assertEqual(len({tuple(r[k] for k in keys) for r in rows}), 240)
