"""Check the B1/C interface with real baseline histories and temporary fixtures."""

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "b1"))
import ns
import ns_report
import ns_tracking
import report_check


class SeriesTests(unittest.TestCase):
    def test_published_runs_and_tables(self):
        archive = ns.ROOT.parent / "results/ns-ablation-20261215"
        out = self.root / "tables"
        ns_report.export(archive / "recorded", out)
        for name in ("paired.csv", "timing.csv", "validation.csv", "summary.md"):
            with self.subTest(name=name):
                self.assertEqual((out / name).read_text(encoding="utf-8"),
                                 (archive / "tables" / name).read_text(encoding="utf-8"))

        def records(path):
            with path.open(encoding="utf-8", newline="") as stream:
                return list(csv.DictReader(stream))

        pairs = {r["run_id"]: r for r in records(out / "paired.csv")}
        self.assertEqual(len(pairs), 9)
        audit = records(archive / "tracking.csv")
        self.assertCountEqual([r["run_id"] for r in audit], list(pairs))
        for row in audit:
            self.assertEqual(row["name"], pairs[row["run_id"]]["name"])
            self.assertEqual((row["status"], row["matched_step_s"], row["matched_val_loss"]),
                             ("FINISHED", "1700", "35"))
        extra = {k: v for k, v in pairs.items() if v["ns"] != "5"}
        self.assertEqual(len(extra), 6)
        runtime = records(archive / "runtime.csv")
        self.assertCountEqual([r["run_id"] for r in runtime], list(extra))
        for row in runtime:
            run = extra[row["run_id"]]
            self.assertEqual(run["commit"], "288f453f06b3b9523bee7cc1b4c628230a0a9f6a")
            self.assertEqual(row["exit_code"], "0")
            self.assertEqual(row["name"], run["name"])
            self.assertEqual(float(row["trainer_s"]), float(run["seconds"]))

    def test_t4_scenario_preserves_overhead_and_excludes_warmup(self):
        baseline = dict(steps=1700, step_s=2, seconds=4000)
        extra = dict(ns=7, step_ms=2000, seconds=4000)
        expected = 2 * (620 + 3380 * 736 / 300) / 3600
        self.assertAlmostEqual(report_check.t4_scenario([baseline, extra]), expected)

    def test_interpolation_scale(self):
        rows = [dict(seed=s, opt=opt, steps=steps, val_loss=loss) for s in ns.SEEDS
                for opt, steps, loss in [("AdamW", 1700, 4), ("Muon", 850, 5), ("Muon", 1020, 3)]]
        weight, linear, log_steps = report_check.interpolation(rows)
        self.assertEqual((weight, linear), (.5, 935))
        self.assertAlmostEqual(log_steps, (850 * 1020) ** .5)
        for r in rows:
            if r["opt"] == "AdamW":
                r["val_loss"] = 6
        with self.assertRaises(ValueError):
            report_check.interpolation(rows)

    def test_small_model_interpolation_ignores_sweep(self):
        rows = [dict(seed=s, opt=o, steps=n, val_loss=v) for s in ns.SEEDS
                for o, n, v in [("AdamW", 570, 5), ("Muon", 342, 6),
                                ("Muon", 456, 2), ("Muon", 570, 1)]]
        rows.append(dict(seed=0, opt="Muon", steps=143, val_loss=4))
        weight, linear, log_steps = report_check.interpolation(rows)
        self.assertEqual((weight, linear), (.25, 370.5))
        self.assertAlmostEqual(log_steps, 342 * (456 / 342) ** .25)
        with self.assertRaisesRegex(ValueError, "seeds"):
            report_check.interpolation(rows + [rows[1]])
        for r in rows:
            if r["steps"] == 342:
                r["val_loss"] = 9 if r["seed"] == 1 else 4
        self.assertIsNone(report_check.interpolation(rows, omit=1))
        self.assertIsNotNone(report_check.interpolation(rows, omit=2))
        for r in rows:
            if r["steps"] == 342:
                r["val_loss"] = 0
        with self.assertRaisesRegex(ValueError, "decrease"):
            report_check.interpolation(rows)

    def test_tracker_order_uses_step(self):
        history = [dict(step=0), dict(step=1, step_s=2.1), dict(step=2, step_s=2.3)]
        metrics = [dict(step=2, value=2.3, timestamp=1000), dict(step=1, value=2.1, timestamp=1100)]
        self.assertEqual(ns_tracking.check_series(metrics, history, "step_s"), [1100, 1000])
        for bad in [metrics[:1], metrics * 2, [metrics[0] | {"value": 2.4}, metrics[1]]]:
            with self.assertRaises(ValueError):
                ns_tracking.check_series(bad, history, "step_s")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_launch_rechecks_completed_runs_and_submits_only_missing_ones(self):
        names = [name for name, _, _ in ns.jobs()]
        done = self.root / "runs" / names[0]
        done.mkdir(parents=True)
        (done / "result.json").write_text("{}")
        result = dict(val_loss=4, step_s=2, run_id="test")
        with (patch.object(ns, "ROOT", self.root), patch.dict(ns.os.environ, FINEWEB=str(self.root)),
              patch.object(ns, "subprocess") as commands, patch("series.table") as table,
              patch.object(ns, "check_run", return_value=result) as verify, patch("builtins.print")):
            commands.check_output.side_effect = ["rev\n", b""]
            ns.launch()
        calls = [call.args[0] for call in commands.run.call_args_list]
        self.assertEqual(calls[0][:2], ["sha256sum", "-c"])
        self.assertEqual([(cmd[0], cmd[-1]) for cmd in calls[1:]], [("gpu-run", n) for n in names[1:]])
        self.assertEqual([call.args for call in verify.call_args_list],
                         [(self.root / "runs" / n, n, "rev") for n in names])
        self.assertEqual(table.call_count, len(names))

    def test_launch_stops_before_overwriting_incomplete_run(self):
        name, _, _ = next(ns.jobs())
        (self.root / "runs" / name).mkdir(parents=True)
        with (patch.object(ns, "ROOT", self.root), patch.dict(ns.os.environ, FINEWEB=str(self.root)),
              patch.object(ns, "subprocess") as commands):
            commands.check_output.side_effect = ["rev", b""]
            with self.assertRaisesRegex(FileExistsError, "Incomplete run"):
                ns.launch()
        commands.run.assert_called_once()
        self.assertEqual(commands.run.call_args.args[0][0], "sha256sum")

    def test_six_runs_match_b1(self):
        planned = list(ns.jobs())
        self.assertEqual(len(planned), 6)
        self.assertEqual({(k, s) for _, s, k in planned}, {(k, s) for k in (3, 7) for s in (1, 2, 3)})
        for name, seed, k in planned:
            base = ns.read(ns.baseline(seed) / "config.json")
            job = ns.ns_job(name)
            self.assertEqual((job["ns_steps"], job["seed"]), (k, seed))
            self.assertEqual(job["steps"] * ns.BATCH, 891289600)
            ns.check_conditions(base | job)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                ns.check_conditions(base | job | {"lr": job["lr"] / 10})
            with self.assertRaises(ValueError):
                ns.check_initial(job, 0.1)

    def test_config_has_no_extra_lr_factor(self):
        path = self.root / "plan.json"
        config = ns.read(ns.CONFIG)
        config["muon_lr"] *= 0.1
        path.write_text(json.dumps(config))
        with patch.object(ns, "CONFIG", path), self.assertRaises(ValueError):
            ns.ns_job("15M-NS3-s1")

    def test_strict_paired_predictions(self):
        rows = {(k, s): dict(ns=k, seed=s, name="fixture", val_loss=4., step_s=2.,
                              seconds=1., run_id="test", commit="test")
                for k in (3, 5, 7) for s in ns.SEEDS}
        rows[3, 1]["val_loss"] += .1
        rows[3, 3]["val_loss"] += .1
        rows[7, 2]["step_s"] += .01
        report = ns_report.report(rows)
        self.assertIn("2 из 3 пар. Ожидание подтвердилось", report)
        self.assertIn("1 из 3 пар. Ожидание не подтвердилось", report)

    def test_incomplete_series_has_no_report(self):
        with self.assertRaises(FileNotFoundError):
            ns_report.export(self.root, self.root / "summary")
        self.assertFalse((self.root / "summary").exists())

    def test_history_and_report(self):
        # Reuse the archived curves in a disposable test directory to exercise
        # validation and exact ties. No experimental result is produced here.
        for name, seed, k in ns.jobs():
            folder = self.root / name
            folder.mkdir()
            source = ns.baseline(seed)
            config = ns.read(source / "config.json") | ns.ns_job(name) | {"commit": "test"}
            result = ns.read(source / "result.json") | config | {"run_id": "test-" + name}
            (folder / "config.json").write_text(json.dumps(config))
            (folder / "result.json").write_text(json.dumps(result))
            shutil.copyfile(source / "history.jsonl", folder / "history.jsonl")
        out = self.root / "tables"
        ns_report.export(self.root, out)
        with (out / "paired.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(float(r["delta_loss"]) == float(r["delta_ms"]) == 0 for r in rows))
        self.assertEqual(len((out / "validation.csv").read_text().splitlines()), 9 * 35 + 1)
        with (out / "timing.csv").open(encoding="utf-8") as f:
            windows = list(csv.DictReader(f))
        self.assertEqual(len(windows), 9 * 34)
        for r in rows:
            group = [w for w in windows if (w["seed"], w["ns"]) == (r["seed"], r["ns"])]
            self.assertEqual([int(w["timed_steps"]) for w in group], [40] + [50] * 33)
            self.assertEqual([int(w["step"]) for w in group], list(range(50, 1701, 50)))
            total = sum(int(w["timed_steps"]) * float(w["mean_s"]) for w in group)
            self.assertAlmostEqual(total * 1000 / 1690, float(r["step_ms"]))
        with self.assertRaises(ValueError):
            ns.check_run(folder, name, revision="different")
        history = folder / "history.jsonl"
        history.write_text("\n".join(history.read_text().splitlines()[:-1]))
        with self.assertRaises(ValueError):
            ns.check_run(folder, name)


if __name__ == "__main__":
    unittest.main()
