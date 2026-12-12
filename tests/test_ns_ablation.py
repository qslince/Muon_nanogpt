"""CPU-only tests. Run with python -m unittest discover -s tests."""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ns_ablation as ns
import train_ns as runner
from check_newton_schulz import newton_schulz


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.defs = runner.load_model_defs(cpu=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "tokens"
        runner.synthetic_data(self.data)
        self.series = self.root / "runs"
        ns.prepare(self.series, ns.SMOKE, smoke=True)

    def run_one(self, variant, seed=1, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.train(self.series / ns.name(variant, seed), self.data, self.defs, **kwargs)

    def test_schedule(self):
        c = dict(ns.SMOKE, warmup=2)
        self.assertEqual([runner.lr_factor(c, i) for i in range(6)], [0.5, 1, 1, 1, 1, 0.5])
        self.assertEqual(runner.lr_factor(dict(c, warmup=0, warmdown=0), 5), 1.0)

    def test_template_does_not_invent_rates(self):
        with self.assertRaisesRegex(ValueError, "muon_lr"):
            ns.prepare(self.root / "final", ns.read(ns.TEMPLATE))
        self.assertFalse((self.root / "final").exists())

    def test_final_configs_differ_only_in_seed_and_iterations(self):
        # Fixture only. No weights or real training data required.
        plan = dict(ns.read(ns.TEMPLATE), layers=8, width=384, heads=3, warmup=0, warmdown=500,
                    muon_lr=0.00036, adamw_lr=0.002, val_every=50, val_tokens=1048576)
        root = self.root / "fixture"
        version = dict(ns.code_version(), dirty=False)
        with patch.object(ns, "code_version", return_value=version):
            ns.prepare(root, plan)
        runs = [ns.read(p) for p in root.glob("*/config.json")]
        self.assertEqual(len(runs), 9)
        for c in runs:
            self.assertEqual(ns.check_config(c), plan)
            self.assertEqual(c["batch"] * c["context"] * c["steps"], 891289600)
        for invalid in (dict(steps=500), dict(heads=5), dict(muon_lr=0), dict(seeds=[0, 1, 2])):
            with self.assertRaises(ValueError):
                ns.validate(plan | invalid)

    def test_momentum_input_and_iterations(self):
        defs = self.defs
        for variant in ns.VARIANTS:
            c = ns.read(self.series / ns.name(variant, 1) / "config.json")
            torch.manual_seed(1)
            model = defs.GPT(defs.GPTConfig(vocab_size=64, n_layer=1, n_head=2, n_embd=32))
            head, muon = runner.optimizers(defs, model, c)
            self.assertIs(head.param_groups[0]["params"][0], model.transformer.wte.weight)
            self.assertEqual(muon.param_groups[0]["lr"], c["muon_lr"])
            batches, _ = runner.loaders(self.data, c)
            matrix = model.transformer.h[0].mlp.c_proj.weight
            buf = torch.zeros_like(matrix)
            for i in range(2):
                model.zero_grad(set_to_none=True)
                model(*batches.get(i, "cpu"))[1].backward()
                buf.mul_(0.95).add_(matrix.grad)
                direction = matrix.grad.add(buf, alpha=0.95)
                update = newton_schulz(direction, variant, torch.bfloat16)
                update *= max(update.shape) ** 0.5
                expected = matrix.detach().clone().add_(update.float(), alpha=-c["muon_lr"])
                head.step()
                muon.step()
                torch.testing.assert_close(matrix, expected, rtol=0, atol=0)
                torch.testing.assert_close(muon.state[matrix]["momentum_buffer"], buf)

    def test_restart_reproduces_continuous_loss(self):
        expected = self.run_one(5)
        original = self.series / ns.name(5, 1)
        metrics = ns.read(original / "metrics.json")
        self.series = self.root / "restart"
        ns.prepare(self.series, ns.SMOKE, smoke=True)
        self.run_one(5, stop_at=3)
        with self.assertRaises(ValueError):
            self.run_one(5)
        result = self.run_one(5, resume=True)
        resumed = ns.read(self.series / ns.name(5, 1) / "metrics.json")
        self.assertEqual(result["val_loss"], expected["val_loss"])
        self.assertEqual([r["train_loss"] for r in resumed[1:]], [r["train_loss"] for r in metrics[1:]])
        self.assertEqual((result["restarts"], result["timed_steps"]), (1, 2))
        for seed in [2, 3]:
            self.run_one(5, seed)
        ns.collect(self.series, baseline_only=True)
        with self.assertRaises(FileExistsError):
            self.run_one(5, resume=True)

    def test_restart_checks_data(self):
        self.run_one(3, stop_at=3)
        path = self.data / "fineweb_val_000000.bin"
        data = bytearray(path.read_bytes())
        data[-2] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "environment changed"):
            self.run_one(3, resume=True)

    def test_shard_boundary(self):
        paths = sorted(self.data.glob("*.bin"))
        loader = runner.Batches(paths, ns.SMOKE, 32)
        row, target = loader.get(31, "cpu")
        self.assertEqual(row[0, 0].item(), loader.shards[1][1][0])
        self.assertTrue(torch.equal(row.flatten()[1:], target.flatten()[:-1]))
        with self.assertRaises(ValueError):
            runner.Batches(paths[:1], ns.SMOKE, 32)

    def test_summary_accepts_matching_core_only(self):
        core = self.root / "core"
        core.mkdir()
        with self.assertRaises(FileNotFoundError):
            ns.collect(self.series)
        for seed in ns.SEEDS:
            for variant in ns.VARIANTS:
                self.run_one(variant, seed)
            label = ns.name(5, seed)
            (core / label).mkdir()
            shutil.copyfile(self.series / label / "config.json", core / label / "config.json")
            for filename in ("result.json", "metrics.json"):
                (self.series / label / filename).rename(core / label / filename)
        self.assertEqual(len(ns.collect(self.series, core, baseline_only=True)[0]), 3)
        ns.summarize(self.series, core)
        self.assertIn("синтетические", (self.series / "summary.md").read_text(encoding="utf-8"))
        self.assertEqual(len((self.series / "runs.csv").read_text().splitlines()), 10)
        path = core / ns.name(5, 2) / "result.json"
        original = ns.read(path)
        for change in (dict(step=5), dict(val_loss=float("inf")), dict(data={}), dict(parameters={}),
                       dict(environment={}), dict(config=dict(original["config"], seed=1))):
            path.write_text(json.dumps(original | change), encoding="utf-8")
            with self.assertRaises(ValueError):
                ns.collect(self.series, core)

    def test_strict_paired_predictions(self):
        rows = {(k, s): dict(ns=k, seed=s, val_loss=4.0, step_ms=20.0, restarts=0)
                for k in ns.VARIANTS for s in ns.SEEDS}
        rows[3, 1]["val_loss"] += 0.1
        rows[3, 3]["val_loss"] += 0.1
        rows[7, 2]["step_ms"] += 1.0
        with patch.object(ns, "collect", return_value=(rows, dict(mode="fineweb", commit="test", steps=1700))):
            ns.summarize(self.series)
        report = (self.series / "summary.md").read_text(encoding="utf-8")
        self.assertIn("2 из 3 пар. Ожидание подтвердилось", report)
        self.assertIn("1 из 3 пар. Ожидание не подтвердилось", report)


if __name__ == "__main__":
    unittest.main()
