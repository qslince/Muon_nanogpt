"""Recompute the 15M report from archived files, without CUDA or an MLflow server."""

import csv
import json
import math
from statistics import mean, stdev

from ns import baseline
from ns_report import collect, intervals, paired
from protocol import ROOT, STEPS, estimate, model_config
from verify import validate

NS = ROOT.parent / "results/ns-ablation-20261215"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def interpolation(rows):
    """Use exactly the two budgets bracketing the 15M target in this snapshot."""
    def loss(opt, steps):
        values = {r["seed"]: r["val_loss"] for r in rows if r["opt"] == opt and r["steps"] == steps}
        assert set(values) == {1, 2, 3}
        return mean(values.values())

    target = loss("AdamW", 1700)
    lo, hi = loss("Muon", 850), loss("Muon", 1020)
    if not lo > target > hi:
        raise ValueError("The target is not bracketed by the 50% and 60% runs")
    weight = (lo - target) / (lo - hi)
    linear = 850 + weight * (1020 - 850)
    log_budget = 850 * (1020 / 850) ** weight
    return weight, linear, log_budget


def check_ns():
    pairs = list(paired(collect(NS / "recorded")))
    assert [{k: str(v) for k, v in p.items()} for p in pairs] == read_csv(NS / "tables/paired.csv")
    for p in pairs:
        print(p["name"], f"{p['val_loss']:.6f}", f"{p['step_ms']:.2f} ms",
              f"{p['delta_loss']:+.6f}", f"{p['delta_ms']:+.2f} ms")
    recorded = {p["run_id"]: p for p in pairs}
    assert all(p["commit"] == "288f453f06b3b9523bee7cc1b4c628230a0a9f6a" for p in pairs if p["ns"] != 5)
    curves, windows = [], []
    for p in pairs:
        folder = baseline(p["seed"]) if p["ns"] == 5 else NS / "recorded" / p["name"]
        history = list(map(json.loads, (folder / "history.jsonl").read_text().splitlines()))
        for r in history:
            if "val_loss" in r:
                curves.append(dict(ns=p["ns"], seed=p["seed"], step=r["step"], val_loss=r["val_loss"]))
        windows.extend(dict(ns=p["ns"], seed=p["seed"], **w) for w in intervals(history))
    for name, values in [("validation", curves), ("timing", windows)]:
        assert [{k: str(v) for k, v in r.items()} for r in values] == read_csv(NS / f"tables/{name}.csv")
    audit = read_csv(NS / "tracking.csv")
    assert len(audit) == len(recorded) == 9
    assert {r["run_id"] for r in audit} == set(recorded)
    for r in audit:
        assert r["name"] == recorded[r["run_id"]]["name"]
        assert (r["status"], r["matched_step_s"], r["matched_val_loss"]) == ("FINISHED", "1700", "35")

    queue = read_csv(NS / "runtime.csv")
    assert len(queue) == 6
    assert {r["run_id"] for r in queue} == {p["run_id"] for p in pairs if p["ns"] != 5}
    for r in queue:
        p = recorded[r["run_id"]]
        assert r["exit_code"] == "0" and r["name"] == p["name"]
        assert float(r["trainer_s"]) == p["seconds"] and float(r["launcher_s"]) > 0
    print("C hours:", {k: round(sum(float(r[k]) for r in queue) / 3600, 4)
                        for k in ("launcher_s", "trainer_s")})
    for k in (3, 5, 7):
        group = [r for r in pairs if r["ns"] == k]
        print("NS", k, "loss / step (ms)", *(summary(group, key) for key in ("val_loss", "step_ms")))
    for k, key in [(3, "delta_loss"), (7, "delta_ms"), (7, "delta_loss")]:
        d = [p[key] for p in pairs if p["ns"] == k]
        print("NS", k, key, *(f"{v:+.6f}" for v in d), "mean", round(mean(d), 6),
              "positive", sum(v > 0 for v in d), "/ 3")

    vals = {(r["ns"], r["seed"], r["step"]): r["val_loss"] for r in curves}
    assert len(vals) == len(curves) == 315
    for step in (250, 1700):
        for k in (3, 7):
            print(step, k, "minus 5", mean(vals[k, s, step] - vals[5, s, step] for s in (1, 2, 3)))
    count = sum(vals[7, s, i] < vals[5, s, i] < vals[3, s, i]
                for i in range(50, 1701, 50) for s in (1, 2, 3))
    print("Loss ordered 7 < 5 < 3:", count, "/ 102 comparisons within trajectories")


def summary(rows, key):
    x = [r[key] for r in rows]
    return f"{mean(x):.6f} ± {stdev(x):.6f}"


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the archive checks remain active")
    for size, steps in STEPS.items():
        cfg = model_config(size)
        hidden = 12 * cfg["n_layer"] * cfg["n_embd"] ** 2
        print(size, cfg, "blocks / total / steps", hidden, hidden + 50304 * cfg["n_embd"], steps)
    rows = validate()
    for r in sorted((r for r in rows if not r["seed"]), key=lambda r: r["name"]):
        print(r["name"], f"{r['lr']:.9f}", f"{r['val_loss']:.5f}")
    for opt, steps in [("AdamW", 1700), ("Muon", 850), ("Muon", 1020), ("Muon", 1360), ("Muon", 1700)]:
        group = sorted((r for r in rows if r["opt"] == opt and r["steps"] == steps), key=lambda r: r["seed"])
        print(opt, steps, *(f"{r['val_loss']:.5f}" for r in group), summary(group, "val_loss"),
              "minutes", round(mean(r["seconds"] for r in group) / 60, 2))
    effect = estimate(rows)
    weight, linear, log_budget = interpolation(rows)
    assert math.isclose(linear, effect["steps"]) and effect["wins"] == 3
    print("B1", effect)
    print("Weight", weight, "log budget steps", log_budget, "R_tok", 1700 / log_budget)
    for stage in ("sweep", "final", "reserve"):
        print(stage, "hours", sum(r["seconds"] for r in rows if r["stage"] == stage) / 3600)
    partial = ROOT / "interrupted/history.jsonl"
    print("B1 hours", sum(r["seconds"] for r in rows) / 3600,
          "interrupted separately", json.loads(partial.read_text().splitlines()[-1])["seconds"] / 3600)
    check_ns()


if __name__ == "__main__":
    main()
