"""Recompute both model sizes and the paired NS comparison from the archives."""

import csv
import json
import math
import sys
from statistics import mean, stdev

from ns import baseline
from ns_report import collect, intervals, paired
from protocol import ROOT, STEPS, estimate, model_config
from verify import validate

# The B2 verifier also imports the shared B1 protocol.
sys.path.insert(0, str(ROOT.parent))
from b2.verify import compare, validate as validate_small  # noqa: E402

NS = ROOT.parent / "results/ns-ablation-20261215"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def interpolation(rows, *, omit=None):
    """Find the two adjacent final budgets bracketing the AdamW target."""
    groups = {}
    for r in rows:
        if r["seed"]:
            groups.setdefault((r["opt"], r["steps"]), []).append(r)
    if any(sorted(r["seed"] for r in g) != [1, 2, 3] for g in groups.values()):
        raise ValueError("Expected seeds 1, 2, 3 exactly once per budget")

    def average(group):
        return mean(r["val_loss"] for r in group if r["seed"] != omit)

    adam, = [g for (opt, _), g in groups.items() if opt == "AdamW"]
    target = average(adam)
    curve = sorted((n, average(g))
                   for (opt, n), g in groups.items() if opt == "Muon")
    if any(a[1] <= b[1] for a, b in zip(curve, curve[1:])):
        raise ValueError("Muon losses must decrease with budget")
    for (lo, left), (hi, right) in zip(curve, curve[1:]):
        if left >= target >= right:
            weight = (left - target) / (left - right)
            return weight, lo + weight * (hi - lo), lo * (hi / lo) ** weight
    if omit is not None:
        return None  # The reduced sample may no longer bracket its own target.
    raise ValueError("The target is outside the observed budgets")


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
    return recorded


def summary(rows, key):
    x = [r[key] for r in rows]
    return f"{mean(x):.6f} ± {stdev(x):.6f}"


def t4_scenario(rows):
    """Estimate T4 time assuming bandwidth-limited steps (736 vs 300 GB/s) and fixed overhead."""
    bandwidth_ratio = (23 * 256 / 8) / 300
    hours = []
    for r in rows:
        step_s = r["step_ms"] / 1000 if "ns" in r else r["step_s"]
        steps = STEPS["15M"] if "ns" in r else r["steps"]
        timed = step_s * (steps - 10)
        hours.append((r["seconds"] - timed + timed * bandwidth_ratio) / 3600)
    return sum(hours)


def check_size(size, rows):
    full = STEPS[size]
    cfg = model_config(size)
    hidden = 12 * cfg["n_layer"] * cfg["n_embd"] ** 2
    print(size, cfg, "blocks / total / steps", hidden, hidden + 50304 * cfg["n_embd"], full)
    for r in sorted((r for r in rows if not r["seed"]), key=lambda r: r["name"]):
        print(r["name"], f"{r['lr']:.9f}", f"{r['val_loss']:.5f}")
    for opt, steps in sorted({(r["opt"], r["steps"]) for r in rows if r["seed"]}):
        group = sorted((r for r in rows if r["opt"] == opt and r["steps"] == steps), key=lambda r: r["seed"])
        print(opt, steps, *(f"{r['val_loss']:.5f}" for r in group), summary(group, "val_loss"),
              "minutes", round(mean(r["seconds"] for r in group) / 60, 2),
              "ms/step", round(1000 * mean(r["step_s"] for r in group), 2))
    effect = estimate(rows)
    weight, linear, log_budget = interpolation(rows)
    assert math.isclose(linear, effect["steps"]) and math.isclose(full / linear, effect["R_tok"])
    assert math.isclose(full / log_budget, compare(rows)["R_tok_log"])
    print(size, effect)
    print("Weight", weight, "log budget steps", log_budget, "R_tok", full / log_budget)
    for seed in (1, 2, 3):
        reduced = interpolation(rows, omit=seed)
        ratio = "outside observed budgets" if reduced is None else round(full / reduced[1], 3)
        print("Sensitivity without seed", seed, "R_tok", ratio)
    for stage in ("sweep", "final", "reserve"):
        print(stage, "hours", sum(r["seconds"] for r in rows if r["stage"] == stage) / 3600)
    print(size, "hours", sum(r["seconds"] for r in rows) / 3600)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so the archive checks remain active")
    large, small = validate(), validate_small()
    for key in ("commit", "gpu", "torch", "cuda", "python", "mlflow_version"):
        assert len({r[key] for r in large + small}) == 1, key
    check_size("15M", large)
    check_size("5M", small)
    pairs = check_ns()
    runs = {r["run_id"]: r for r in large + small}
    assert len(runs) == 51
    assert set(runs) & set(pairs) == {rid for rid, p in pairs.items() if p["ns"] == 5}
    runs.update(pairs)
    assert len(runs) == 57
    print(len(runs), "distinct runs, hours", sum(r["seconds"] for r in runs.values()) / 3600)
    extra = [r for r in pairs.values() if r["ns"] != 5]
    for name, group in [("15M", large), ("5M", small), ("NS extra", extra), ("all", runs.values())]:
        print("T4 scenario only, hours", name, round(t4_scenario(group), 2))
    partial = ROOT / "interrupted/history.jsonl"
    print("Interrupted separately", json.loads(partial.read_text().splitlines()[-1])["seconds"] / 3600)


if __name__ == "__main__":
    main()
