"""Recompute both sizes from the published histories, without MLflow or CUDA."""

import csv
import json
import sys
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "recorded"
# B1 uses a sibling import of protocol in both the trainer and verifier.
sys.path.insert(0, str(ROOT.parent))
sys.path.append(str(ROOT.parent / "b1"))

from b1.verify import COMMIT, check_history, validate as validate_b1
from protocol import BATCH, configure, estimate, model_config, need_reserve, plan


def validate():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    jobs = [job for job in plan("5M") if job["stage"] != "reserve"]
    assert {p.name for p in DATA.iterdir() if p.is_dir()} == {j["name"] for j in jobs}
    with (DATA / "summary.csv").open(encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert len(table) == len(jobs) == 24
    rows = []
    initial = {}
    for job in jobs:
        path = DATA / job["name"]
        config = json.loads((path / "config.json").read_text())
        result = json.loads((path / "result.json").read_text())
        assert configure(job, rows).items() <= config.items(), path
        assert config.items() <= result.items(), path
        assert config["commit"] == COMMIT and config["shape"] == model_config("5M")
        assert (config["hidden"], config["params"]) == (4718592, 17596416)
        history, speed = check_history(path / "history.jsonl", config)
        assert len(history) == job["steps"] + 1
        start = history[0]["val_loss"]
        assert isclose(initial.setdefault(job["seed"], start), start, abs_tol=1e-5)
        for key in ("val_loss", "tokens", "seconds"):
            assert result[key] == history[-1][key], (path, key)
        assert isclose(speed, result["step_s"]) and isclose(BATCH / speed, result["tok_s"])
        entry, = [r for r in table if r["name"] == job["name"]]
        assert all(str(result[k]) == v for k, v in entry.items()), path
        rows.append(result)
    assert len({r["run_id"] for r in rows}) == 24 and not need_reserve(rows)
    saved = json.loads((DATA / "estimate.json").read_text())
    assert dict(completed=len(rows), **estimate(rows)) == saved
    return rows


def compare(rows):
    """Check the interpolation used by B1 and also apply decision 12."""
    effect = estimate(rows)
    finals = [r for r in rows if r["seed"]]
    adam = [r for r in finals if r["opt"] == "AdamW"]
    muon = [r for r in finals if r["opt"] == "Muon"]
    target = mean(r["val_loss"] for r in adam)
    budgets = sorted({r["steps"] for r in muon})
    loss = [mean(r["val_loss"] for r in muon if r["steps"] == n) for n in budgets]
    wall = [mean(r["seconds"] for r in muon if r["steps"] == n) for n in budgets]
    i, = [i for i in range(len(loss) - 1) if loss[i] >= target > loss[i + 1]]
    fraction = (loss[i] - target) / (loss[i] - loss[i + 1])
    lo, hi = budgets[i:i + 2]
    steps = lo + fraction * (hi - lo)
    seconds = wall[i] + fraction * (wall[i + 1] - wall[i])
    assert isclose(effect["R_tok"], budgets[-1] / steps)
    assert isclose(effect["R_time"], mean(r["seconds"] for r in adam) / seconds)
    log_steps = lo * (hi / lo) ** fraction
    return dict(**effect, minutes=seconds / 60, R_tok_log=budgets[-1] / log_steps)


if __name__ == "__main__":
    small, large = validate(), validate_b1()
    for key in ("commit", "gpu", "torch", "cuda", "python", "mlflow_version"):
        assert len({r[key] for r in small + large}) == 1, key
    for rows in (small, large):
        print(rows[0]["size"], len(rows), "OK", compare(rows))
        print("GPU-h", round(sum(r["seconds"] for r in rows) / 3600, 3))
        for opt, n in sorted({(r["opt"], r["steps"]) for r in rows if r["seed"]}):
            group = [r for r in rows if (r["opt"], r["steps"]) == (opt, n)]
            loss = [r["val_loss"] for r in group]
            minutes = mean(r["seconds"] for r in group) / 60
            print(opt, n, f"{mean(loss):.5f} ± {stdev(loss):.5f}, {minutes:.2f} min")
