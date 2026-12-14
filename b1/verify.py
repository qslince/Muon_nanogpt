"""Проверка опубликованной серии без GPU, MLflow и доступа к данным."""
import csv
import json
from math import isclose, isfinite
from statistics import mean, stdev

from protocol import BATCH, ROOT, configure, estimate, model_config, need_reserve, plan

DATA = ROOT / "recorded"
COMMIT = "30e73c6e0c8da06d78ea86102c33630472857a1c"


def check_history(path, config):
    history = list(map(json.loads, path.read_text().splitlines()))
    steps = config["steps"]
    decay = round(0.30 * steps)
    times = []
    for i, row in enumerate(history):
        assert row["step"] == i and row["tokens"] == i * BATCH, (path, i)
        assert all(map(isfinite, row.values()))
        assert ("val_loss" in row) == (i % 50 == 0 or i == steps)
        if i:
            assert row["seconds"] > history[i - 1]["seconds"]
            assert row["step_s"] > 0 and row["train_loss"] > 0
            assert isclose(row["lr_used"], config["lr"] * min(1, (steps - i + 1) / decay))
            times.append(row["step_s"])
    return history, mean(times[10:])


def validate():
    rows = []
    jobs = list(plan("15M"))
    assert {p.name for p in DATA.iterdir() if p.is_dir()} == {j["name"] for j in jobs}
    with (DATA / "summary.csv").open(encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert len(table) == len(jobs) == 27
    initial = {}
    for job in sorted(jobs, key=lambda j: j["stage"] == "reserve"):
        folder = DATA / job["name"]
        config = json.loads((folder / "config.json").read_text())
        result = json.loads((folder / "result.json").read_text())
        assert config.items() <= result.items()
        assert config["commit"] == COMMIT and config["shape"] == model_config("15M")
        assert (config["hidden"], config["params"]) == (14155776, 33472512)
        for key, value in configure(job, rows).items():
            assert isclose(value, config[key]) if isinstance(value, float) else value == config[key]
        history, speed = check_history(folder / "history.jsonl", config)
        assert len(history) == job["steps"] + 1
        assert isclose(initial.setdefault(job["seed"], history[0]["val_loss"]), history[0]["val_loss"], abs_tol=1e-5)
        for key in ("val_loss", "tokens", "seconds"):
            assert result[key] == history[-1][key]
        assert isclose(speed, result["step_s"]) and isclose(BATCH / speed, result["tok_s"])
        entry, = [r for r in table if r["name"] == job["name"]]
        assert all(str(result[k]) == v for k, v in entry.items())
        rows.append(result)
    assert len({r["run_id"] for r in rows}) == 27 and need_reserve(rows)
    retry = DATA / "15M-AdamW-100-s3" / "config.json"
    assert json.loads(retry.read_text()) == json.loads((ROOT / "interrupted/config.json").read_text())
    partial, _ = check_history(ROOT / "interrupted/history.jsonl", json.loads(retry.read_text()))
    assert partial[-1]["step"] == 628
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Запуск без флага -O")
    rows = validate()
    groups = {}
    for r in rows:
        if r["seed"]:
            groups.setdefault((r["opt"], r["steps"]), []).append(r)
    for key, group in sorted(groups.items()):
        loss = [r["val_loss"] for r in group]
        print(key, f"{mean(loss):.6f} ± {stdev(loss):.6f}")
    adam, low, high = [groups[k] for k in (("AdamW", 1700), ("Muon", 850), ("Muon", 1020))]
    def avg(group, field):
        return mean(r[field] for r in group)
    weight = (avg(low, "val_loss") - avg(adam, "val_loss")) / (avg(low, "val_loss") - avg(high, "val_loss"))
    seconds = (1 - weight) * avg(low, "seconds") + weight * avg(high, "seconds")
    effect = estimate(rows)
    assert 0 < weight < 1 and effect["wins"] == 3
    assert isclose(effect["R_tok"], 1700 / (850 + 170 * weight))
    assert isclose(effect["R_time"], avg(adam, "seconds") / seconds)
    print(effect)
    print("27 OK", round(sum(r["seconds"] for r in rows) / 3600, 3), "GPU-h")
