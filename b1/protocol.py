import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
STEPS = {"15M": 1700, "5M": 570}
GRID = {"AdamW": np.geomspace(1e-4, 3e-3, 6), "Muon": np.geomspace(3.6e-5, 3.6e-3, 6)}
BATCH = 512 * 1024


def model_config(size):
    path = ROOT.parent / "configs" / f"model-{size.lower()}.json"
    shape = json.loads(path.read_text())
    assert set(shape) == {"n_layer", "n_head", "n_embd"}
    assert shape["n_embd"] == 128 * shape["n_head"]
    return shape


def plan(size):
    total = STEPS[size]
    for opt, grid in GRID.items():
        for i, lr in enumerate(grid, 1):
            yield dict(name=f"{size}-{opt}-lr{i}", size=size, stage="sweep", opt=opt, seed=0, steps=(total + 2) // 4, lr=float(lr))

    for seed in (1, 2, 3):
        for opt, pct in [("AdamW", 100), ("Muon", 60), ("Muon", 80), ("Muon", 100), ("Muon", 50)]:
            stage = "reserve" if pct == 50 else "final"
            yield dict(name=f"{size}-{opt}-{pct}-s{seed}", size=size, stage=stage, opt=opt, seed=seed, steps=total * pct // 100)


def results(size):
    for job in plan(size):
        path = ROOT / "runs" / job["name"] / "result.json"
        if path.exists():
            row = json.loads(path.read_text())
            assert job.items() <= row.items()
            yield row


def best(rows, opt):
    trials = [r for r in rows if r["stage"] == "sweep" and r["opt"] == opt]
    if sorted(r["lr"] for r in trials) != list(GRID[opt]):
        raise ValueError(f"{opt}: требуется полная сетка")
    winner = min(trials, key=lambda r: r["val_loss"])
    if any(r["val_loss"] <= winner["val_loss"] for r in trials if r["lr"] in GRID[opt][[0, -1]]):
        raise ValueError(f"{opt}: минимум на границе. Нужна запись в DECISIONS.md")
    return winner["lr"]


def configure(job, rows):
    if job["stage"] == "sweep" and job["opt"] == "AdamW":
        return dict(job, head_lr=job["lr"])
    head = best(rows, "AdamW")
    if job["stage"] == "sweep":
        return dict(job, head_lr=head)
    muon = best(rows, "Muon")
    if job["stage"] == "reserve" and not need_reserve(rows):
        raise ValueError("Нет основания для бюджета 50%")
    return dict(job, head_lr=head, lr=muon if job["opt"] == "Muon" else head)


def need_reserve(rows):
    main = [r for r in rows if r["stage"] == "final"]
    if len(main) != 12:
        raise ValueError("Нужны все 12 финалов")
    full = STEPS[main[0]["size"]]
    target = mean(r["val_loss"] for r in main if r["opt"] == "AdamW")
    return mean(r["val_loss"] for r in main if r["steps"] == full * 6 // 10) < target


def estimate(rows):
    reserve = need_reserve(rows)
    finals = [r for r in rows if r["stage"] == "final" or (reserve and r["stage"] == "reserve")]
    adam = {r["seed"]: r for r in finals if r["opt"] == "AdamW"}
    muon = {(r["steps"], r["seed"]): r for r in finals if r["opt"] == "Muon"}
    budgets = sorted({n for n, seed in muon})
    if len(muon) != 9 + 3 * reserve:
        return {"status": "Нужны три запуска на 50% бюджета"}

    target = mean(r["val_loss"] for r in adam.values())
    loss = [mean(muon[n, s]["val_loss"] for s in adam) for n in budgets]
    wall = [mean(muon[n, s]["seconds"] for s in adam) for n in budgets]
    full = budgets[-1]
    wins = sum(muon[full, s]["val_loss"] < adam[s]["val_loss"] for s in adam)
    info = dict(target=target, wins=wins)
    if not np.all(np.diff(loss) < 0):
        return dict(info, status="Немонотонная кривая, требуется разбор")
    if not loss[-1] <= target <= loss[0]:
        return dict(info, status="Цель вне диапазона, без экстраполяции")
    steps = float(np.interp(target, loss[::-1], budgets[::-1]))
    seconds = float(np.interp(steps, budgets, wall))
    ratio = full / steps
    status = "не воспроизвелось"
    if wins == 3 and ratio >= 1.10:
        status = "воспроизвелось" if 1.39 <= ratio <= 1.70 else "есть направление, величина отличается"
    return dict(info, steps=steps, R_tok=ratio, R_time=mean(r["seconds"] for r in adam.values()) / seconds, status=status)
