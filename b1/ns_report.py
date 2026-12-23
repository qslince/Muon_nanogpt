"""Recompute the nine paired NS observations from the B1 and C run histories."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from ns import SEEDS, baseline, check_run, jobs
from verify import COMMIT, validate


def collect(runs):
    archive = validate()
    rows = {(5, r["seed"]): r for r in archive
            if r["opt"] == "Muon" and r["stage"] == "final" and r["steps"] == 1700}
    revision = None
    for name, seed, ns in jobs():
        row = check_run(runs / name, name, revision)
        revision = row["commit"]
        rows[ns, seed] = row
    if len(rows) != 9 or len({r["run_id"] for r in rows.values()}) != 9:
        raise ValueError("Nine distinct runs required")
    return rows


def paired(rows):
    for ns in (3, 5, 7):
        for seed in SEEDS:
            run = rows[ns, seed]
            base = rows[5, seed]
            yield dict(ns=ns, seed=seed, name=run["name"], val_loss=run["val_loss"],
                       step_ms=1000 * run["step_s"],
                       delta_loss=run["val_loss"] - base["val_loss"],
                       delta_ms=1000 * (run["step_s"] - base["step_s"]),
                       seconds=run["seconds"], commit=run["commit"], run_id=run["run_id"])


def report(rows):
    pairs = list(paired(rows))
    cost = sum(r["seconds"] for r in pairs if r["ns"] != 5) / 3600
    lines = ["# Число итераций Newton–Schulz на 15M", "",
             "По 1700 шагов и 891 289 600 токенов на прогон. Сиды 1, 2 и 3. "
             "В таблице среднее и выборочное стандартное отклонение по трём сидам. "
             "Из времени шага исключены первые десять шагов, валидация и запись на диск.",
             "", "| Итерации | Финальный val loss | Время шага, мс |",
             "|---:|---:|---:|"]
    for ns in (3, 5, 7):
        cells = []
        for key, places in (("val_loss", 6), ("step_ms", 2)):
            values = [r[key] for r in pairs if r["ns"] == ns]
            cells.append(f"{mean(values):.{places}f} ± {stdev(values):.{places}f}")
        lines.append(f"| {ns} | {cells[0]} | {cells[1]} |")
    lines += ["", "## Сравнение внутри каждого сида", "",
              "| Сид | Loss при 3 минус loss при 5 | Шаг при 7 минус шаг при 5, мс |",
              "|---:|---:|---:|"]
    for seed in SEEDS:
        loss = rows[3, seed]["val_loss"] - rows[5, seed]["val_loss"]
        time = 1000 * (rows[7, seed]["step_s"] - rows[5, seed]["step_s"])
        lines.append(f"| {seed} | {loss:+.7f} | {time:+.3f} |")
    lines += ["", "## Проверка ожиданий", ""]
    for ns, key, title in ((3, "delta_loss", "Три итерации дали больший loss, чем пять"),
                           (7, "delta_ms", "Семь итераций заняли больше времени за шаг, чем пять")):
        wins = sum(r[key] > 0 for r in pairs if r["ns"] == ns)
        answer = "подтвердилось" if wins >= 2 else "не подтвердилось"
        lines.append(f"- {title}, в {wins} из 3 пар. Ожидание {answer}.")
    lines += ["", "Доли пар описывают три наблюдения при фиксированном порядке данных. "
              "Замеры NS=5 выполнены в другой серии на той же карте. Нагрузка и частоты GPU "
              "могли различаться. Скорость обучения подбиралась для пяти итераций и затем "
              "использовалась во всех вариантах.",
              "", f"Коммит B1 для NS=5 — {COMMIT[:10]}. Коммит C — {rows[3,1]['commit'][:10]}. "
              f"Шесть новых прогонов заняли {cost:.2f} ч до последней валидации, без очереди. "
              "Базовые прогоны уже учтены в бюджете B1."]
    return "\n".join(lines) + "\n"


def intervals(history):
    """Keep the original validation grid. Weight timing windows by their step count."""
    times = []
    for row in history:
        if row["step"] > 10:
            times.append(row["step_s"])
        if row["step"] and "val_loss" in row:
            yield dict(step=row["step"], val_loss=row["val_loss"],
                       timed_steps=len(times), mean_s=mean(times))
            times.clear()


def export(runs, out, plot=False):
    if not __debug__:
        raise ValueError("Run without -O so history checks remain active")
    rows = collect(runs)
    pairs = list(paired(rows))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    traces = {}
    with (out / "validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ns", "seed", "step", "val_loss"])
        for r in pairs:
            folder = baseline(r["seed"]) if r["ns"] == 5 else runs / r["name"]
            with (folder / "history.jsonl").open(encoding="utf-8") as stream:
                history = list(map(json.loads, stream))
            for point in history:
                if "val_loss" in point:
                    writer.writerow([r["ns"], r["seed"], point["step"], point["val_loss"]])
            traces[r["ns"], r["seed"]] = list(intervals(history))
    with (out / "timing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ns", "seed", "step", "val_loss", "timed_steps", "mean_s"])
        writer.writeheader()
        for (ns, seed), points in traces.items():
            writer.writerows(dict(point, ns=ns, seed=seed) for point in points)
    (out / "summary.md").write_text(report(rows), encoding="utf-8")
    if plot:
        from ns_plots import comparison, history_plot
        comparison(out, pairs)
        history_plot(out, traces)
    print(out / "summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory containing the six 15M-NS* folders")
    parser.add_argument("out", type=Path, help="New directory for tables")
    parser.add_argument("--plot", action="store_true", help="Also draw paired differences and trajectories")
    args = parser.parse_args()
    export(args.runs, args.out, args.plot)
