"""Rebuild report evidence from archived logs, without training or network access."""

import argparse
import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
RECORDS = REPO / "source_code/records"
SANITY = RESULTS / "ns-sanity-20261029"
BATCH_TOKENS = 512 * 1024


def curve(path, pattern):
    text = path.read_text(encoding="utf-8")
    points = [(int(s), float(loss)) for s, loss in re.findall(pattern, text, re.MULTILINE)]
    steps = [s for s, _ in points]
    if not steps or steps[0] != 0 or steps != sorted(set(steps)):
        raise ValueError(f"{path}: missing or unordered validation steps")
    return points


def sanity_rows():
    for device in ("cpu", "cuda"):
        folder = SANITY / device
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        with (folder / "summary.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if report["errors"] or len(rows) != report["successful_cases"]:
            raise ValueError(f"{folder}: incomplete diagnostics")
        for steps in ("3", "5", "7"):
            cases = [r for r in rows if r["steps"] == steps and r["dtype"] == "bf16"]
            worst = max(cases, key=lambda r: float(r["relative_error_to_fp64"]))
            yield (device.upper(), steps, len(cases), worst["case"],
                   f"{worst['rows']}×{worst['cols']}", float(worst["relative_error_to_fp64"]))


def build(output):
    adam = curve(RECORDS / "060624_AdamW/f66d43d7-e449-4029-8adf-e8537bab49ea.log",
                 r"^s:(\d+) tel:([\d.]+)")
    pattern = r"^step:(\d+)/\d+ val_loss:([\d.]+)"
    muon = curve(RECORDS / "101024_Muon/eb5659d0-fb6a-49e5-a311-f1f89412f726.txt", pattern)
    log = RESULTS / "asis-bs8-it500-20261028-212152/stdout.log"
    pilot = curve(log, pattern)
    text = log.read_text(encoding="utf-8")
    if not re.search(r"^EXIT 0\b", text, re.M) or pilot[-1][0] != 500:
        raise ValueError("Incomplete 124M pilot")
    peak = re.search(r"peak memory consumption: (\d+) MiB", text)[1]
    curves = {"AdamW": adam, "Muon": muon, "Пилот": pilot}
    first = {k: next(s for s, loss in curves[k] if loss <= 3.28) for k in ("AdamW", "Muon")}
    lines = ["# Muon и AdamW. Данные до основного сравнения", "",
             "## Исходные прогоны авторов", "",
             "| Оптимизатор | Шагов | Токенов | Финальный val loss | Первый замер ≤ 3,28 |",
             "|---|---:|---:|---:|---:|"]
    for k in first:
        step, loss = curves[k][-1]
        tokens = f"{step * BATCH_TOKENS:,}".replace(",", " ")
        lines.append(f"| {k} | {step} | {tokens} | {loss} | {first[k]} |")
    lines += ["", f"Отношение полных бюджетов из записи 12 равно {adam[-1][0]} / {muon[-1][0]} "
              f"≈ **{adam[-1][0] / muon[-1][0]:.4f}**. Это ориентир 1,54 для сравнения на 15M. "
              f"Если брать первые замеры с loss ≤ 3,28, отношение будет "
              f"{first['AdamW']} / {first['Muon']} ≈ **{first['AdamW'] / first['Muon']:.4f}**. "
              "Кривые измерялись на разных шагах. Точный момент пересечения между замерами неизвестен.",
              "", "## Наш пробный запуск на RTX 4080 SUPER", "",
              f"На модели 124M за {pilot[-1][0]} шагов val loss снизился с {pilot[0][1]} до "
              f"{pilot[-1][1]:.4f}. Пиковый объём памяти составил {peak} МиБ. "
              "Этот запуск проверял работоспособность исходного рецепта на одной карте. "
              "Парного запуска AdamW с тем же бюджетом здесь нет.", "",
              "## Диагностика Newton–Schulz", "",
              "Для каждой матрицы сравнили BF16 с FP64 после одинакового числа итераций. "
              "В таблице приведён максимум относительной ошибки по норме Фробениуса в каждой группе.",
              "", "| Устройство | Итерации | Матриц | Спектр | Размер | Макс. ошибка |",
              "|---|---:|---:|---|---:|---:|"]
    for device, steps, count, case, shape, err in sanity_rows():
        lines.append(f"| {device} | {steps} | {count} | {case} | {shape} | {err:.6f} |")
    lines += ["", "Наибольшие расхождения приходятся на плохо обусловленные матрицы. "
              "Входы, давшие максимум, могут отличаться между строками. "
              "Эта проверка не показывает, какой вариант даст меньший loss при обучении GPT.",
              "", "## Источники в репозитории", "",
              "- Авторы, Figure 1 — журналы в `source_code/records/060624_AdamW/` "
              "и `source_code/records/101024_Muon/`.",
              f"- Пилот — `{log.relative_to(REPO).as_posix()}`.",
              "- Диагностика — `results/ns-sanity-20261029/{cpu,cuda}/summary.csv`."]
    output.mkdir(parents=True, exist_ok=False)
    (output / "evidence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (output / "validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "step", "tokens", "val_loss"])
        for label, points in curves.items():
            writer.writerows((label, s, s * BATCH_TOKENS, loss) for s, loss in points)
    return curves


def plot(output, curves):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    fig = Figure(figsize=(11.6, 5.2), dpi=145, facecolor="white")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.07, right=.97, top=.79, bottom=.22, wspace=.28)
    ink, gray = "#172c43", "#496075"
    fig.text(.07, .91, "Как менялся validation loss", fontsize=18, weight="bold", color=ink)
    for ax, title in zip((left, right), ("Figure 1  /  исходные логи авторов", "Пробный запуск 124M  /  RTX 4080 SUPER")):
        ax.set_title(title, fontsize=11, loc="left", color=ink, pad=11, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=gray, labelsize=9)
        ax.grid(axis="y", color="#dde6ed")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}".replace(".", ",")))
    left.set_xlabel("Миллиарды токенов", labelpad=9, color=gray)
    left.set_xlim(0, 5.15)
    left.set_ylim(3.21, 4.65)
    left.axhline(3.28, linestyle="--", color=gray, lw=1.1)
    left.text(.12, 3.315, "3,28", color=gray, fontsize=9)
    for label, color in (("AdamW", "#ac5128"), ("Muon", "#00776e")):
        x, y = zip(*curves[label])
        left.plot([v * BATCH_TOKENS / 1e9 for v in x], y, lw=2.2, color=color, label=label)
        left.scatter(x[-1] * BATCH_TOKENS / 1e9, y[-1], color=color, zorder=4, s=24)
    left.legend(frameon=False, loc="upper right", labelcolor=ink)
    x, y = zip(*curves["Пилот"])
    right.plot(x, y, marker="o", markersize=4, lw=2.2, color="#34588f")
    right.set_xlabel("Шаг обучения", labelpad=9, color=gray)
    right.set_ylim(3, 17)
    right.set_yticks([4, 8, 12, 16])
    right.annotate(f"{y[-1]:.4f}".replace(".", ","), (x[-1], y[-1]), xytext=(-10, 12),
                   textcoords="offset points", color="#34588f", ha="right", weight="bold")
    fig.text(.07, .045, "Слева показан участок с loss до 4,65. Справа — отдельный запуск Muon на 500 шагах. "
             "Шкалы графиков различаются.", color=gray, fontsize=9)
    fig.savefig(output / "validation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    curves = build(args.output)
    if args.plot:
        plot(args.output, curves)
