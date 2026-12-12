"""Prepare the matched Newton–Schulz runs and compare their final metrics."""

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "configs/ns-15m.json"
SEEDS = [1, 2, 3]
VARIANTS = [3, 5, 7]
FIXED = dict(seeds=SEEDS, ns_steps=VARIANTS, steps=1700, batch=512, context=1024, vocab=50304)
SMOKE = dict(
    seeds=SEEDS, ns_steps=VARIANTS, layers=1, heads=2, width=32, vocab=64,
    steps=6, batch=4, context=16, microbatch=2, muon_lr=0.00036, adamw_lr=0.002,
    warmup=1, warmdown=2, val_every=3, val_tokens=128, skip_timing=2, checkpoint_every=3,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def code_version():
    def git(*args):
        return subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()

    files = ("source_code/train_gpt2.py", "scripts/train_ns.py", "scripts/ns_ablation.py")
    digest = hashlib.sha256()
    for name in files:
        digest.update((REPO / name).read_text(encoding="utf-8").encode())
    return dict(commit=git("rev-parse", "HEAD"), code_sha256=digest.hexdigest(),
                dirty=bool(git("status", "--porcelain", "--", *files)))


def validate(c, smoke=False):
    if set(c) != set(SMOKE):
        raise ValueError(f"Unexpected or missing fields: {sorted(set(c) ^ set(SMOKE))}")
    missing = [k for k, v in c.items() if v is None]
    if missing:
        raise ValueError("Fill from the 15M core configuration: " + ", ".join(missing))
    for k, v in (SMOKE if smoke else FIXED).items():
        if c[k] != v:
            raise ValueError(f"Expected {k}={v}")
    for k, v in c.items():
        if k in ("seeds", "ns_steps"):
            if not all(type(i) is int for i in v):
                raise ValueError(k)
        elif k.endswith("_lr"):
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError(k)
        elif type(v) is not int or v < (0 if k in ("warmup", "warmdown", "val_every") else 1):
            raise ValueError(k)
    if c["width"] % (2 * c["heads"]):
        raise ValueError("Rotary attention requires an even head dimension")
    if c["batch"] % c["microbatch"] or c["val_tokens"] % (c["microbatch"] * c["context"]):
        raise ValueError("Incomplete train or validation microbatch")
    if c["warmup"] + c["warmdown"] > c["steps"] or c["skip_timing"] >= min(c["steps"], c["checkpoint_every"]):
        raise ValueError("Invalid schedule or timing window")


def name(ns, seed):
    return f"ns{ns}-seed{seed}"


def prepare(root, config, smoke=False):
    validate(config, smoke)
    version = code_version()
    if not smoke and version["dirty"]:
        raise ValueError("Commit the training code locally before preparing the final runs")
    root.mkdir(parents=True, exist_ok=False)
    common = {k: v for k, v in config.items() if k not in ("seeds", "ns_steps")}
    for seed in SEEDS:
        for ns in VARIANTS:
            folder = root / name(ns, seed)
            folder.mkdir()
            write(folder / "config.json", dict(**common, **version, seed=seed, ns_steps=ns,
                                                mode="smoke" if smoke else "fineweb"))
    write(root / "plan.json", config)


def check_config(c):
    if c["seed"] not in SEEDS or c["ns_steps"] not in VARIANTS or c["mode"] not in ("smoke", "fineweb"):
        raise ValueError("Unknown seed, variant or dataset")
    plan = {k: v for k, v in c.items() if k not in ("commit", "code_sha256", "dirty", "seed", "mode")}
    plan.update(seeds=SEEDS, ns_steps=VARIANTS)
    validate(plan, c["mode"] == "smoke")
    return plan


def collect(root, core=None, *, baseline_only=False):
    plan = read(root / "plan.json")
    rows = {}
    reference = None
    for ns in ([5] if baseline_only else VARIANTS):
        for seed in SEEDS:
            label = name(ns, seed)
            folder = (core if ns == 5 and core else root) / label
            result = read(folder / "result.json")
            c = result["config"]
            if (c != read(folder / "config.json") or c != read(root / label / "config.json")
                    or check_config(c) != plan or c["seed"] != seed or c["ns_steps"] != ns):
                raise ValueError(f"{label}: configuration mismatch")
            common = {k: v for k, v in c.items() if k not in ("seed", "ns_steps")}
            conditions = (common, result["environment"], result["data"], result["parameters"])
            expected = 12 * c["layers"] * c["width"] ** 2
            if result["parameters"] != dict(non_embedding=expected, total=expected + c["vocab"] * c["width"]):
                raise ValueError(f"{label}: wrong model size")
            if reference is None:
                reference = conditions
            if (conditions != reference or result["step"] != c["steps"]
                    or not 0 < result["timed_steps"] <= c["steps"] - c["skip_timing"]
                    or result["tokens"] != c["steps"] * c["batch"] * c["context"]):
                raise ValueError(f"{label}: different conditions or incomplete run")
            env = result["environment"]
            if c["mode"] == "fineweb" and (c["dirty"] or env["device"] == "cpu"
                                           or not env["compile"] or not env["tracker"]):
                raise ValueError(f"{label}: expected a clean GPU run")
            metrics = read(folder / "metrics.json")
            if [r["step"] for r in metrics] != list(range(c["steps"] + 1)):
                raise ValueError(f"{label}: missing or duplicate steps")
            if any(not math.isfinite(r["step_ms"]) or r["step_ms"] <= 0
                   or not math.isfinite(r["train_loss"]) for r in metrics[1:]):
                raise ValueError(f"{label}: invalid training history")
            segment_start = 0
            for i, row in enumerate(metrics[1:], 1):
                if row["run_id"] != metrics[i - 1]["run_id"]:
                    segment_start = i - 1
                if row["timed"] != (i - segment_start > c["skip_timing"]):
                    raise ValueError(f"{label}: different timing window")
            times = [r["step_ms"] for r in metrics[1:] if r["timed"]]
            if (len(times) != result["timed_steps"] or metrics[-1]["val_loss"] != result["val_loss"]
                    or not math.isclose(stats.mean(times), result["step_ms"])):
                raise ValueError(f"{label}: inconsistent metrics")
            for key in ("val_loss", "step_ms", "wall_s"):
                if not math.isfinite(result[key]) or result[key] <= 0:
                    raise ValueError(f"{label}: bad {key}")
            rows[ns, seed] = dict(ns=ns, seed=seed, val_loss=result["val_loss"],
                                  step_ms=result["step_ms"], wall_s=result["wall_s"],
                                  run_id=result["run_id"], restarts=result["restarts"],
                                  timed_steps=result["timed_steps"], initial_loss=metrics[0]["val_loss"])
            if not baseline_only and ns != 3:
                initial = rows[ns, seed]["initial_loss"]
                if not math.isclose(initial, rows[3, seed]["initial_loss"], rel_tol=1e-6):
                    raise ValueError(f"{label}: initial validation losses differ")
    return rows, reference[0]


def summarize(root, core=None):
    rows, common = collect(root, core)
    smoke = common["mode"] == "smoke"
    lines = ["# Проверка на CPU · синтетические данные" if smoke else "# Число итераций Newton–Schulz",
             "", f"Коммит `{common['commit'][:10]}`. На прогон {common['steps']} шагов. "
             "В таблице среднее и выборочное стандартное отклонение по трём сидам.", "",
             "| Итерации | Финальный val loss | Время шага, мс |",
             "|---:|---:|---:|"]
    for ns in VARIANTS:
        cells = []
        for key, precision in (("val_loss", 6), ("step_ms", 3)):
            values = [rows[ns, seed][key] for seed in SEEDS]
            cells.append(f"{stats.mean(values):.{precision}f} ± {stats.stdev(values):.{precision}f}")
        lines.append(f"| {ns} | {cells[0]} | {cells[1]} |")
    for (_, seed), row in rows.items():
        base = rows[5, seed]
        row["delta_loss"] = row["val_loss"] - base["val_loss"]
        row["delta_ms"] = row["step_ms"] - base["step_ms"]
    lines.append("")
    if smoke:
        lines.append("Проверка кода. Эти числа не оценивают гипотезы на FineWeb.")
    else:
        for ns, key, claim in ((3, "delta_loss", "Loss выше при 3 итерациях"),
                               (7, "delta_ms", "Шаг дольше при 7 итерациях")):
            wins = sum(rows[ns, s][key] > 0 for s in SEEDS)
            outcome = "подтвердилось" if wins >= 2 else "не подтвердилось"
            lines.append(f"- {claim}, чем при 5, в {wins} из 3 пар. Ожидание {outcome}.")
        if any(row["restarts"] for row in rows.values()):
            lines.append("\nПосле каждого перезапуска прогрев исключён заново. Число учтённых шагов указано в CSV.")
    with (root / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[3, 1].keys())
        writer.writeheader()
        writer.writerows(rows.values())
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(root / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "prepare", "smoke", "summary", "check-core"):
        sub = commands.add_parser(action)
        if action in ("plan", "prepare"):
            sub.add_argument("--config", type=Path, default=TEMPLATE)
        if action != "plan":
            sub.add_argument("root", type=Path)
        if action in ("summary", "check-core"):
            sub.add_argument("--core", type=Path, required=action == "check-core",
                             help="Directory with matching NS=5 runs")
    args = parser.parse_args()
    if args.action == "plan":
        c = read(args.config)
        print(f"NS {c['ns_steps']}, seeds {c['seeds']}, {c['steps'] * c['batch'] * c['context']:,} tokens/run")
        if any(v is None for v in c.values()):
            print("Pending:", ", ".join(k for k, v in c.items() if v is None))
        else:
            validate(c)
            print("Non-embedding parameters:", 12 * c["layers"] * c["width"] ** 2)
    elif args.action == "prepare":
        prepare(args.root, read(args.config))
    elif args.action == "check-core":
        collect(args.root, args.core, baseline_only=True)
        print("NS=5 matches the plan for seeds 1, 2 and 3. Other runs are checked at summary time.")
    elif args.action == "smoke":
        from train_ns import smoke_test
        prepare(args.root, SMOKE, smoke=True)
        smoke_test(args.root)
        summarize(args.root)
    else:
        summarize(args.root, args.core)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
