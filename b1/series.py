import csv
import json
import os
import subprocess
import sys
import tempfile

from protocol import ROOT, STEPS, configure, model_config, plan, results


def table():
    entries = []
    path = ROOT / "runs.csv"
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8") as file:
            previous = {r["name"]: r for r in csv.DictReader(file)}
    for size in STEPS:
        finished = {r["name"]: r for r in results(size)}
        for job in plan(size):
            name = job["name"]
            state = "pending" if job["stage"] != "reserve" else "conditional"
            if (ROOT / "runs" / name).exists():
                state = "done" if name in finished else "incomplete"
            record = dict(finished.get(name, job), owner="B1" if size == "15M" else "B2", state=state)
            if state in ("pending", "conditional") and previous.get(name, {}).get("state") == "done":
                record = previous.get(name, record)
            if not record.get("url"):
                record["url"] = previous.get(name, {}).get("url", "")
            entries.append(record)
    for ns in (3, 7):
        for seed in (1, 2, 3):
            name = f"15M-NS{ns}-s{seed}"
            folder = ROOT / "runs" / name
            result = folder / "result.json"
            row = previous.get(name, dict(name=name, owner="C", size="15M", opt="Muon",
                                          stage="NS", steps=1700, seed=seed, state="external"))
            if result.exists():
                row = dict(json.loads(result.read_text()), state="done", owner="C")
            elif folder.exists():
                row["state"] = "incomplete"
            entries.append(row)
    fields = "name owner size stage opt seed steps lr head_lr state val_loss step_s seconds gpu_h url commit run_id".split()
    with (ROOT / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in entries:
            if row.get("seconds"):
                row["gpu_h"] = round(float(row["seconds"]) / 3600, 5)
            writer.writerow(row)


def launch(size, stage):
    print(size, model_config(size), flush=True)
    subprocess.run(["sha256sum", "-c", str(ROOT / "fineweb.sha256")], cwd=os.environ["FINEWEB"], check=True)
    for job in plan(size):
        if job["stage"] != stage:
            continue
        rows = list(results(size))
        if any(r["name"] == job["name"] for r in rows):
            continue
        configure(job, rows)
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache, TRITON_CACHE_DIR=cache + "/triton")
            subprocess.run(["gpu-run", sys.executable, str(ROOT / "train.py"), job["name"]], env=env, check=True)
        table()


if __name__ == "__main__":
    table()
    if len(sys.argv) > 1:
        size, stage = sys.argv[1:]
        assert size in STEPS and stage in ("sweep", "final", "reserve")
        launch(size, stage)
