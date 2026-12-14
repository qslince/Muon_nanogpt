"""Read back the nine MLflow runs. Run on the team server after training."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from ns import baseline, read
from ns_report import collect, paired


def get(endpoint, **params):
    url = "http://127.0.0.1:5050/api/2.0/mlflow/" + endpoint + "?" + urlencode(params)
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def check_series(metrics, history, key):
    # Wall-clock time can jump backwards. Use training step as the join key.
    ordered = sorted(metrics, key=lambda m: m["step"])
    expected = [(r["step"], r[key]) for r in history if key in r]
    if [(m["step"], m["value"]) for m in ordered] != expected:
        raise ValueError(f"{key}: MLflow history differs from the training log")
    return [m["timestamp"] for m in ordered]


def audit(folder):
    config = read(folder / "config.json")
    result = read(folder / "result.json")
    run_id = result["run_id"]
    run = get("runs/get", run_id=run_id)["run"]
    info, data = run["info"], run["data"]
    if info["run_name"] != folder.name or info["status"] != "FINISHED" or info["run_id"] != run_id:
        raise ValueError(f"{folder.name}: wrong run or not finished")
    params = {p["key"]: p["value"] for p in data["params"]}
    if any(params.get(k) != str(v) for k, v in config.items()):
        raise ValueError(f"{folder.name}: different parameters")
    logged = {m["key"]: m["value"] for m in data["metrics"]}
    if logged["mean_step_s"] != result["step_s"] or logged["tok_s"] != result["tok_s"]:
        raise ValueError(f"{folder.name}: different final speed")
    history = list(map(json.loads, (folder / "history.jsonl").read_text().splitlines()))
    times = {}
    for key in ("val_loss", "step_s"):
        response = get("metrics/get-history", run_id=run_id, metric_key=key, max_results=5000)
        if response.get("next_page_token"):
            raise ValueError(f"{folder.name}: incomplete response")
        times[key] = check_series(response["metrics"], history, key)
    stamps = times["step_s"]
    changes = [b - a for a, b in zip(stamps, stamps[1:])]
    return dict(name=folder.name, run_id=run_id, status=info["status"],
                matched_val_loss=len(times["val_loss"]), matched_step_s=len(stamps),
                backward_steps=sum(t < 0 for t in changes), repeated_timestamps=sum(t == 0 for t in changes),
                trainer_s=history[-1]["seconds"] - history[0]["seconds"],
                timestamp_s=(times["val_loss"][-1] - times["val_loss"][0]) / 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path, help="New CSV for the audit")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    rows = []
    for r in paired(collect(args.runs)):
        path = baseline(r["seed"]) if r["ns"] == 5 else args.runs / r["name"]
        rows.append(audit(path))
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(args.out)
