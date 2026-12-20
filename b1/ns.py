"""Validate the NS archive and print the matched 15M jobs without starting training."""

import argparse
import json
import math
from pathlib import Path

from protocol import BATCH, ROOT, STEPS, model_config
from verify import COMMIT, DATA, check_history, validate

CONFIG = ROOT.parent / "configs/ns-15m.json"
SEEDS = (1, 2, 3)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def baseline(seed):
    return DATA / f"15M-Muon-100-s{seed}"


def jobs():
    # Keep runs with the same seed together, alternate the order of the variants.
    for seed in SEEDS:
        for ns in ((3, 7) if seed != 2 else (7, 3)):
            yield f"15M-NS{ns}-s{seed}", seed, ns


def ns_job(name):
    _, seed, ns = next(j for j in jobs() if j[0] == name)
    base = read(baseline(seed) / "config.json")
    shape = model_config("15M")
    c = read(CONFIG)
    steps = STEPS["15M"]
    expected = dict(seeds=list(SEEDS), ns_steps=[3, 5, 7], layers=shape["n_layer"],
                    heads=shape["n_head"], width=shape["n_embd"], vocab=50304,
                    steps=steps, batch=512, context=1024, microbatch=8,
                    muon_lr=base["lr"], adamw_lr=base["head_lr"], warmup=0,
                    warmdown=round(.3 * steps), val_every=50, val_tokens=10485760,
                    skip_timing=10, checkpoint_every=250)
    if c != expected or base["commit"] != COMMIT or base["shape"] != shape:
        raise ValueError(f"{name}: protocol differs from the archived B1 run")
    return dict(name=name, seed=seed, ns_steps=ns, stage="NS", size="15M", opt="Muon",
                steps=steps, head_lr=c["adamw_lr"], lr=c["muon_lr"],
                checkpoint_every=c["checkpoint_every"], baseline_commit=COMMIT)


def check_conditions(job):
    base = read(baseline(job["seed"]) / "config.json")
    for key in ("seed", "size", "steps", "opt", "lr", "head_lr", "shape", "gpu", "torch", "cuda",
                "python", "mlflow_version", "tracker", "project", "params", "hidden"):
        if job[key] != base[key]:
            raise ValueError(f"{job['name']}: mismatch in {key}")


def check_initial(job, loss):
    with (baseline(job["seed"]) / "history.jsonl").open() as f:
        initial = json.loads(next(f))["val_loss"]
    if not math.isclose(loss, initial, abs_tol=1e-5):
        raise ValueError(f"Different initial loss: {loss} vs {initial}")


def check_run(folder, name, revision=None):
    config = read(folder / "config.json")
    result = read(folder / "result.json")
    if not ns_job(name).items() <= config.items() or not config.items() <= result.items():
        raise ValueError(f"{name}: configuration mismatch")
    if revision and config["commit"] != revision:
        raise ValueError(f"{name}: training code revision changed")
    check_conditions(config)
    history, step_s = check_history(folder / "history.jsonl", config)
    check_initial(config, history[0]["val_loss"])
    if (len(history) != config["steps"] + 1 or not math.isclose(result["step_s"], step_s)
            or not math.isclose(result["tok_s"], BATCH / step_s)
            or any(result[k] != history[-1][k] for k in ("val_loss", "tokens", "seconds"))):
        raise ValueError(f"{name}: invalid history or summary")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan"])
    parser.parse_args()
    if not __debug__:
        parser.error("Verification requires Python assertions")
    validate()
    for name, seed, ns in jobs():
        job = ns_job(name)
        print(name, job["steps"], job["lr"], job["head_lr"], "NS", ns, "seed", seed)


if __name__ == "__main__":
    main()
