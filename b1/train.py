from time import perf_counter, time

START = perf_counter()

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import torch
import torch.distributed as dist
import mlflow
from mlflow.entities import Metric

from protocol import BATCH, ROOT, STEPS, configure, model_config, plan, results

# В исходнике обучение начинается сразу после определений.
source = ROOT.parent / "source_code/train_gpt2.py"
definitions, marker, _ = source.read_text().partition("# int main")
assert marker
gpt = ModuleType("original_gpt")
sys.modules[gpt.__name__] = gpt
exec(compile(definitions, str(source), "exec"), gpt.__dict__)


def optimizers(model, job):
    head = model.lm_head.parameters() if job["opt"] == "Muon" else model.parameters()
    adam = torch.optim.AdamW(head, lr=job["head_lr"], betas=(0.9, 0.95), weight_decay=0, fused=True)
    if job["opt"] == "AdamW":
        return [adam]
    return [adam, gpt.Muon(model.transformer.h.parameters(), lr=job["lr"],
                           backend_steps=job.get("ns_steps", 5))]


def train(job, model, train_data, val_data, run_id, log, accum=64, checks=1280):
    client = mlflow.MlflowClient()
    metrics = []
    opts = optimizers(model, job)
    steps = job["steps"]
    decay = round(0.30 * steps)
    model = torch.compile(model)
    times = []
    for step in range(steps + 1):
        row = dict(step=step, tokens=step * accum * train_data.B * train_data.T)
        if step:
            model.train()
            torch.cuda.synchronize()
            start = perf_counter()
            avg = torch.zeros((), device="cuda")
            for _ in range(accum):
                x, y = train_data.next_batch()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, return_logits=False)
                avg += loss.detach() / accum
                loss.backward()
            for p in model.parameters():
                p.grad.div_(accum)
            factor = min(1., (steps - step + 1) / decay)
            for opt in opts:
                opt.param_groups[0]["lr"] = opt.defaults["lr"] * factor
                opt.step()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(perf_counter() - start)
            row.update(train_loss=avg.item(), step_s=times[-1], lr_used=job["lr"] * factor)

        if step % 50 == 0 or step == steps:
            model.eval()
            val_data.reset()
            total = torch.zeros((), device="cuda", dtype=torch.float64)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(checks):
                    x, y = val_data.next_batch()
                    _, loss = model(x, y, return_logits=False)
                    total += loss.double() / checks
            torch.cuda.synchronize()
            row["val_loss"] = total.item()
            print(step, row["val_loss"], flush=True)
        row["seconds"] = perf_counter() - START
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        stamp = int(time() * 1000)
        metrics.extend(Metric(k, v, stamp, step) for k, v in row.items() if k != "step")
        if "val_loss" in row:
            client.log_batch(run_id, metrics=metrics)
            metrics.clear()
            if job.get("stage") == "NS":
                from ns import check_initial, save_checkpoint
                if step == 0:
                    check_initial(job, row["val_loss"])
                elif step % job["checkpoint_every"] == 0 or step == steps:
                    save_checkpoint(job, step, model._orig_mod, opts, train_data)
    elapsed = sum(times[10:]) / len(times[10:])
    return dict(job, val_loss=row["val_loss"], seconds=row["seconds"], step_s=elapsed, tokens=row["tokens"], tok_s=row["tokens"] / steps / elapsed)


def main(name):
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050").rstrip("/")
    mlflow.set_tracking_uri(uri)
    if name.startswith("15M-NS"):
        from ns import ns_job
        job = ns_job(name)
    else:
        job = next(j for size in STEPS for j in plan(size) if j["name"] == name)
    size = job["size"]
    shape = model_config(size)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "b1/*.py", "configs/model-*.json", "b1/README.md", "b1/fineweb.sha256", "source_code/train_gpt2.py", "docs/pre-registration.md"], cwd=ROOT.parent):
        sys.exit("До серии фиксируется код и протокол")
    if job["stage"] != "NS":
        rows = list(results(size))
        assert all(r["commit"] == revision and r["tracker"] == uri for r in rows)
        job = configure(job, rows)
    data = Path(os.environ["FINEWEB"])
    names = [line.split()[1] for line in (ROOT / "fineweb.sha256").read_text().splitlines()]
    assert sorted(p.name for p in data.glob("fineweb_*.bin")) == names
    train_data = gpt.DistributedDataLoader(str(data / "fineweb_train_*.bin"), 8, 1024, 0, 1)
    val_data = gpt.DistributedDataLoader(str(data / "fineweb_val_*.bin"), 8, 1024, 0, 1)
    assert train_data.ntok_total >= BATCH * job["steps"] and len(val_data.files) == 1
    torch.manual_seed(job["seed"])
    model = gpt.GPT(gpt.GPTConfig(**shape)).cuda()
    job.update(tracker=uri, project="muon-vs-adamw", owner=Path.home().name)
    job.update(shape=shape, commit=revision, params=sum(p.numel() for p in model.parameters()), hidden=sum(p.numel() for p in model.transformer.h.parameters()))
    job.update(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), python=sys.version.split()[0], mlflow_version=mlflow.__version__)
    assert "4080 SUPER" in job["gpu"]
    if job["stage"] == "NS":
        from ns import check_conditions
        check_conditions(job)
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(job, indent=2))
    torch._inductor.config.coordinate_descent_tuning = True
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group("nccl", init_method=f"file://{tmp}/init", rank=0, world_size=1, device_id=torch.device("cuda:0"))
        experiment = mlflow.set_experiment(job["project"])
        tags = {k: job[k] for k in ("owner", "size", "stage", "opt", "commit")}
        if job["stage"] == "NS":
            tags["ns_steps"] = str(job["ns_steps"])
        with mlflow.start_run(run_name=name, tags=tags) as run:
            run_id = run.info.run_id
            mlflow.log_params(job)
            with (out / "history.jsonl").open("x") as log:
                result = train(job, model, train_data, val_data, run_id, log)
            result["url"] = f"{uri}/#/experiments/{experiment.experiment_id}/runs/{run_id}"
            result["run_id"] = run_id
            mlflow.log_metrics({"mean_step_s": result["step_s"], "tok_s": result["tok_s"]}, step=job["steps"])
            mlflow.log_artifact(str(out / "history.jsonl"))
            mlflow.log_artifact(str(out / "config.json"))
            mlflow.log_dict(result, "result.json")
        dist.destroy_process_group()
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
