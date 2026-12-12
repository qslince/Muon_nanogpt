"""Train one matched Muon run. The server entry point is scripts/run_ns.sh."""

# ruff: noqa: E402
import argparse
import hashlib
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

# Start before the expensive imports, after the queue grants access.
STARTED = time.perf_counter()

import numpy as np
import torch
import torch._inductor.config as inductor
from torch import nn
from torch.nn import functional as F

from ns_ablation import (
    REPO, SEEDS, VARIANTS, check_config, code_version, name, read, write,
)

# Same snapshot as results/ns-sanity-20261029. Ignore checkout line endings.
SOURCE_HASH = "943466fdb3f78438c8cc9db0a8a4b5524694c11d7fb9661ee4a07ae7647fa269"


def load_model_defs(cpu):
    """Reuse the pinned model and optimizer without starting the upstream DDP job."""
    path = REPO / "source_code/train_gpt2.py"
    source = path.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_HASH:
        raise ValueError("Unexpected upstream training script. Review changes before use.")
    start = source.index("def zeropower_via_svd")
    prefix = "\n" * source.count("\n", 0, start)
    source = prefix + source[start:source.index("# Our own simple Distributed Data Loader")]
    source = source.replace(r"\sim", r"\\sim")  # LaTeX in the upstream docstring
    # With one rank, summing updates across ranks is the identity.
    source = source.replace("dist.all_reduce(updates_flat, op=dist.ReduceOp.SUM)", "")
    if cpu:
        source = source.replace("device='cuda'", "device='cpu'").replace("@torch.compile", "")
    namespace = dict(torch=torch, nn=nn, F=F, dataclass=dataclass, __name__=__name__)
    exec(compile(source, str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


class Batches:
    """Random access by microbatch index, so a restart needs no data replay."""

    def __init__(self, paths, c, count):
        self.shape = (c["microbatch"], c["context"])
        self.size = math.prod(self.shape)
        self.shards = []
        self.hashes = {}
        for path in paths:
            with path.open("rb") as f:
                header = np.fromfile(f, dtype="<i4", count=256)
                if len(header) != 256 or tuple(header[:2]) != (20240520, 1):
                    raise ValueError(f"{path}: invalid FineWeb header")
                n = int(header[2])
                if path.stat().st_size != 1024 + 2 * n or n <= self.size:
                    raise ValueError(f"{path}: invalid token count")
                f.seek(0)
                self.hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
            tokens = np.memmap(path, dtype="<u2", mode="r", offset=1024)
            self.shards.append(((n - 1) // self.size, tokens))
        if sum(length for length, _ in self.shards) < count:
            raise ValueError(f"Need {count} microbatches without repeating data")

    def get(self, index, device):
        for length, tokens in self.shards:
            if index < length:
                start = index * self.size
                buf = tokens[start:start + self.size + 1].astype(np.int64)
                xy = torch.from_numpy(buf).to(device)
                return xy[:-1].view(self.shape), xy[1:].view(self.shape)
            index -= length
        raise IndexError(index)


def loaders(data, c):
    count = 1 if c["mode"] == "smoke" else 10
    files = [data / f"fineweb_train_{i:06d}.bin" for i in range(1, count + 1)]
    train = Batches(files, c, c["steps"] * (c["batch"] // c["microbatch"]))
    val = Batches([data / "fineweb_val_000000.bin"], c, c["val_tokens"] // train.size)
    return train, val


def lr_factor(c, i):
    if i < c["warmup"]:
        return (i + 1) / c["warmup"]
    if i >= c["steps"] - c["warmdown"] and c["warmdown"]:
        return (c["steps"] - i) / c["warmdown"]
    return 1.0


def optimizers(defs, model, c):
    head = torch.optim.AdamW(model.lm_head.parameters(), lr=c["adamw_lr"], betas=(0.9, 0.95),
                             weight_decay=0, fused=c["mode"] == "fineweb")
    muon = defs.Muon(model.transformer.h.parameters(), lr=c["muon_lr"], momentum=0.95,
                     nesterov=True, backend="newtonschulz5", backend_steps=c["ns_steps"])
    return head, muon


def train(folder, data, defs, *, resume=False, tracker=None, started=None, stop_at=None):
    """Use one optimizer step per global batch. stop_at is only for CPU restart tests."""
    started = time.perf_counter() if started is None else started
    c = read(folder / "config.json")
    check_config(c)
    cpu = c["mode"] == "smoke"
    if not cpu and (tracker is None or stop_at is not None):
        raise ValueError("Full runs require a tracker and the complete schedule")
    device = "cpu" if cpu else "cuda"
    if (folder / "result.json").exists():
        raise FileExistsError(f"Already finished: {folder}")
    checkpoint = folder / "last.pt"
    if resume != checkpoint.exists():
        raise ValueError("Use --resume only with an existing last.pt")
    env = dict(device="cpu" if cpu else torch.cuda.get_device_name(0),
               torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
               cuda=torch.version.cuda, compile=not cpu, tracker=tracker is not None)
    if tracker:
        import wandb
        env["wandb"] = wandb.__version__
    train_data, val_data = loaders(data, c)
    metadata = dict(config=c, environment=env, data=train_data.hashes | val_data.hashes)
    torch.manual_seed(c["seed"])
    model = defs.GPT(defs.GPTConfig(vocab_size=c["vocab"], n_layer=c["layers"],
                                   n_head=c["heads"], n_embd=c["width"])).to(device)
    metadata["parameters"] = dict(total=sum(p.numel() for p in model.parameters()),
                                  non_embedding=sum(p.numel() for p in model.transformer.h.parameters()))
    opts = optimizers(defs, model, c)
    first, elapsed, measured, restarts, timed = 0, 0.0, 0.0, 0, 0
    history = []
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if metadata != state["metadata"]:
            raise ValueError("Configuration, data or environment changed since the checkpoint")
        model.load_state_dict(state["model"])
        for opt, saved in zip(opts, state["optimizers"], strict=True):
            opt.load_state_dict(saved)
        first, elapsed, measured = state["step"], state["wall_s"], state["measured"]
        restarts, history, timed = state["restarts"] + 1, state["history"], state["timed"]
        torch.set_rng_state(state["rng"])
        if not cpu:
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    if not cpu:
        inductor.coordinate_descent_tuning = True
    forward = model if cpu else torch.compile(model)
    accumulation = c["batch"] // c["microbatch"]
    val_steps = c["val_tokens"] // val_data.size
    run_id = tracker.id if tracker else f"cpu-smoke-{restarts}"
    history_path = folder / "metrics.json"
    write(folder / "metadata.json", metadata)

    def sync():
        if not cpu:
            torch.cuda.synchronize()

    def wall():
        return elapsed + time.perf_counter() - started

    def evaluate():
        model.eval()
        total = torch.zeros((), device=device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=not cpu):
            for i in range(val_steps):
                _, loss = forward(*val_data.get(i, device), return_logits=False)
                total += loss
        return total.item() / val_steps

    def log(row):
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(f"Non-finite metric at step {row['step']}")
        history.append(dict(row, run_id=run_id))
        if tracker:
            tracker.log(row, step=row["step"])
        if "val_loss" in row:
            write(history_path, history)
            print(f"{folder.name} step={row['step']} val_loss={row['val_loss']:.6f}", flush=True)

    def save(step):
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(metadata=metadata, step=step, wall_s=wall(), measured=measured,
                        restarts=restarts, timed=timed, history=history, model=model.state_dict(),
                        optimizers=[opt.state_dict() for opt in opts], rng=torch.get_rng_state(),
                        cuda_rng=None if cpu else torch.cuda.get_rng_state()), tmp)
        os.replace(tmp, checkpoint)

    if not first:
        log(dict(step=0, val_loss=evaluate()))
    for i in range(first, c["steps"]):
        model.train()
        sync()
        begin = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        for j in range(accumulation):
            x, y = train_data.get(i * accumulation + j, device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=not cpu):
                _, loss = forward(x, y, return_logits=False)
            loss_sum += loss.detach()
            loss.backward()
        for p in model.parameters():
            p.grad.div_(accumulation)
        factor = lr_factor(c, i)
        for opt, lr in zip(opts, (c["adamw_lr"], c["muon_lr"]), strict=True):
            opt.param_groups[0]["lr"] = lr * factor
            opt.step()
        model.zero_grad(set_to_none=True)
        sync()
        duration = time.perf_counter() - begin
        # A restarted process may recompile. Skip the warm-up in every segment.
        use_time = i - first >= c["skip_timing"]
        if use_time:
            measured += duration
            timed += 1
        step = i + 1
        row = dict(step=step, train_loss=loss_sum.item() / accumulation, step_ms=duration * 1000,
                   timed=use_time,
                   muon_lr=c["muon_lr"] * factor, adamw_lr=c["adamw_lr"] * factor)
        if step == c["steps"] or (c["val_every"] and step % c["val_every"] == 0):
            row["val_loss"] = evaluate()
        log(row)
        if step < c["steps"] and (step % c["checkpoint_every"] == 0 or step == stop_at):
            save(step)
            if step == stop_at:
                return
    if not timed:
        raise ValueError("No training steps after warm-up")
    result = dict(**metadata, step=step, timed_steps=timed, step_ms=1000 * measured / timed,
                  val_loss=row["val_loss"], tokens=step * c["batch"] * c["context"],
                  wall_s=wall(), run_id=run_id, restarts=restarts,
                  peak_mib=0 if cpu else torch.cuda.max_memory_allocated() // 2**20)
    if tracker:
        tracker.summary.update({k: result[k] for k in ("val_loss", "step_ms", "wall_s", "tokens")})
    write(folder / "result.json", result)
    return result


def synthetic_data(path):
    path.mkdir()
    rng = np.random.default_rng(42)
    for filename in ("fineweb_train_000001.bin", "fineweb_val_000000.bin"):
        header = np.zeros(256, dtype="<i4")
        header[:3] = 20240520, 1, 1024
        tokens = rng.integers(0, 64, size=1024, dtype="<u2")
        (path / filename).write_bytes(header.tobytes() + tokens.tobytes())


def smoke_test(root):
    torch.set_num_threads(1)
    defs = load_model_defs(cpu=True)
    data = root / "synthetic"
    synthetic_data(data)
    for seed in SEEDS:
        for ns in VARIANTS:
            train(root / name(ns, seed), data, defs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    c = read(args.folder / "config.json")
    plan = check_config(c)
    if plan != read(args.folder.parent / "plan.json") or args.folder.name != name(c["ns_steps"], c["seed"]):
        parser.error("Run configuration does not match the original series")
    if c["mode"] != "fineweb" or any(c[k] != v for k, v in code_version().items()) or c["dirty"]:
        parser.error("Use a final configuration from this clean code revision")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("CUDA with BF16 required")
    if os.environ.get("TORCHDYNAMO_DISABLE") == "1":
        parser.error("The final series requires torch.compile")
    import wandb
    with wandb.init(project="muon-nanogpt", mode="offline", config=c,
                    name=args.folder.name, dir=str(args.folder.resolve())) as run:
        train(args.folder, args.data, load_model_defs(cpu=False), resume=args.resume,
              tracker=run, started=STARTED)


if __name__ == "__main__":
    main()
