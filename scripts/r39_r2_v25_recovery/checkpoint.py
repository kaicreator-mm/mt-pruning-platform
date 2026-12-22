"""Atomic LoRA training checkpoints for the recovery queue."""
import json
import os
import time


def durable_replace(tmp, dest):
    os.replace(tmp, dest)
    fd = os.open(dest.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(torch, output, model, opt, scaler, step, plan_hash, elapsed):
    params = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    state = {"schema": 1, "step": step, "plan_sha256": plan_hash, "params": params,
             "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
             "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
             "elapsed": elapsed}
    tmp = output / "checkpoint.pt.tmp"
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    durable_replace(tmp, output / "checkpoint.pt")


def restore(torch, output, model, opt, scaler, plan_hash, total_steps):
    state = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    step = state["step"]
    if state["schema"] != 1 or state["plan_sha256"] != plan_hash or not 0 < step <= total_steps:
        raise ValueError("checkpoint identity or step mismatch")
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state["params"].keys():
        raise ValueError("checkpoint parameter names differ")
    with torch.no_grad():
        for n, p in params.items():
            if p.shape != state["params"][n].shape:
                raise ValueError("checkpoint parameter shape differs")
            p.copy_(state["params"][n])
    opt.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    if len(state["cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count differs")
    # Drop any uncheckpointed log suffix after an abrupt shutdown.
    log = output / "steps.jsonl"
    with log.open(encoding="utf-8") as f:
        prefix = []
        for i in range(1, step + 1):
            line = f.readline()
            if not line or json.loads(line)["step"] != i:
                raise ValueError("checkpoint log is incomplete")
            prefix.append(line if line.endswith("\n") else line + "\n")
    tmp = output / "steps.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(prefix)
        f.flush()
        os.fsync(f.fileno())
    durable_replace(tmp, log)
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return step, float(state["elapsed"])
