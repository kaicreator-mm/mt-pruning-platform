#!/usr/bin/env python3
"""Continue the R39 R2 queue after the original runner exits or the host reboots."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
D = Path(os.environ.get("R39_RUN_DIR", str(Path.home() / ".cache/mt-pruning/r39-r2-v25-queue-20261223")))
R = D / "recovery"
PY = Path.home() / "venvs/mt-r39-dense-r1/bin/python"
LEASE = "/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh"
MODEL = Path.home() / ".cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b"
MODEL_SHA = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"
FIXED = [("a-10k", "10K", 2400, 0, 0.75), ("b-25k", "25K", 2400, 0, 0.75),
         ("c-balanced", "25K", 2400, 0, 0.5), ("d-zh-focus", "25K", 2400, 0, 0.25)]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def event(kind, **fields):
    R.mkdir(parents=True, exist_ok=True)
    row = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), event=kind, **fields)
    with (R / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(kind, fields, flush=True)


def valid_base(folder):
    try:
        receipt = read(folder / "receipt.json")
        return (receipt["rows"] == 147 and receipt["model_sha256"] == MODEL_SHA
                and receipt["panel_sha256"] == sha(D / "prepared/panel.jsonl")
                and receipt["records_sha256"] == sha(folder / "records.json"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def base_folder():
    for folder in (D / "evaluation/base", R / "evaluation/base"):
        if valid_base(folder):
            return folder
    return None


def valid_train(folder, plan_dir, spec):
    try:
        plan = read(plan_dir / "plan.json")
        rec = read(folder / "receipt.json")
        name, tier, steps, seed, weight = spec
        exp = plan["experiment"]
        return (exp["name"] == name and exp["tier"] == tier and exp["steps"] == steps
                and exp["seed"] == seed and exp["my_weight"] == weight
                and rec["status"] == "COMPLETE_UNEVALUATED" and rec["steps"] == steps
                and rec["model_sha256"] == MODEL_SHA
                and rec["plan_sha256"] == sha(plan_dir / "plan.json")
                and rec["schedule_sha256"] == sha(plan_dir / "reviewed_augmented.json")
                and rec["tokens_sha256"] == plan["tokens_sha256"]
                and rec["steps_sha256"] == sha(folder / "steps.jsonl")
                and all((folder / "adapter" / n).stat().st_size > 0
                        for n in ("adapter_config.json", "adapter_model.safetensors")))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def result(spec):
    name = spec[0]
    base = base_folder()
    if base is None:
        return None
    for train, plan in ((D / "training" / name, D / "plans" / name),
                        (R / "training" / name, R / "plans" / name)):
        if not valid_train(train, plan, spec):
            continue
        for ev in (D / "evaluation" / name, R / "evaluation" / name):
            try:
                receipt, paired = read(ev / "receipt.json"), read(ev / "paired.json")
                records_hash = sha(ev / "records.json")
                if (receipt["model_sha256"] != MODEL_SHA
                    or receipt["panel_sha256"] != sha(D / "prepared/panel.jsonl")
                    or receipt["records_sha256"] != records_hash
                    or receipt["adapter_sha256"] != {n: sha(train / "adapter" / n)
                        for n in ("adapter_config.json", "adapter_model.safetensors")}
                    or paired["base_sha256"] != sha(base / "records.json")
                    or paired["candidate_sha256"] != records_hash):
                    continue
                delta = {d: float(paired["directions"][d]["corpus_delta"]) for d in ("my-zh", "zh-my")}
                if all(math.isfinite(v) for v in delta.values()):
                    return dict(name=name, tier=spec[1], steps=spec[2], seed=spec[3],
                                my_weight=spec[4], delta=delta, train=str(train), evaluation=str(ev))
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return None


def original_running():
    suffix = b"scripts/r39_r2_v25_queue/runner.py"
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if any(arg.endswith(suffix) for arg in proc.read_bytes().split(b"\0")):
                return True
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return False


def environment():
    return dict(os.environ, R39_RUN_DIR=str(D), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")


def run_script(name, args):
    subprocess.run([str(PY), "-B", str(HERE / name), *map(str, args)], env=environment(), check=True)


def archive(path):
    if not path.exists():
        return
    dest = R / "attempts" / (path.parent.name + "-" + path.name + "-" + uuid.uuid4().hex)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(path, dest)
    event("archived", source=str(path), destination=str(dest))


def worker(spec):
    # Called only under the shared V100 lease.
    name, tier, steps, seed, weight = spec
    base = base_folder()
    if name == "base":
        if base is None:
            archive(R / "evaluation/base")
            run_script("evaluate.py", ["--name", "base"])
            if base_folder() is None:
                raise ValueError("base receipt failed validation")
        return
    if base is None:
        raise ValueError("valid baseline required")
    if result(spec):
        return
    plan = R / "plans" / name
    old_plan = D / "plans" / name
    if plan.exists() and not (plan / "plan.json").is_file():
        archive(plan)
    if not plan.exists():
        run_script("plan.py", ["--name", name, "--tier", tier, "--steps", steps,
                               "--seed", seed, "--my-weight", weight])
    meta = read(plan / "plan.json")["experiment"]
    if (meta["name"], meta["tier"], meta["steps"], meta["seed"], meta["my_weight"]) != tuple(spec):
        raise ValueError("recovery plan specification mismatch")
    if (old_plan / "reviewed_augmented.json").exists() and (
            sha(old_plan / "reviewed_augmented.json") != sha(plan / "reviewed_augmented.json")):
        raise ValueError("schedule differs from original plan")
    original = D / "training" / name
    train = R / "training" / name
    if valid_train(original, old_plan, spec):
        train = original
    elif not valid_train(train, plan, spec):
        resume = (train / "checkpoint.pt").is_file()
        if train.exists() and not resume:
            archive(train)
        args = ["--prepared", D / "prepared", "--plan", plan, "--model", MODEL,
                "--output", train, "--arm", "reviewed_augmented", "--execute"]
        if resume:
            args.append("--resume")
        run_script("train.py", args)
        if not valid_train(train, plan, spec):
            raise ValueError("training receipt failed validation")
    archive(R / "evaluation" / name)
    os.environ["R39_BASE_RECORDS"] = str(base / "records.json")
    run_script("evaluate.py", ["--name", name, "--adapter", train / "adapter"])
    if result(spec) is None:
        raise ValueError("evaluation receipt failed validation")


def launch(spec):
    name = spec[0]
    failures = 0
    while True:
        event("lease_requested", name=name)
        cmd = [LEASE, "run", "--holder", "mt-r39r2-v25-recovery", "--project", "mt-pruning-platform",
               "--batch", "r39-r2-recovery-" + name, "--kind", "gpu", "--max-minutes", "180",
               "--unit", "mt-r39r2-recovery-" + name, "--", "/usr/bin/python3", "-B",
               str(HERE / "recover.py"), "worker", json.dumps(spec)]
        rc = subprocess.run(cmd, env=environment()).returncode
        if rc == 75:
            event("lease_busy", name=name)
            time.sleep(60)
            continue
        if rc == 0:
            return
        failures += 1
        event("attempt_failed", name=name, rc=rc, failures=failures)
        if failures >= 3:
            raise RuntimeError("three failed attempts for " + name)
        time.sleep(15)


def supervise():
    R.mkdir(parents=True, exist_ok=True)
    with (R / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (R / "complete.json").exists():
            return
        while original_running():
            time.sleep(60)
        event("original_runner_stopped")
        if base_folder() is None:
            launch(("base", "", 0, 0, 0.0))
        done = []
        def ensure(spec):
            item = result(spec)
            if item is None:
                launch(spec)
                item = result(spec)
            if item is None:
                raise RuntimeError("missing validated result " + spec[0])
            done.append(item)
            event("verified", name=spec[0])
            return item
        fixed = [ensure(s) for s in FIXED]
        winner = max(fixed, key=lambda x: (min(x["delta"].values()), sum(x["delta"].values())))
        tier, weight = winner["tier"], winner["my_weight"]
        ensure(("e-repeat", tier, 2400, 1, weight))
        ensure(("f-longer", tier, 3200, 0, weight))
        # The original bounded run may have completed a shorter optional seed.
        # Preserve it, and run the full 3200-step arm only if needed.
        short = None
        for n in (3200, 2400, 1600, 1200):
            short = result(("g-seed2", tier, n, 2, weight))
            if short:
                break
        if short and short["steps"] == 3200:
            done.append(short)
        else:
            if short:
                done.append(short)
            ensure(("g-seed2-full" if short else "g-seed2", tier, 3200, 2, weight))
        atomic(R / "complete.json", {"status": "COMPLETE_EXPLORATORY", "completed": done,
               "winner_fixed": winner["name"], "release_ready": False})
        event("complete", count=len(done))


if __name__ == "__main__":
    if sys.argv[1:] == ["supervise"]:
        supervise()
    elif len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(json.loads(sys.argv[2]))
    else:
        raise SystemExit("usage: recover.py supervise | worker SPEC_JSON")
