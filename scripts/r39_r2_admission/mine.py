#!/usr/bin/env python3
"""Mine real 1.8B outputs from fit-only prepared prompts, with resumable batches."""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
MODEL_SHA = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def text_hash(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for k in ("prepared", "model", "output", "exclude"):
        p.add_argument("--" + k, required=True, type=pathlib.Path)
    p.add_argument("--exclude-partial", type=pathlib.Path, action="append", default=[])
    p.add_argument("--per-direction", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--budget", type=int, default=256)
    a = p.parse_args()
    if min(a.per_direction, a.batch_size, a.threads, a.budget) < 1:
        raise SystemExit("positive limits required")
    prep = json.loads((a.prepared / "summary.json").read_text())
    if digest(a.prepared / "fit_tokens.jsonl") != prep["files"]["fit_tokens.jsonl"]:
        raise SystemExit("prepared data changed")
    if digest(a.model / "model.safetensors") != MODEL_SHA:
        raise SystemExit("model identity mismatch")
    if digest(a.model / "tokenizer.json") != prep["tokenizer_sha256"]:
        raise SystemExit("tokenizer identity mismatch")
    excluded, excluded_groups = set(), set()
    for d in a.exclude.glob("student-pilot-*-v1"):
        summary = json.loads((d / "summary.json").read_text())
        if digest(d / "outputs.jsonl") != summary["outputs_sha256"]:
            raise SystemExit("prior pilot changed")
        for r in read(d / "outputs.jsonl"):
            excluded.add(r["id"])
            excluded_groups.add(r["group"])
    partial_hashes = {}
    for path in a.exclude_partial:
        prior_plan = json.loads((path / "plan.json").read_text())
        prior_rows = read(path / "outputs.jsonl")
        if prior_plan["model_sha256"] != MODEL_SHA or [r["id"] for r in prior_rows] != prior_plan["ids"][:len(prior_rows)]:
            raise SystemExit("partial pilot lineage mismatch")
        if path.resolve() == a.output.resolve():
            raise SystemExit("cannot exclude the current output")
        partial_hashes[path.name] = digest(path / "outputs.jsonl")
        for r in prior_rows:
            if text_hash(r["source"]) != r["source_sha256"] or text_hash(r["target"]) != r["target_sha256"]:
                raise SystemExit("partial pilot text mismatch")
            excluded.add(r["id"])
            excluded_groups.add(r["group"])
    data = read(a.prepared / "fit_tokens.jsonl")
    pools = collections.defaultdict(list)
    for r in data:
        if r["split"] != "fit" or r["id"] in excluded or r["group"] in excluded_groups:
            continue
        if text_hash(r["source"]) != r["source_sha256"] or text_hash(r["target"]) != r["target_sha256"]:
            raise SystemExit("text identity mismatch")
        length = len(r["prompt_ids"])
        bucket = 0 if length < 64 else 1 if length < 128 else 2
        pools[(r["direction"], bucket)].append(r)
    chosen, groups = [], set()
    for direction in ("zh-my", "my-zh"):
        lists = [sorted(pools[(direction, b)], key=lambda r: text_hash("R39-r2-mine-v1:" + r["id"])) for b in range(3)]
        taken = 0
        while taken < a.per_direction and any(lists):
            for pool in lists:
                if not pool or taken >= a.per_direction:
                    continue
                r = pool.pop(0)
                if r["group"] in groups:
                    continue
                groups.add(r["group"])
                chosen.append(r)
                taken += 1
        if taken != a.per_direction:
            raise SystemExit("not enough distinct fit groups")
    chosen.sort(key=lambda r: (len(r["prompt_ids"]), r["id"]))
    plan = {"schema": "r39-r2-student-mining-v1", "model_sha256": MODEL_SHA,
            "tokenizer_sha256": prep["tokenizer_sha256"],
            "preparation_sha256": digest(a.prepared / "summary.json"),
            "script_sha256": digest(pathlib.Path(__file__)), "device": a.device,
            "batch_size": a.batch_size, "threads": a.threads, "budget": a.budget,
            "excluded_partial_sha256": partial_hashes,
            "ids": [r["id"] for r in chosen], "note": "Fit-only outputs require semantic review."}
    a.output.mkdir(parents=True, exist_ok=True)
    pp, op = a.output / "plan.json", a.output / "outputs.jsonl"
    if pp.exists():
        if json.loads(pp.read_text()) != plan:
            raise SystemExit("resume plan mismatch")
    else:
        if op.exists():
            raise SystemExit("orphan output")
        pp.write_text(json.dumps(plan, indent=2) + "\n")
    existing = read(op) if op.exists() else []
    if [r["id"] for r in existing] != plan["ids"][:len(existing)]:
        raise SystemExit("resume output mismatch")
    if len(existing) > len(chosen):
        raise SystemExit("too many outputs")
    if (a.output / "summary.json").exists():
        summary = json.loads((a.output / "summary.json").read_text())
        if digest(op) != summary["outputs_sha256"] or len(existing) != len(chosen):
            raise SystemExit("completed output changed")
        print("already complete", flush=True)
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(a.threads)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    tok = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    pad = tok.eos_token_id
    if pad is None:
        raise SystemExit("missing pad/eos")
    model = AutoModelForCausalLM.from_pretrained(str(a.model), local_files_only=True,
                dtype=torch.float32 if a.device == "cpu" else torch.float16).to(a.device).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.add(pad)
    start = time.monotonic()
    with op.open("a", encoding="utf-8") as out, torch.inference_mode():
        for i in range(len(existing), len(chosen), a.batch_size):
            batch = chosen[i:i + a.batch_size]
            width = max(len(r["prompt_ids"]) for r in batch)
            x = torch.tensor([[pad] * (width-len(r["prompt_ids"])) + r["prompt_ids"] for r in batch],
                             dtype=torch.long, device=a.device)
            mask = torch.tensor([[0] * (width-len(r["prompt_ids"])) + [1] * len(r["prompt_ids"]) for r in batch],
                                dtype=torch.long, device=a.device)
            y = model.generate(input_ids=x, attention_mask=mask, do_sample=False,
                               max_new_tokens=a.budget, pad_token_id=pad)[:, width:].tolist()
            for r, seq in zip(batch, y):
                stop = next((j for j, v in enumerate(seq) if v in eos_ids), None)
                capped = stop is None and len(seq) >= a.budget
                tokens = seq if stop is None else seq[:stop+1]
                rec = {k: r[k] for k in ("id", "group", "direction", "source", "target", "source_sha256", "target_sha256")}
                rec.update(student_output=tok.decode(tokens, skip_special_tokens=True), generated_tokens=len(tokens),
                           budget=a.budget, capped=capped, review_status="PENDING")
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            print("mined", min(i+len(batch), len(chosen)), "/", len(chosen),
                  "seconds", round(time.monotonic()-start, 1), flush=True)
    result = {"schema": plan["schema"], "rows": len(chosen), "outputs_sha256": digest(op),
              "plan_sha256": digest(pp), "note": "Actual model outputs; semantic labels pending."}
    (a.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()


