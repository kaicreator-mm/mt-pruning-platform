#!/usr/bin/env python3
"""Generate a small, deterministic student-output pilot on fit candidates."""
import argparse
import collections
import json
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from screen import file_sha, sha
from tokenize_candidates import encode

MODEL_SHA256 = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"


def main():
    p = argparse.ArgumentParser()
    for name in ("screen", "tokens", "model", "output"):
        p.add_argument("--" + name, type=pathlib.Path, required=True)
    p.add_argument("--per-direction", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--exclude-pilot", type=pathlib.Path)
    args = p.parse_args()
    if args.output.exists() or args.per_direction < 1 or args.threads < 1:
        raise SystemExit("Output exists or invalid limits")
    s = json.loads((args.screen / "summary.json").read_text())
    t = json.loads((args.tokens / "summary.json").read_text())
    if file_sha(args.screen / "fit.jsonl") != s["files"]["fit.jsonl"] or file_sha(args.tokens / "fit.jsonl") != t["files"]["fit.jsonl"]:
        raise SystemExit("Input hash mismatch")
    if file_sha(args.screen / "summary.json") != t["screen_summary_sha256"]:
        raise SystemExit("Input lineage mismatch")
    if file_sha(args.model / "model.safetensors") != MODEL_SHA256:
        raise SystemExit("Model identity mismatch")
    rows = [json.loads(x) for x in (args.screen / "fit.jsonl").open(encoding="utf-8")]
    excluded = set()
    if args.exclude_pilot:
        prior = json.loads((args.exclude_pilot / "summary.json").read_text())
        if prior["screen_sha256"] != file_sha(args.screen / "summary.json") or prior["outputs_sha256"] != file_sha(args.exclude_pilot / "outputs.jsonl"):
            raise SystemExit("Prior pilot mismatch")
        excluded = {json.loads(x)["id"] for x in (args.exclude_pilot / "outputs.jsonl").open(encoding="utf-8")}
    candidates = collections.defaultdict(list)
    for r in rows:
        if r["split"] == "fit" and r["id"] not in excluded:
            # Source length stratification keeps the pilot diverse.
            bucket = 0 if len(r["source"]) < 35 else 1 if len(r["source"]) < 80 else 2
            candidates[(r["direction"], bucket)].append(r)
    chosen = []
    for direction in ("zh-my", "my-zh"):
        pools = [sorted(candidates[(direction, i)], key=lambda r: sha("R39-student-pilot:" + r["id"])) for i in range(3)]
        selection = []
        while len(selection) < args.per_direction and any(pools):
            for pool in pools:
                if pool and len(selection) < args.per_direction:
                    selection.append(pool.pop(0))
        chosen.extend(selection)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.model), local_files_only=True, dtype=torch.float32)
    model.eval()
    args.output.mkdir(parents=True)
    counts = collections.Counter()
    start = time.monotonic()
    with (args.output / "outputs.jsonl").open("x", encoding="utf-8") as out, torch.inference_mode():
        for r in chosen:
            encoded = encode(tok, r)
            ids = encoded["prompt_ids"]
            budget = min(256, 64 + (32 if r["direction"] == "zh-my" else 1) * len(ids))
            x = torch.tensor([ids], dtype=torch.long)
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                               max_new_tokens=budget, pad_token_id=tok.eos_token_id)[0, len(ids):].tolist()
            capped = tok.eos_token_id not in y and len(y) >= budget
            counts[r["direction"]] += 1
            out.write(json.dumps({"id":r["id"], "group":r["group"], "direction":r["direction"],
                "source":r["source"], "reference":r["target"], "student_output":tok.decode(y, skip_special_tokens=True),
                "generated_tokens":len(y), "budget":budget, "capped":capped, "review_status":"PENDING"}, ensure_ascii=False) + "\n")
            out.flush()
    summary = {"schema":"r39-student-pilot-v1", "counts":dict(counts), "seconds":round(time.monotonic()-start, 1),
               "screen_sha256":file_sha(args.screen / "summary.json"), "outputs_sha256":file_sha(args.output / "outputs.jsonl"),
               "model_sha256":MODEL_SHA256,
               "model_config_sha256":file_sha(args.model / "config.json"), "tokenizer_sha256":file_sha(args.model / "tokenizer.json"),
               "note":"Fit-only pilot. Outputs require semantic review and are not training labels."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
