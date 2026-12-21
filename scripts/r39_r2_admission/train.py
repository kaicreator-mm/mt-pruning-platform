#!/usr/bin/env python3
"""Explicit GPU-only LoRA trial runner for a frozen paired training schedule."""
import argparse
import hashlib
import json
import math
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
MODEL_SHA = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def collate(rows, pad):
    width = max(len(r["prompt_ids"]) + len(r["response_ids"]) for r in rows)
    xs, masks, ys = [], [], []
    for r in rows:
        prompt, response = r["prompt_ids"], r["response_ids"]
        if not prompt or not response or len(prompt) + len(response) > 1024:
            raise ValueError("invalid token lengths")
        n = len(prompt) + len(response)
        xs.append(prompt + response + [pad] * (width - n))
        masks.append([1] * n + [0] * (width - n))
        ys.append([-100] * len(prompt) + response + [-100] * (width - n))
    return {"input_ids": xs, "attention_mask": masks, "labels": ys}


def rate(step, steps, warmup_share, lr):
    warm = max(1, round(steps * warmup_share))
    if step < warm:
        return lr * (step + 1) / warm
    progress = (step - warm) / max(1, steps - warm - 1)
    return lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def main():
    p = argparse.ArgumentParser()
    for k in ("prepared", "plan", "model", "output"):
        p.add_argument("--" + k, required=True, type=pathlib.Path)
    p.add_argument("--arm", choices=("reviewed_base", "reviewed_augmented"), required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    plan = json.loads((a.plan / "plan.json").read_text())
    if plan["schema"] != "r39-r2-paired-plan-v1":
        raise SystemExit("invalid plan")
    if digest(pathlib.Path(__file__)) != plan["trainer_sha256"]:
        raise SystemExit("trainer changed")
    if digest(a.prepared / "summary.json") != plan["prepared_summary_sha256"]:
        raise SystemExit("prepared summary changed")
    tokens = a.prepared / "fit_tokens.jsonl"
    if digest(tokens) != plan["tokens_sha256"]:
        raise SystemExit("prepared tokens changed")
    schedule_file = a.plan / (a.arm + ".json")
    if digest(schedule_file) != plan["arms"][a.arm]["schedule_sha256"]:
        raise SystemExit("schedule changed")
    batches = json.loads(schedule_file.read_text())
    if len(batches) != plan["steps"]:
        raise SystemExit("step count mismatch")
    with tokens.open(encoding="utf-8") as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    for batch in batches:
        if len(batch) != 2 * plan["per_direction"]:
            raise SystemExit("invalid batch size")
        for direction in ("zh-my", "my-zh"):
            if sum(rows[i]["direction"] == direction for i in batch) != plan["per_direction"]:
                raise SystemExit("direction balance mismatch")
        if any(rows[i]["split"] != "fit" for i in batch):
            raise SystemExit("non-fit training row")
        if a.arm == "reviewed_base" and any(rows[i]["bucket"] == "01_expansion_review" for i in batch):
            raise SystemExit("base arm contamination")
    if digest(a.model / "config.json") != plan["model_config_sha256"]:
        raise SystemExit("model configuration changed")
    if not a.execute:
        print(json.dumps({"status": "DRY_RUN_OK", "arm": a.arm, "steps": len(batches),
                          "draws": sum(map(len, batches))}))
        return
    if a.output.exists():
        raise SystemExit("output already exists")
    if digest(a.model / "model.safetensors") != MODEL_SHA:
        raise SystemExit("model identity mismatch")
    prep = json.loads((a.prepared / "summary.json").read_text())
    if digest(a.model / "tokenizer.json") != prep["tokenizer_sha256"]:
        raise SystemExit("tokenizer identity mismatch")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; no training started")
    torch.manual_seed(plan["seed"])
    recipe = plan["recipe"]
    tok = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    if tok.eos_token_id is None:
        raise SystemExit("missing EOS")
    model = AutoModelForCausalLM.from_pretrained(str(a.model), local_files_only=True, dtype=torch.float16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=recipe["rank"], lora_alpha=recipe["alpha"],
                lora_dropout=recipe["dropout"], bias="none", task_type="CAUSAL_LM",
                target_modules=recipe["modules"])).to("cuda").train()
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    params = [v for v in model.parameters() if v.requires_grad]
    if not params:
        raise SystemExit("no trainable parameters")
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    a.output.mkdir(parents=True)
    started = time.monotonic()
    with (a.output / "steps.jsonl").open("x", encoding="utf-8") as log:
        for step, ids in enumerate(batches):
            if recipe.get("loss_weighting") != "mean_of_direction_token_means":
                raise RuntimeError("unsupported loss weighting")
            by_direction = {d: sorted((rows[i] for i in ids if rows[i]["direction"] == d),
                            key=lambda r: len(r["prompt_ids"]) + len(r["response_ids"]))
                            for d in ("zh-my", "my-zh")}
            totals = {d: sum(len(r["response_ids"]) for r in group)
                      for d, group in by_direction.items()}
            if not all(totals.values()):
                raise RuntimeError("missing supervised direction")
            total = sum(totals.values())
            opt.zero_grad(set_to_none=True)
            for pg in opt.param_groups:
                pg["lr"] = rate(step, len(batches), recipe["warmup_share"], recipe["lr"])
            loss_value = 0.0
            for direction, group in by_direction.items():
                for i in range(0, len(group), recipe["microbatch"]):
                    part = group[i:i + recipe["microbatch"]]
                    vals = collate(part, tok.eos_token_id)
                    tensors = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in vals.items()}
                    count = int((tensors["labels"][:, 1:] != -100).sum().item())
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = model(**tensors).loss * (count / (2 * totals[direction]))
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite loss")
                    loss_value += float(loss.detach())
                    scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, recipe["clip"])
            if not torch.isfinite(norm):
                raise RuntimeError("non-finite gradient")
            scaler.step(opt)
            scaler.update()
            log.write(json.dumps({"step": step + 1, "loss": loss_value, "supervised_tokens": total,
                                  "gradient_norm": float(norm), "lr": opt.param_groups[0]["lr"]}) + "\n")
            log.flush()
    model.save_pretrained(a.output / "adapter", safe_serialization=True)
    receipt = {"schema": "r39-r2-trial-receipt-v1", "status": "COMPLETE_UNEVALUATED", "arm": a.arm,
               "plan_sha256": digest(a.plan / "plan.json"), "schedule_sha256": digest(schedule_file),
               "tokens_sha256": digest(tokens), "model_sha256": MODEL_SHA, "steps": len(batches),
               "seconds": round(time.monotonic() - started, 1), "release_ready": False,
               "steps_sha256": digest(a.output / "steps.jsonl")}
    (a.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()


