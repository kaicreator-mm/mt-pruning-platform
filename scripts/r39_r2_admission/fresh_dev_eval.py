"""Evaluate frozen 1.8B adapters on the reserved R39-R2 development panel.

Run only inside the shared V100 lease. Registration is CPU-only and precedes
generation. No protected evaluation set is read and no model is promoted.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
SCRIPTS = HERE.parents[1]
ROOT = SCRIPTS.parent
P01 = SCRIPTS / "r39_specialization/p01_baseline"
for p in (ROOT, P01):
    sys.path.insert(0, str(p))
import p01_hf as hf  # noqa: E402
import p01_scores as scores  # noqa: E402

CACHE = Path.home() / ".cache/mt-pruning"
ADAPTERS = {
    "seed1": CACHE / "r39-r2-myzh-sentence-mean-v1/seed1",
    "bidir": CACHE / "r39-r2-bidirectional-sentence-v1",
}
MODEL_SHA = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def head():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def verify_panel(panel):
    manifest = json.loads((panel / "manifest.json").read_text())
    if manifest["schema"] != "r39-r2-v2-fresh-dev-v1" or manifest["protected_evaluation_read"]:
        raise ValueError("unexpected panel manifest")
    if sha(panel / "panel.jsonl") != manifest["panel_sha256"]:
        raise ValueError("panel hash mismatch")
    rows = [json.loads(line) for line in (panel / "panel.jsonl").read_text().splitlines()]
    if len(rows) != 192 or any(sum(r["direction"] == d for r in rows) != 96 for d in ("my-zh", "zh-my")):
        raise ValueError("panel size mismatch")
    if len({r["token_record_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate panel keys")
    reserved = {(r["direction"], r["family_id"]) for r in manifest["reserved_families"]}
    if any((r["direction"], r["semantic_family"]) not in reserved for r in rows):
        raise ValueError("unreserved panel family")
    return manifest, rows


def adapter_facts(arm):
    if arm == "base":
        return None
    parent = ADAPTERS[arm]
    adapter = parent / "reviewed_augmented/adapter"
    receipt = json.loads((parent / "eval-reviewed_augmented/worker_receipt.json").read_text())
    expected = receipt["adapter"]["files"]
    actual = {name: sha(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")}
    if any(actual[name] != expected[name] for name in actual):
        raise ValueError("adapter does not match prior evaluation receipt")
    return {"path": str(adapter), "files": actual}


def registration(panel):
    manifest, _ = verify_panel(panel)
    model = Path(hf.p01_budget.HF["hy-mt3-1.8b"]) / "model.safetensors"
    if sha(model) != MODEL_SHA:
        raise ValueError("base model identity mismatch")
    return {"schema": "r39-r2-fresh-dev-run-v1", "code_commit": head(),
            "panel_sha256": manifest["panel_sha256"], "manifest_sha256": sha(panel / "manifest.json"),
            "model_sha256": MODEL_SHA, "budget_sha256": sha(hf.common.RESULTS / "P01/budget.json"),
            "adapters": {a: adapter_facts(a) for a in ADAPTERS},
            "scope": "exploratory same-lineage development cross-check; no release or protected evaluation"}


def run(panel, directory, arm):
    import torch
    from transformers import AutoTokenizer

    reg = json.loads((directory / "registration.json").read_text())
    manifest, rows = verify_panel(panel)
    if reg["code_commit"] != head() or reg["manifest_sha256"] != sha(panel / "manifest.json"):
        raise ValueError("registered code or panel changed")
    if reg["panel_sha256"] != manifest["panel_sha256"] or reg["budget_sha256"] != sha(hf.common.RESULTS / "P01/budget.json"):
        raise ValueError("registered inputs changed")
    model_file = Path(hf.p01_budget.HF["hy-mt3-1.8b"]) / "model.safetensors"
    if sha(model_file) != reg["model_sha256"]:
        raise ValueError("registered model changed")
    adapter = adapter_facts(arm)
    if adapter != (None if arm == "base" else reg["adapters"][arm]):
        raise ValueError("registered adapter changed")
    out = directory / arm
    out.mkdir(mode=0o700, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(hf.p01_budget.HF["hy-mt3-1.8b"], local_files_only=True)
    prepared, budget_sha, _ = hf.prompts(tok, rows, "hy-mt3-1.8b")
    if any(row["budget"] < 1 for row in prepared):
        raise ValueError("invalid generation budget")
    torch.manual_seed(0)
    model = hf.load("hf18-fp16", adapter=adapter["path"] if adapter else None)
    facts = hf.environment("hf18-fp16", model)
    eos = hf.as_list(model.generation_config.eos_token_id)
    pad = model.generation_config.pad_token_id or tok.pad_token_id or eos[0]
    records = []
    with torch.inference_mode():
        for row in prepared:
            ids = torch.tensor([row["prompt_ids"]], dtype=torch.long, device="cuda")
            timer, start = hf.Timer(), time.perf_counter()
            result = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=row["budget"],
                                    do_sample=False, repetition_penalty=hf.REPEAT_PENALTY, num_beams=1,
                                    pad_token_id=pad, streamer=timer)
            wall = time.perf_counter() - start
            new = [int(x) for x in result[0, ids.shape[1]:].tolist()]
            finish, end_token = hf.finish_of(new, row["budget"], eos)
            if timer.first is None:
                timer.first = timer.last = start
            rec = dict(row, new_tokens=len(new), ids=new, finish=finish, end_token=end_token,
                       text=tok.decode(new, skip_special_tokens=True), prefill_s=timer.first - start,
                       decode_s=max(0.0, timer.last - timer.first), wall_s=wall)
            records.append(scores.score(rec, rec["text_reference"]))
            if len(records) % 16 == 0:
                print(json.dumps({"arm": arm, "rows": len(records), "total": len(prepared)}), flush=True)
    with (out / "records.json").open("x", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")
    write_new(out / "receipt.json", {"arm": arm, "code_commit": head(), "panel_sha256": manifest["panel_sha256"],
              "budget_sha256": budget_sha, "model_sha256": MODEL_SHA, "adapter": adapter,
              "records_sha256": sha(out / "records.json"), "rows": len(records), "environment": facts,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() >> 20,
              "status": "RUN_COMPLETE_EXPLORATORY", "release_ready": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--arm", choices=("register", "base", "seed1", "bidir"), required=True)
    args = ap.parse_args()
    if args.arm == "register":
        reg = registration(args.panel)
        args.directory.mkdir(mode=0o700, exist_ok=False)
        write_new(args.directory / "registration.json", reg)
        print("REGISTERED", reg["code_commit"], reg["panel_sha256"], flush=True)
    else:
        run(args.panel, args.directory, args.arm)


if __name__ == "__main__":
    main()
