#!/usr/bin/env python3
"""Build provisional, masked 1.8B training tokens from admitted fit pairs."""
import argparse
import collections
import importlib
import json
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "admission", "model", "tool", "output"):
        p.add_argument("--" + k, required=True, type=pathlib.Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output exists")
    sys.path.insert(0, str(a.tool.resolve()))
    from screen import checks, file_sha
    from tokenize_candidates import encode
    from transformers import AutoTokenizer
    adm = json.loads((a.admission / "summary.json").read_text())
    if adm["schema"] != "r39-r2-admission-v1":
        raise SystemExit("admission schema mismatch")
    for name, sha in adm["files"].items():
        if file_sha(a.admission / name) != sha:
            raise SystemExit("admission changed: " + name)
    sm = json.loads((a.root / "screen-v1/summary.json").read_text())
    am = json.loads((a.root / "split-audit-v2/summary.json").read_text())
    qm = json.loads((a.root / "semantic-review-v1/summary.json").read_text())
    if (am["screen_sha256"] != file_sha(a.root / "screen-v1/summary.json") or
        am["queue_sha256"] != file_sha(a.root / "semantic-review-v1/summary.json") or
        am["conflict_group_pairs"] != 0 or adm["screen_sha256"] != am["screen_sha256"]):
        raise SystemExit("split audit lineage mismatch")
    protected = set()
    for split in ("cal", "dev_probe"):
        name = split + ".jsonl"
        if file_sha(a.root / "screen-v1" / name) != sm["files"][name]:
            raise SystemExit("protected metadata changed")
        protected.update(r["group"] for r in read(a.root / "screen-v1" / name))
    if file_sha(a.root / "semantic-review-v1/assignments.jsonl") != qm["files"]["assignments.jsonl"]:
        raise SystemExit("assignment changed")
    for r in read(a.root / "semantic-review-v1/assignments.jsonl"):
        if r["split_proposed"] != "fit":
            protected.add(r["group"])
    old_summary = json.loads((a.root / "tokens-v1/summary.json").read_text())
    old_path = a.root / "tokens-v1/fit.jsonl"
    if file_sha(old_path) != old_summary["files"]["fit.jsonl"]:
        raise SystemExit("prior token snapshot changed")
    prior = {r["id"]: r for r in read(old_path)}
    tok = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    accepted, rejected, counts, keys, ids = [], [], collections.Counter(), set(), set()
    data = read(a.admission / "fit_reviewed.jsonl")
    for r in sorted(data, key=lambda x: x["id"]):
        rid = r["id"]
        if rid in ids or r["split"] != "fit" or r["review"]["verdict"] != "ACCEPT":
            raise ValueError("invalid admission " + rid)
        ids.add(rid)
        if r["group"] in protected:
            raise ValueError("protected group " + rid)
        key = (r["group"], r["direction"])
        reasons = checks(r["source"], r["target"], r["direction"])
        if key in keys:
            reasons.append("group_direction_duplicate")
        if reasons:
            rejected.append({"id": rid, "reasons": reasons})
            counts.update("excluded|" + x for x in reasons)
            continue
        try:
            t = encode(tok, r)
        except ValueError as e:
            rejected.append({"id": rid, "reasons": [str(e)]})
            counts["excluded|tokenization"] += 1
            continue
        if rid in prior:
            if any(t[k] != prior[rid][k] for k in ("prompt_ids", "response_ids", "tail_ids")):
                raise ValueError("prior token mismatch: " + rid)
            counts["prior_token_exact_match"] += 1
        if len(t["prompt_ids"]) + len(t["response_ids"]) > 1024:
            rejected.append({"id": rid, "reasons": ["over_1024"]})
            counts["excluded|over_1024"] += 1
            continue
        keys.add(key)
        bucket = r["review_shard"].split("/")[0]
        accepted.append({k: r[k] for k in ("id", "group", "direction", "source", "target",
                                           "source_sha256", "target_sha256", "track", "review_shard")}
                        | {"split": "fit", "bucket": bucket} | t)
        counts["kept|" + bucket + "|" + r["direction"]] += 1
        counts["response_tokens|" + r["direction"]] += len(t["response_ids"])
    if {r["direction"] for r in accepted} != {"zh-my", "my-zh"}:
        raise SystemExit("both directions required")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temp = pathlib.Path(tempfile.mkdtemp(prefix=".prepare-", dir=a.output.parent))
    try:
        for name, items in (("fit_tokens.jsonl", accepted), ("excluded.jsonl", rejected)):
            with (temp / name).open("x", encoding="utf-8") as f:
                for r in items:
                    f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        report = {"schema": "r39-r2-training-preparation-v1", "release_ready": False,
                  "admission_sha256": file_sha(a.admission / "summary.json"),
                  "split_audit_sha256": file_sha(a.root / "split-audit-v2/summary.json"),
                  "tokenizer_sha256": file_sha(a.model / "tokenizer.json"),
                  "script_sha256": file_sha(pathlib.Path(__file__)),
                  "max_sequence": 1024, "loss_mask": "prompt=-100, response including EOS supervised, tail excluded",
                  "kept": len(accepted), "excluded": len(rejected), "counts": dict(counts),
                  "files": {f.name: file_sha(f) for f in temp.iterdir()},
                  "limitations": ["Teacher acceptance requires semantic spot checks",
                                  "Protected evaluation text was not accessed",
                                  "Calibration and evaluation labels need separate qualification"]}
        (temp / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        temp.rename(a.output)
    except Exception:
        import shutil
        shutil.rmtree(temp)
        raise
    print(json.dumps({"kept": len(accepted), "excluded": len(rejected), "counts": dict(counts)}))


if __name__ == "__main__":
    main()


