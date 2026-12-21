#!/usr/bin/env python3
"""Check screen, token and split-audit artifacts without loading model weights."""
import argparse
import collections
import json
import pathlib
from audit_splits import normalize
from screen import file_sha


def main():
    p = argparse.ArgumentParser()
    for name in ("screen", "tokens", "audit"):
        p.add_argument("--" + name, required=True, type=pathlib.Path)
    args = p.parse_args()
    screen = json.loads((args.screen / "summary.json").read_text())
    tokens = json.loads((args.tokens / "summary.json").read_text())
    audit = json.loads((args.audit / "summary.json").read_text())
    if tokens["screen_summary_sha256"] != file_sha(args.screen / "summary.json") or audit["screen_sha256"] != file_sha(args.screen / "summary.json"):
        raise SystemExit("Lineage mismatch")
    for root, hashes in ((args.screen, screen["files"]), (args.tokens, tokens["files"]), (args.audit, audit["files"])):
        for name, expected in hashes.items():
            if file_sha(root / name) != expected:
                raise SystemExit("Hash mismatch: " + name)
    blocked = {json.loads(x)["group"] for x in (args.audit / "quarantined_groups.jsonl").open()}
    groups, texts, ids, counts = {}, {}, set(), collections.Counter()
    for split in ("fit", "cal", "dev_probe"):
        rows = [json.loads(x) for x in (args.screen / (split + ".jsonl")).open(encoding="utf-8")]
        by_id = {r["id"]:r for r in rows}
        if len(by_id) != len(rows):
            raise SystemExit("Duplicate ID")
        for row in rows:
            if row["id"] in ids or row["group"] in blocked:
                raise SystemExit("Duplicate or quarantined row")
            ids.add(row["id"])
            g = row["group"]
            if groups.setdefault(g, split) != split:
                raise SystemExit("Cross-split group")
            sl, tl = row["direction"].split("-")
            for lang, text in ((sl, row["source"]), (tl, row["target"])):
                key = (lang, normalize(text))
                if texts.setdefault(key, split) != split:
                    raise SystemExit("Cross-split exact text")
        seen = set()
        for line in (args.tokens / (split + ".jsonl")).open(encoding="utf-8"):
            t = json.loads(line)
            if t["id"] in seen or t["id"] not in by_id:
                raise SystemExit("Token ID mismatch")
            r = by_id[t["id"]]
            if t["group"] != r["group"] or t["direction"] != r["direction"] or t["split"] != split:
                raise SystemExit("Token metadata mismatch")
            if not t["prompt_ids"] or not t["response_ids"] or len(t["prompt_ids"]) + len(t["response_ids"]) > tokens["max_length"]:
                raise SystemExit("Invalid token length")
            seen.add(t["id"])
            counts[split + "|" + r["direction"] + "|" + r["tier"]] += 1
        if len(seen) != len(rows):
            raise SystemExit("Screen and token rows differ")
    print(json.dumps({"status":"PASS_TECHNICAL", "counts":dict(sorted(counts.items())),
                      "rows":len(ids), "release_ready":False}, sort_keys=True))


if __name__ == "__main__":
    main()
