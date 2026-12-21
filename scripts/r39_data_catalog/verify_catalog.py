#!/usr/bin/env python3
"""Verify catalog file integrity and internal references without training."""
import argparse
import collections
import json
import pathlib
from build_catalog import file_hash, digest

def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    errors = []
    for item in manifest["outputs"]:
        p = root / item["path"]
        if not p.is_file() or file_hash(p) != item["sha256"]:
            errors.append("file_hash:" + item["path"])
    ids, groups, pairs = set(), collections.defaultdict(set), collections.defaultdict(set)
    for row in lines(root / "records.jsonl"):
        id_ = row["id"]
        if id_ in ids: errors.append("duplicate_id:" + id_)
        ids.add(id_)
        groups[row["catalog_group"]].add(row["role"])
        if row.get("release_ready"): errors.append("unexpected_release:" + id_)
        for c in row["candidates"]:
            if digest(c["text"].encode("utf-8")) != c["sha256"]:
                errors.append("candidate_hash:" + id_)
        for a in row.get("annotations", []):
            if "pair_id" in a: pairs[a["pair_id"]].add(id_)
    for p in sorted((root / "views").glob("*.jsonl")):
        for r in lines(p):
            if r["id"] not in ids: errors.append("view_reference:" + p.name)
    result = {"records":len(ids), "groups":len(groups),
              "mixed_role_groups":sum(len(v)>1 for v in groups.values()),
              "pair_groups":len(pairs), "incomplete_pair_groups":sum(len(v)!=2 for v in pairs.values()),
              "errors":errors[:50], "error_count":len(errors)}
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=pathlib.Path)
    result = verify(p.parse_args().root)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(bool(result["error_count"]))

