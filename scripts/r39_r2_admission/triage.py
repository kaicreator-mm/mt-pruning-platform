#!/usr/bin/env python3
"""Prioritize real student outputs for review without assigning semantic labels."""
import argparse
import collections
import difflib
import hashlib
import json
import pathlib
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    for k in ("mining", "tool", "output"):
        p.add_argument("--" + k, required=True, type=pathlib.Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output exists")
    sys.path.insert(0, str(a.tool.resolve()))
    from screen import checks, norm
    summary = json.loads((a.mining / "summary.json").read_text())
    if digest(a.mining / "outputs.jsonl") != summary["outputs_sha256"]:
        raise SystemExit("output hash mismatch")
    counts, rows = collections.Counter(), []
    with (a.mining / "outputs.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            flags = checks(r["source"], r["student_output"], r["direction"])
            if r["capped"]:
                flags.append("generation_cap")
            similarity = difflib.SequenceMatcher(None, norm(r["target"]), norm(r["student_output"]),
                                                  autojunk=False).ratio()
            counts["rows|" + r["direction"]] += 1
            if flags:
                counts["flagged|" + r["direction"]] += 1
            counts.update("flag|" + flag for flag in flags)
            rows.append({"id": r["id"], "direction": r["direction"], "flags": sorted(set(flags)),
                         "reference_character_similarity": round(similarity, 4),
                         "semantic_verdict": "PENDING"})
    if len(rows) != summary["rows"]:
        raise SystemExit("coverage mismatch")
    rows.sort(key=lambda r: (not bool(r["flags"]), r["reference_character_similarity"], r["id"]))
    a.output.mkdir(parents=True)
    with (a.output / "priority.jsonl").open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"schema": "r39-r2-student-triage-v1", "mining_summary_sha256": digest(a.mining / "summary.json"),
              "priority_sha256": digest(a.output / "priority.jsonl"), "counts": dict(counts),
              "note": "Flags and character similarity prioritize review only. They do not establish errors."}
    (a.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
