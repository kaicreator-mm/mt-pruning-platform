#!/usr/bin/env python3
"""Bind tentative student-error notes to the exact generated outputs."""
import argparse
import collections
import json
import pathlib
from screen import file_sha, sha, write_lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="append", required=True, type=pathlib.Path)
    p.add_argument("--notes", required=True, type=pathlib.Path)
    p.add_argument("--output", required=True, type=pathlib.Path)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists")
    outputs = {}
    for root in args.pilot:
        s = json.loads((root / "summary.json").read_text())
        if file_sha(root / "outputs.jsonl") != s["outputs_sha256"]:
            raise SystemExit("Pilot hash mismatch")
        for line in (root / "outputs.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["id"] in outputs:
                raise SystemExit("Duplicate pilot ID")
            outputs[r["id"]] = r
    notes = json.loads((args.notes / "summary.json").read_text())
    if file_sha(args.notes / "notes.jsonl") != notes["notes_sha256"]:
        raise SystemExit("Notes hash mismatch")
    candidates, capped, counts, seen = [], [], collections.Counter(), set()
    for line in (args.notes / "notes.jsonl").open(encoding="utf-8"):
        n = json.loads(line)
        if n["id"] in seen or n["id"] not in outputs:
            raise SystemExit("Duplicate or unknown note")
        seen.add(n["id"])
        r = outputs[n["id"]]
        if any(n[k] != sha(r[v]) for k, v in (("source_sha256","source"), ("reference_sha256","reference"),
                                               ("output_sha256","student_output"))):
            raise SystemExit("Note text mismatch")
        counts[n["status"]] += 1
        if r["capped"]:
            capped.append({"id":r["id"], "direction":r["direction"], "reason":"generation_capped"})
        elif n["status"] in ("FLAG", "CHECK"):
            candidates.append({**r, "note":n["note"], "reviewer":n["reviewer"],
                               "review_status":"SECOND_REVIEW_REQUIRED", "release_ready":False})
    args.output.mkdir(parents=True)
    write_lines(args.output / "correction_candidates.jsonl", candidates)
    write_lines(args.output / "capped.jsonl", capped)
    result = {"schema":"r39-student-review-v1", "notes":len(seen), "counts":dict(counts),
              "correction_candidates":len(candidates), "capped":len(capped),
              "notes_sha256":file_sha(args.notes / "notes.jsonl"), "release_ready":False,
              "files":{f.name:file_sha(f) for f in sorted(args.output.glob("*.jsonl"))}}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
