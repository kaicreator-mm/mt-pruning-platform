#!/usr/bin/env python3
"""Package actual student outputs for source-grounded semantic review."""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import unicodedata


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def numbers(s):
    s = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)
    return sorted(re.findall(r"[0-9]+(?:[.,][0-9]+)*", s))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mining", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output exists")
    summary = json.loads((a.mining / "summary.json").read_text())
    if digest(a.mining / "outputs.jsonl") != summary["outputs_sha256"] or digest(a.mining / "plan.json") != summary["plan_sha256"]:
        raise SystemExit("mining lineage changed")
    with (a.mining / "outputs.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != summary["rows"]:
        raise SystemExit("mining coverage mismatch")
    counts = collections.Counter()
    a.output.mkdir(parents=True)
    for direction in ("zh-my", "my-zh"):
        with (a.output / (direction + ".jsonl")).open("x", encoding="utf-8") as out:
            for r in rows:
                if r["direction"] != direction:
                    continue
                if sha(r["source"]) != r["source_sha256"] or sha(r["target"]) != r["target_sha256"]:
                    raise SystemExit("source or reference changed")
                flags = []
                if r["capped"]:
                    flags.append("length_cap")
                if not r["student_output"].strip():
                    flags.append("empty")
                if numbers(r["source"]) != numbers(r["student_output"]):
                    flags.append("number_surface_mismatch")
                counts[direction] += 1
                out.write(json.dumps({**r, "student_output_sha256": sha(r["student_output"]),
                                      "reference": r["target"], "triage_flags": flags}, ensure_ascii=False) + "\n")
    instructions = """Review each real 1.8B output against the source. Reference is a potentially imperfect aid.
Return one JSONL record per id with id, source_sha256, target_sha256, student_output_sha256,
student_verdict (OK, MINOR_ERROR, MAJOR_ERROR, UNCERTAIN), error_categories, error_description,
corrected_target and correction_evidence. Check omissions, additions, names, numbers, negation,
conditions and natural Burmese/Chinese. Never infer an error solely from a string mismatch.
Do not change source, reference or student output. Mark uncertainty explicitly.
Corrections are candidates and require another review before training.
"""
    (a.output / "REVIEW.txt").write_text(instructions, encoding="utf-8")
    manifest = {"schema": "r39-r2-real-output-review-v1", "mining_summary_sha256": digest(a.mining / "summary.json"),
                "counts": dict(counts), "synthetic": False,
                "files": {f.name: digest(f) for f in sorted(a.output.iterdir())}}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()


