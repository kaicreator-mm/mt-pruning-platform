#!/usr/bin/env python3
"""Separate teacher-backed and provisional real-error training candidates."""
import argparse
import collections
import hashlib
import json
import pathlib
import shutil
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    for k in ("prepared", "ledger", "mining", "notes", "output"):
        p.add_argument("--" + k, required=True, type=pathlib.Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output exists")
    paths = {k: getattr(a, k) for k in ("prepared", "ledger", "mining", "notes")}
    summaries = {k: json.loads((v / "summary.json").read_text()) for k, v in paths.items()}
    checks = [("prepared", "fit_tokens.jsonl", summaries["prepared"]["files"]["fit_tokens.jsonl"]),
              ("ledger", "ledger.jsonl", summaries["ledger"]["ledger_sha256"]),
              ("mining", "outputs.jsonl", summaries["mining"]["outputs_sha256"]),
              ("notes", "notes.jsonl", summaries["notes"]["notes_sha256"])]
    for kind, name, expected in checks:
        if digest(paths[kind] / name) != expected:
            raise SystemExit("input changed: " + kind)
    if summaries["notes"]["mining_summary_sha256"] != digest(a.mining / "summary.json"):
        raise SystemExit("note lineage mismatch")
    fit = {r["id"]: r for r in read(a.prepared / "fit_tokens.jsonl")}
    mined = {r["id"]: r for r in read(a.mining / "outputs.jsonl")}
    teacher, provisional, held, seen = [], [], [], set()
    for r in read(a.ledger / "ledger.jsonl"):
        v = r["teacher_assessment"]
        if not v or v["student_verdict"] != "MAJOR_ERROR":
            continue
        rid = r["id"]
        if rid in seen:
            raise SystemExit("duplicate error id")
        seen.add(rid)
        t = fit.get(rid)
        if (not t or t["source"] != r["source"] or t["target"] != r["reference"] or
                v.get("corrected_target") != t["target"]):
            held.append({"id": rid, "reason": "reference_or_correction_not_admitted"})
            continue
        teacher.append({**t, "hard_evidence": {"status": "TEACHER_ASSESSED",
                        "student_output_sha256": sha(r["student_output"]), "reviewer": v["reviewer"]}})
    for n in read(a.notes / "notes.jsonl"):
        if n["status"] != "PROBABLE_MAJOR":
            continue
        rid = n["id"]
        if rid in seen:
            raise SystemExit("duplicate error id")
        seen.add(rid)
        r, t = mined.get(rid), fit.get(rid)
        if (not r or not t or sha(r["student_output"]) != n["student_output_sha256"] or
                sha(r["source"]) != n["source_sha256"] or r["source"] != t["source"] or
                r["target"] != t["target"] or r["capped"]):
            held.append({"id": rid, "reason": "unmatched_or_capped_output"})
            continue
        provisional.append({**t, "hard_evidence": {"status": "ASSISTANT_PROBABLE",
                            "student_output_sha256": n["student_output_sha256"],
                            "reviewer": n["reviewer"], "category": n["category"]}})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temp = pathlib.Path(tempfile.mkdtemp(prefix=".hard-", dir=a.output.parent))
    try:
        for name, rows in (("teacher_assessed.jsonl", teacher), ("provisional.jsonl", provisional), ("held.jsonl", held)):
            write(temp / name, rows)
        report = {"schema": "r39-r2-hard-pool-v1", "release_ready": False,
                  "teacher_assessed": len(teacher), "provisional": len(provisional), "held": len(held),
                  "inputs": {k: digest(v / "summary.json") for k, v in paths.items()},
                  "files": {f.name: digest(f) for f in temp.iterdir()},
                  "note": "Rows already exist in fit. Provisional notes need semantic confirmation; no rows are added to the paired plan."}
        (temp / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        temp.rename(a.output)
    except Exception:
        shutil.rmtree(temp)
        raise
    print(json.dumps({k: report[k] for k in ("teacher_assessed", "provisional", "held")}))


if __name__ == "__main__":
    main()
