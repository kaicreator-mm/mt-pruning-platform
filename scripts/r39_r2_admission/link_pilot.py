#!/usr/bin/env python3
"""Bind teacher assessments to actual recorded fit-only student generations."""
import argparse
import collections
import hashlib
import json
import pathlib

MODEL_SHA = "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "admission", "output"):
        p.add_argument("--" + k, required=True, type=pathlib.Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output exists")
    adm = json.loads((a.admission / "summary.json").read_text())
    if digest(a.admission / "student_corrections.jsonl") != adm["files"]["student_corrections.jsonl"]:
        raise SystemExit("assessment changed")
    assessments = {r["id"]: r for r in read(a.admission / "student_corrections.jsonl")}
    actual, inputs = {}, {}
    for path in sorted(a.root.glob("student-pilot-*-v1")):
        summary = json.loads((path / "summary.json").read_text())
        if summary.get("model_sha256", MODEL_SHA) != MODEL_SHA:
            raise SystemExit("student model mismatch")
        if digest(path / "outputs.jsonl") != summary["outputs_sha256"]:
            raise SystemExit("student output changed")
        inputs[path.name] = {"summary_sha256": digest(path / "summary.json"),
                              "outputs_sha256": summary["outputs_sha256"],
                              "model_hash_attested": "model_sha256" in summary}
        for r in read(path / "outputs.jsonl"):
            if r["id"] in actual:
                raise SystemExit("duplicate student output")
            actual[r["id"]] = (r, path.name)
    if not set(assessments).issubset(actual):
        raise SystemExit("unmatched assessment")
    ledger, counts = [], collections.Counter()
    for rid, (r, pilot) in actual.items():
        v = assessments.get(rid)
        if v:
            for field, source in (("source", "source"), ("reference", "reference"), ("student_output", "student_output")):
                if r[source] != v[field] or sha(r[source]) != v[field + "_sha256"]:
                    raise SystemExit("assessment binding mismatch: " + rid)
            if r["direction"] != v["direction"]:
                raise SystemExit("direction mismatch")
        verdict = v["student_verdict"] if v else "PENDING"
        counts[verdict] += 1
        ledger.append({**r, "pilot": pilot, "teacher_assessment": v, "assessment_status": verdict,
                       "training_admission": "SECOND_REVIEW_REQUIRED" if v else "UNREVIEWED"})
    a.output.mkdir(parents=True)
    with (a.output / "ledger.jsonl").open("x", encoding="utf-8") as f:
        for r in ledger:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"schema": "r39-r2-real-error-ledger-v1", "counts": dict(counts), "pilots": inputs,
               "admission_sha256": digest(a.admission / "summary.json"),
               "ledger_sha256": digest(a.output / "ledger.jsonl"), "release_ready": False,
               "note": "Teacher judgments are provisional and corrections are not training labels."}
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()


