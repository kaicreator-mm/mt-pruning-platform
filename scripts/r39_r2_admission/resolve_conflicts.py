#!/usr/bin/env python3
"""Quarantine direct disagreements between corpus and real-output reviews."""
import argparse
import collections
import hashlib
import json
import pathlib
import shutil
import tempfile


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(p, rows):
    with p.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    p = argparse.ArgumentParser()
    for k in ("admission", "ledger", "output"):
        p.add_argument("--" + k, type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output exists")
    adm = json.loads((a.admission / "summary.json").read_text())
    led = json.loads((a.ledger / "summary.json").read_text())
    if led["admission_sha256"] != digest(a.admission / "summary.json") or digest(a.ledger / "ledger.jsonl") != led["ledger_sha256"]:
        raise SystemExit("ledger lineage mismatch")
    for name, sha in adm["files"].items():
        if digest(a.admission / name) != sha:
            raise SystemExit("admission changed")
    assessment = {r["id"]: r for r in read(a.ledger / "ledger.jsonl") if r["teacher_assessment"]}
    accepted, quarantine = [], read(a.admission / "quarantine.jsonl")
    conflicts = []
    for r in read(a.admission / "fit_reviewed.jsonl"):
        v = assessment.get(r["id"])
        if v and v["teacher_assessment"]["corrected_target"] != r["target"]:
            if v["source"] != r["source"] or v["reference"] != r["target"]:
                raise SystemExit("conflict identity mismatch")
            conflicts.append(r["id"])
            quarantine.append({**r, "reason": "student_review_reference_disagreement",
                               "teacher_assessment": v["teacher_assessment"]})
        else:
            accepted.append(r)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temp = pathlib.Path(tempfile.mkdtemp(prefix=".resolve-", dir=a.output.parent))
    try:
        write(temp / "fit_reviewed.jsonl", accepted)
        write(temp / "quarantine.jsonl", quarantine)
        for name in ("revisions.jsonl", "student_corrections.jsonl"):
            shutil.copyfile(a.admission / name, temp / name)
        result = {**adm, "accepted": len(accepted), "quarantine": len(quarantine),
                  "direction_counts": dict(collections.Counter(r["direction"] for r in accepted)),
                  "resolution": {"prior_admission_sha256": digest(a.admission / "summary.json"),
                                 "ledger_sha256": digest(a.ledger / "summary.json"),
                                 "script_sha256": digest(pathlib.Path(__file__)), "conflict_ids": conflicts},
                  "files": {f.name: digest(f) for f in temp.iterdir()}}
        (temp / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temp.rename(a.output)
    except Exception:
        shutil.rmtree(temp)
        raise
    print(json.dumps({"accepted": len(accepted), "quarantine": len(quarantine), "conflicts": len(conflicts)}))


if __name__ == "__main__":
    main()

