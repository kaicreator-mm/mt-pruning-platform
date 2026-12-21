#!/usr/bin/env python3
"""Admit unchanged fit pairs from a pinned, partial Gemini review snapshot."""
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
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty or non-string text")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def unique(items):
    result = {}
    for r in items:
        if r["id"] in result:
            raise ValueError("duplicate id: " + r["id"])
        result[r["id"]] = r
    return result


def checked_path(root, rel, expected):
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file() or digest(p) != expected:
        raise ValueError("invalid path or hash: " + rel)
    return p


def write_rows(path, items):
    with path.open("x", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=pathlib.Path, required=True)
    p.add_argument("--manifest", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("output already exists")
    root = a.root.resolve()
    hand = root / "gemini-handoff-v1"
    snap = a.manifest.resolve().parent
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    hm = json.loads((hand / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != "r39-gemini-review-manifest-v1" or hm["schema"] != "r39-gemini-handoff-v1":
        raise ValueError("unexpected schema")
    hand_files = {x["path"]: x for x in hm["files"]}
    screen = json.loads((root / "screen-v1/summary.json").read_text())
    for name, sha in screen["files"].items():
        checked_path(root / "screen-v1", name, sha)
    if digest(root / "screen-v1/summary.json") != hm["input_lineage"]["screen"]:
        raise ValueError("screen lineage mismatch")
    screen_fit = unique(rows(root / "screen-v1/fit.jsonl"))
    protected = set()
    for name in ("cal", "dev_probe"):
        protected.update(r["group"] for r in rows(root / ("screen-v1/" + name + ".jsonl")))
    sem = json.loads((root / "semantic-review-v1/summary.json").read_text())
    if digest(root / "semantic-review-v1/assignments.jsonl") != sem["files"]["assignments.jsonl"]:
        raise ValueError("assignment hash mismatch")
    assigned = unique(rows(root / "semantic-review-v1/assignments.jsonl"))
    requests = {}
    for name, sha in sem["files"].items():
        if name.startswith("requests/"):
            f = checked_path(root / "semantic-review-v1", name, sha)
            for r in rows(f):
                if r["id"] in requests:
                    raise ValueError("duplicate request")
                requests[r["id"]] = r
    ss = json.loads((root / "spotcheck-v1/summary.json").read_text())
    notes_file = root / "spotcheck-v1/notes.jsonl"
    if digest(notes_file) != ss["notes_sha256"]:
        raise ValueError("spotcheck hash mismatch")
    notes = unique(rows(notes_file))
    accepted, revisions, quarantine, students = [], [], [], []
    seen, counts, pending = set(), collections.Counter(), []
    for f in manifest["files"]:
        path = f["input_path"]
        if path not in hand_files or f["input_sha256"] != hand_files[path]["sha256"]:
            raise ValueError("handoff manifest mismatch: " + path)
        inp = checked_path(hand, path, f["input_sha256"])
        if f["status"] != "COMPLETED":
            pending.append(path)
            continue
        out = checked_path(snap, f["output_path"], f["output_sha256"])
        original, reviewed = unique(rows(inp)), unique(rows(out))
        if set(original) != set(reviewed) or len(original) != f["total_rows"] or len(reviewed) != f["reviewed_rows"]:
            raise ValueError("review coverage mismatch: " + path)
        local_counts = collections.Counter()
        for rid, r in original.items():
            key = ("student" if f["bucket"] == "04_student_corrections" else "pair", rid)
            if key in seen:
                raise ValueError("duplicate across shards: " + rid)
            seen.add(key)
            v = reviewed[rid]
            for field in ("source",):
                if text_hash(r[field]) != r[field + "_sha256"] or v[field + "_sha256"] != r[field + "_sha256"]:
                    raise ValueError("source mismatch: " + rid)
            if not v.get("reviewer"):
                raise ValueError("missing reviewer: " + rid)
            if f["bucket"] == "04_student_corrections":
                for field in ("reference", "student_output"):
                    if text_hash(r[field]) != r[field + "_sha256"] or v[field + "_sha256"] != r[field + "_sha256"]:
                        raise ValueError("student hash mismatch: " + rid)
                if any(v.get(k) != r.get(k) for k in ("source", "reference", "student_output", "direction")):
                    raise ValueError("student text changed: " + rid)
                local_counts[v["student_verdict"]] += 1
                students.append({**v, "admission": "SECOND_REVIEW_REQUIRED", "review_shard": f["output_path"]})
                counts["student|" + v["student_verdict"]] += 1
                continue
            if text_hash(r["target"]) != r["target_sha256"] or v["target_sha256"] != r["target_sha256"]:
                raise ValueError("target mismatch: " + rid)
            verdict = v["verdict"]
            if verdict not in ("ACCEPT", "REVISE", "REJECT", "UNCERTAIN") or not v.get("evidence"):
                raise ValueError("invalid review: " + rid)
            local_counts[verdict] += 1
            if rid in screen_fit:
                base = screen_fit[rid]
                if any(base[k] != r[k] for k in ("source", "target", "direction")):
                    raise ValueError("screen text mismatch: " + rid)
                group, track = base["group"], base["track"]
                origin = base["target_origin"]
            else:
                base = assigned[rid]
                req = requests[rid]
                if base["split_proposed"] != "fit" or any(req[k] != r[k] for k in ("source", "target", "direction")) or base["target_sha256"] != r["target_sha256"]:
                    raise ValueError("unmatched fit assignment: " + rid)
                group, track, origin = base["group"], base["track"], base["target_origin"]
            if group in protected:
                raise ValueError("protected group in fit: " + rid)
            record = {"id": rid, "group": group, "direction": r["direction"], "source": r["source"],
                      "target": r["target"], "source_sha256": r["source_sha256"], "target_sha256": r["target_sha256"],
                      "split": "fit", "track": track, "target_origin": origin, "tier": "gemini_reviewed",
                      "review": {k: v.get(k) for k in ("verdict", "reviewer", "evidence", "error_categories")},
                      "review_shard": f["output_path"]}
            note = notes.get(rid)
            if note and (note["source_sha256"] != r["source_sha256"] or note["target_sha256"] != r["target_sha256"]):
                raise ValueError("spotcheck binding mismatch: " + rid)
            if note and note["status"] in ("CHECK", "FLAG"):
                quarantine.append({**record, "reason": "spotcheck_" + note["status"], "spotcheck": note})
            elif verdict == "ACCEPT":
                accepted.append(record)
            elif verdict == "REVISE":
                revisions.append({**record, "suggested_target": v.get("revised_target"),
                                  "admission": "SECOND_REVIEW_REQUIRED"})
            else:
                quarantine.append({**record, "reason": verdict})
            counts[f["bucket"] + "|" + verdict] += 1
        if "verdicts" in f and any(local_counts[k] != n for k, n in f["verdicts"].items()):
            raise ValueError("verdict counts mismatch: " + path)
    if not accepted:
        raise ValueError("unexpected empty or non-partial review")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    temp = pathlib.Path(tempfile.mkdtemp(prefix=".admission-", dir=a.output.parent))
    try:
        for name, data in (("fit_reviewed.jsonl", accepted), ("revisions.jsonl", revisions),
                           ("quarantine.jsonl", quarantine), ("student_corrections.jsonl", students)):
            write_rows(temp / name, data)
        report = {"schema": "r39-r2-admission-v1", "release_ready": False,
                  "manifest_sha256": digest(a.manifest), "handoff_sha256": digest(hand / "manifest.json"),
                  "screen_sha256": digest(root / "screen-v1/summary.json"), "spotcheck_sha256": digest(notes_file),
                  "script_sha256": digest(pathlib.Path(__file__)), "review_counts": dict(counts),
                  "accepted": len(accepted), "revisions": len(revisions), "quarantine": len(quarantine),
                  "student_pending": len(students), "pending_shards": pending,
                  "direction_counts": dict(collections.Counter(r["direction"] for r in accepted)),
                  "limits": ["Partial Gemini review, no native independent verification",
                             "Protected evaluation text was not compared",
                             "Unreviewed revisions and student corrections are excluded",
                             "No training or release authorization is implied"],
                  "files": {p.name: digest(p) for p in temp.iterdir()}}
        (temp / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.rename(a.output)
    except Exception:
        shutil.rmtree(temp)
        raise
    print(json.dumps({k: report[k] for k in ("accepted", "revisions", "quarantine", "student_pending", "direction_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()


