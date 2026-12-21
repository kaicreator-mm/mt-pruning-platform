#!/usr/bin/env python3
"""Import semantic decisions without automatically releasing training data."""
import argparse
import collections
import json
import pathlib
from screen import checks, file_sha, sha, write_lines

VERDICTS = ("ACCEPT", "REVISE", "REJECT", "UNCERTAIN")


def load_lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    p = argparse.ArgumentParser()
    for name in ("queue", "audit", "decisions", "output"):
        p.add_argument("--" + name, required=True, type=pathlib.Path)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists")
    qm = json.loads((args.queue / "summary.json").read_text())
    am = json.loads((args.audit / "summary.json").read_text())
    if am["queue_sha256"] != file_sha(args.queue / "summary.json"):
        raise SystemExit("Audit does not match queue")
    qfile = args.queue / "assignments.jsonl"
    if file_sha(qfile) != qm["files"][qfile.name]:
        raise SystemExit("Assignment hash mismatch")
    qfile = args.audit / "quarantined_groups.jsonl"
    if file_sha(qfile) != am["files"][qfile.name]:
        raise SystemExit("Audit hash mismatch")
    blocked = {r["group"] for r in load_lines(qfile)}
    assignments = {r["id"]:r for r in load_lines(args.queue / "assignments.jsonl")}
    requests = {}
    for f in sorted((args.queue / "requests").glob("*.jsonl")):
        if file_sha(f) != qm["files"]["requests/" + f.name]:
            raise SystemExit("Request hash mismatch")
        for r in load_lines(f):
            if r["id"] in requests:
                raise SystemExit("Duplicate request")
            requests[r["id"]] = r
    if set(requests) != set(assignments):
        raise SystemExit("Request identity mismatch")
    accepted, other, seen = [], [], set()
    counts = collections.Counter()
    for d in load_lines(args.decisions):
        id_ = d["id"]
        if id_ in seen or id_ not in requests:
            raise SystemExit("Duplicate or unknown decision ID")
        seen.add(id_)
        r, a = requests[id_], assignments[id_]
        if d.get("source_sha256") != sha(r["source"]) or d.get("target_sha256") != sha(r["target"]) or a["target_sha256"] != sha(r["target"]):
            raise SystemExit("Decision text identity mismatch")
        if d.get("verdict") not in VERDICTS or any(not isinstance(d.get(k), str) or not d[k].strip() for k in ("reviewer", "evidence")):
            raise SystemExit("Missing verdict, reviewer or evidence")
        if a["group"] in blocked:
            counts["quarantined"] += 1
            continue
        counts[d["verdict"]] += 1
        if d["verdict"] == "ACCEPT":
            if checks(r["source"], r["target"], r["direction"]):
                raise SystemExit("Mechanical check changed")
            accepted.append({**r, "group":a["group"], "split":a["split_proposed"],
                             "track":a["track"], "target_origin":a["target_origin"],
                             "review":d, "release_ready":False})
        else:
            other.append(d)
    args.output.mkdir(parents=True)
    for split in ("fit", "cal", "dev_probe"):
        write_lines(args.output / (split + ".jsonl"), (r for r in accepted if r["split"] == split))
    write_lines(args.output / "needs_followup.jsonl", other)
    result = {"schema":"r39-reviewed-candidates-v1", "release_ready":False, "counts":dict(counts),
              "pending":len(requests)-len(seen), "decisions_sha256":file_sha(args.decisions),
              "queue_sha256":file_sha(args.queue / "summary.json"), "audit_sha256":file_sha(args.audit / "summary.json"),
              "files":{f.name:file_sha(f) for f in sorted(args.output.glob("*.jsonl"))}}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
