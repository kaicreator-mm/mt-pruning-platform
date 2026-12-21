#!/usr/bin/env python3
"""Prepare bounded semantic review batches for the unreviewed expansion pool."""
import argparse
import collections
import json
import pathlib
from screen import Groups, SEED, checks, file_sha, norm, sha, write_lines

TRACKS = ("A1", "A2", "B2", "B6", "T01", "T02")


def grouped(rows):
    groups, texts, catalog_groups = Groups(), {}, {}
    pairs = [r for r in rows if r["kind"] == "pair" and r["direction"] in ("zh-my", "my-zh")]
    for r in pairs:
        id_ = r["id"]
        groups.root(id_)
        g = r["catalog_group"]
        if g in catalog_groups:
            groups.join(id_, catalog_groups[g])
        else:
            catalog_groups[g] = id_
        sl, tl = r["direction"].split("-")
        for lang, value in [(sl, r["source"])] + [(tl, c["text"]) for c in r["candidates"] if c["verdict"] != "REJECT"]:
            key = (lang, norm(value))
            if not key[1]:
                continue
            if key in texts:
                groups.join(id_, texts[key])
            else:
                texts[key] = id_
    members = collections.defaultdict(list)
    for r in pairs:
        members[groups.root(r["id"])].append(r)
    return list(members.values())


def main():
    p = argparse.ArgumentParser()
    for name in ("catalog", "screen", "output"):
        p.add_argument("--" + name, type=pathlib.Path, required=True)
    p.add_argument("--batch-size", type=int, default=100)
    args = p.parse_args()
    if args.output.exists() or args.batch_size < 1:
        raise SystemExit("Output exists or invalid batch size")
    manifest = json.loads((args.catalog / "manifest.json").read_text())
    hashes = {x["path"]: x["sha256"] for x in manifest["outputs"]}
    if file_sha(args.catalog / "records.jsonl") != hashes["records.jsonl"]:
        raise SystemExit("Catalog hash mismatch")
    summary = json.loads((args.screen / "summary.json").read_text())
    if summary["catalog_records_sha256"] != hashes["records.jsonl"]:
        raise SystemExit("Screen catalog mismatch")
    selected = {}
    for split in ("fit", "cal", "dev_probe"):
        f = args.screen / (split + ".jsonl")
        if file_sha(f) != summary["files"][f.name]:
            raise SystemExit("Screen hash mismatch")
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            selected[r["id"]] = (r["group"], split)
    rows = [json.loads(line) for line in (args.catalog / "records.jsonl").open(encoding="utf-8")]
    counts, batches, assignments, audit = collections.Counter(), collections.defaultdict(list), [], []
    for rs in grouped(rows):
        gid = sha("\n".join(sorted(r["id"] for r in rs)))[:24]
        splits = set()
        for r in rs:
            if r["id"] in selected:
                expected, split = selected[r["id"]]
                if expected != gid:
                    raise ValueError("Group reconstruction mismatch")
                splits.add(split)
        if len(splits) > 1:
            raise ValueError("Existing split leakage")
        if any(r["role"] == "fit" for r in rs):
            counts["groups_with_historical_fit"] += 1
            continue
        used = {r["direction"] for r in rs if r["id"] in selected}
        bucket = int(sha(SEED + ":" + gid)[:16], 16) % 1000
        split = "fit" if bucket < 800 else "cal" if bucket < 900 else "dev_probe"
        for r in sorted(rs, key=lambda r: (TRACKS.index(r["track"]) if r["track"] in TRACKS else 99, r["id"])):
            track, direction = r["track"], r["direction"]
            if r["id"] in selected or r["role"] != "unassigned" or track not in TRACKS:
                continue
            if direction in used or "historical_group_collision" in r["flags"] or "mixed_role_group" in r["flags"]:
                counts["collision"] += 1
                continue
            if any(v["verdict"] != "ACCEPT" for v in r["reviews"]):
                counts["previous_review_nonaccept"] += 1
                continue
            cs = [c for c in r["candidates"] if c["verdict"] != "REJECT" and
                  ((c["kind"] == "reference_candidate" and c["origin"].startswith(("wave01/", "wave02/"))) or
                   (track in ("T01", "T02") and c["kind"] == "teacher" and c["origin"].startswith("wave03/")))]
            if len(cs) != 1:
                counts["ambiguous_candidate"] += 1
                continue
            c = cs[0]
            reasons = checks(r["source"], c["text"], direction)
            if reasons:
                counts.update("filter:" + x for x in reasons)
                continue
            used.add(direction)
            req = {"id": r["id"], "direction": direction, "source": r["source"], "target": c["text"],
                   "source_sha256": sha(r["source"]), "target_sha256": sha(c["text"])}
            batches[(track, direction)].append(req)
            assignments.append({"id": r["id"], "group": gid, "split_proposed": split, "track": track,
                                "target_origin": c["origin"], "target_sha256": c["sha256"],
                                "status": "SEMANTIC_REVIEW_REQUIRED"})
            counts["queued|" + track + "|" + direction + "|" + split] += 1
    args.output.mkdir(parents=True)
    dest = args.output / "requests"
    dest.mkdir()
    for (track, direction), items in sorted(batches.items()):
        items.sort(key=lambda r: sha(SEED + ":review:" + r["id"]))
        for i in range(0, len(items), args.batch_size):
            write_lines(dest / ("%s-%s-%03d.jsonl" % (track, direction, i // args.batch_size + 1)),
                        items[i:i+args.batch_size])
        # A deterministic sample for early quality estimation, separate from any training approval.
        audit.extend(items[:min(20, len(items))])
    write_lines(args.output / "assignments.jsonl", sorted(assignments, key=lambda r:r["id"]))
    write_lines(args.output / "audit_sample.jsonl", audit)
    result = {"schema": "r39-semantic-review-queue-v1", "release_ready": False,
              "catalog_sha256": hashes["records.jsonl"], "screen_sha256": file_sha(args.screen / "summary.json"),
              "builder_sha256": file_sha(pathlib.Path(__file__)), "counts": dict(sorted(counts.items())),
              "requests": len(assignments), "audit_sample": len(audit), "batch_size": args.batch_size,
              "files": {str(f.relative_to(args.output)): file_sha(f) for f in sorted(args.output.rglob("*.jsonl"))},
              "note": "Proposed splits are not approved. Review all candidates before promotion; protected text was not compared."}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k:result[k] for k in ("requests", "audit_sample", "counts")}, sort_keys=True))


if __name__ == "__main__":
    main()

