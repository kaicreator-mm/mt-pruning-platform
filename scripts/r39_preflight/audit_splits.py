#!/usr/bin/env python3
"""Audit exact and near cross-split text overlap without reading protected text."""
import argparse
import collections
import json
import pathlib
import unicodedata
from screen import file_sha, write_lines


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold()
                   if not unicodedata.category(c).startswith(("P", "Z", "C")))


def grams(s):
    return {s[i:i+3] for i in range(len(s)-2)} if len(s) >= 3 else ({s} if s else set())


def main():
    parser = argparse.ArgumentParser()
    for name in ("catalog", "screen", "queue", "output"):
        parser.add_argument("--" + name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists")
    cm = json.loads((args.catalog / "manifest.json").read_text())
    ch = {x["path"]:x["sha256"] for x in cm["outputs"]}
    if file_sha(args.catalog / "records.jsonl") != ch["records.jsonl"]:
        raise SystemExit("Catalog mismatch")
    sm = json.loads((args.screen / "summary.json").read_text())
    qm = json.loads((args.queue / "summary.json").read_text())
    if sm["catalog_records_sha256"] != ch["records.jsonl"] or qm["screen_sha256"] != file_sha(args.screen / "summary.json"):
        raise SystemExit("Input lineage mismatch")
    entries = []
    for split in ("fit", "cal", "dev_probe"):
        f = args.screen / (split + ".jsonl")
        if file_sha(f) != sm["files"][f.name]:
            raise SystemExit("Screen mismatch")
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            entries.append((r["id"], r["group"], split, r["direction"], r["source"], r["target"]))
    assignments = {}
    f = args.queue / "assignments.jsonl"
    if file_sha(f) != qm["files"][f.name]:
        raise SystemExit("Queue mismatch")
    for line in f.open(encoding="utf-8"):
        r = json.loads(line)
        assignments[r["id"]] = r
    for path in sorted((args.queue / "requests").glob("*.jsonl")):
        if file_sha(path) != qm["files"]["requests/" + path.name]:
            raise SystemExit("Request mismatch")
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            a = assignments[r["id"]]
            entries.append((r["id"], a["group"], a["split_proposed"], r["direction"], r["source"], r["target"]))
    # Historical fit is an exposure anchor, including pairs outside the selected SFT tracks.
    for line in (args.catalog / "records.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["role"] != "fit" or r["kind"] != "pair" or r["direction"] not in ("zh-my", "my-zh"):
            continue
        for c in r["candidates"]:
            if c["kind"] == "reference":
                entries.append((r["id"], "historical:" + r["id"], "fit", r["direction"], r["source"], c["text"]))
    # Index each language separately. Exact matching also covers short sentences.
    exact, postings, indexed = collections.defaultdict(list), collections.defaultdict(list), []
    conflicts, seen, quarantine = [], set(), set()
    # Index evaluation candidates first. Fit records only query that index.
    for id_, group, split, direction, source, target in sorted(entries, key=lambda e: e[2] == "fit"):
        sl, tl = direction.split("-")
        for lang, text in ((sl, source), (tl, target)):
            s = normalize(text)
            if not s:
                continue
            g = grams(s)
            hits = set(exact.get((lang, s), ()))
            if len(s) >= 12:
                for gram in g:
                    hits.update(postings[(lang, gram)])
            for i in hits:
                other_id, other_group, other_split, og, os = indexed[i]
                if split == other_split or group == other_group:
                    continue
                if s != os and (len(s) < 12 or len(os) < 12 or len(g & og) / len(g | og) < 0.8):
                    continue
                pair = tuple(sorted((group, other_group)))
                if pair in seen:
                    continue
                seen.add(pair)
                # Preserve training anchors. Quarantine evaluation groups on both sides otherwise.
                if split == "fit":
                    quarantine.add(other_group)
                elif other_split == "fit":
                    quarantine.add(group)
                else:
                    quarantine.update((group, other_group))
                conflicts.append({"id": id_, "group": group, "split": split,
                                  "other_id": other_id, "other_group": other_group, "other_split": other_split,
                                  "match": "exact" if s == os else "trigram_0.80"})
            if split == "fit":
                continue
            n = len(indexed)
            indexed.append((id_, group, split, g, s))
            exact[(lang, s)].append(n)
            if len(s) >= 12:
                for gram in g:
                    postings[(lang, gram)].append(n)
    args.output.mkdir(parents=True)
    write_lines(args.output / "conflicts.jsonl", conflicts)
    write_lines(args.output / "quarantined_groups.jsonl", ({"group":g} for g in sorted(quarantine)))
    result = {"schema":"r39-split-audit-v1", "conflict_group_pairs":len(conflicts),
              "quarantined_groups":len(quarantine), "matches":dict(collections.Counter(x["match"] for x in conflicts)),
              "screen_sha256":file_sha(args.screen / "summary.json"), "queue_sha256":file_sha(args.queue / "summary.json"),
              "catalog_sha256":ch["records.jsonl"], "release_ready":False,
              "scope":"Selected and proposed pairs versus each other and historical fit references. Protected cal/dev/holdout text not compared."}
    result["files"] = {f.name:file_sha(f) for f in sorted(args.output.glob("*.jsonl"))}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

