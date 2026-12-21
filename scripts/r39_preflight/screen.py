#!/usr/bin/env python3
"""Produce provisional, group-separated SFT candidates from a catalog."""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import unicodedata

SEED = "R39-R2-screen-v1"


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


def digits(s):
    s = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)
    return sorted(re.findall(r"[0-9]+(?:[.,][0-9]+)*", s))


def script_count(s, lang):
    def is_han(c):
        return "CJK UNIFIED IDEOGRAPH" in unicodedata.name(c, "") or "CJK COMPATIBILITY IDEOGRAPH" in unicodedata.name(c, "")
    def is_myanmar(c):
        n = ord(c)
        return 0x1000 <= n <= 0x109f or 0xaa60 <= n <= 0xaa7f or 0xa9e0 <= n <= 0xa9ff
    return sum(is_han(c) if lang == "zh" else is_myanmar(c) and unicodedata.category(c)[0] in "LM" for c in s)


def checks(src, tgt, direction):
    reasons = []
    a, b = direction.split("-")
    if not src.strip() or not tgt.strip():
        reasons.append("empty")
    if norm(src) == norm(tgt):
        reasons.append("identical")
    if any(c == "\ufffd" or (unicodedata.category(c) == "Cc" and c not in "\n\r\t") for c in src + tgt):
        reasons.append("encoding")
    if "\n" in src or "\n" in tgt:
        reasons.append("multiline")
    if max(len(src), len(tgt)) > 500:
        reasons.append("long")
    for s, lang, side in [(src, a, "source"), (tgt, b, "target")]:
        n = script_count(s, lang)
        letters = sum(unicodedata.category(c)[0] in "LM" for c in s)
        if n < (2 if lang == "zh" else 4) or n / max(letters, 1) < 0.35:
            reasons.append("script_" + side)
    zh, my = (src, tgt) if a == "zh" else (tgt, src)
    ratio = len(norm(my)) / max(len(norm(zh)), 1)
    if not 0.55 <= ratio <= 12:
        reasons.append("length_ratio")
    if digits(src) != digits(tgt):
        reasons.append("digits")
    return reasons


class Groups:
    def __init__(self):
        self.parents = {}

    def root(self, x):
        self.parents.setdefault(x, x)
        if self.parents[x] != x:
            self.parents[x] = self.root(self.parents[x])
        return self.parents[x]

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def write_lines(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists")
    manifest = json.loads((args.catalog / "manifest.json").read_text())
    hashes = {x["path"]: x["sha256"] for x in manifest["outputs"]}
    if file_sha(args.catalog / "records.jsonl") != hashes["records.jsonl"]:
        raise SystemExit("Catalog hash mismatch")
    rows = [json.loads(line) for line in (args.catalog / "records.jsonl").open(encoding="utf-8")]
    groups, texts, catalog_groups = Groups(), {}, {}
    for r in rows:
        if r["kind"] != "pair" or r["direction"] not in ("zh-my", "my-zh"):
            continue
        id_ = r["id"]
        groups.root(id_)
        g = r["catalog_group"]
        if g in catalog_groups:
            groups.join(id_, catalog_groups[g])
        else:
            catalog_groups[g] = id_
        # Link exact texts on either language side, including short texts.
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
    for r in rows:
        if r["kind"] == "pair" and r["direction"] in ("zh-my", "my-zh"):
            members[groups.root(r["id"])].append(r)
    out, queue, rejects = [], [], []
    counts = collections.Counter()
    for rs in members.values():
        gid = sha("\n".join(sorted(r["id"] for r in rs)))[:24]
        has_legacy = any(r["role"] == "fit" for r in rs)
        chosen = set()
        # Prefer the historical SFT source when a source occurs more than once.
        ordered = sorted(rs, key=lambda r: (r["role"] != "fit", {"FT": 0, "B2": 1, "B6": 2, "A1": 3}.get(r["track"], 9), r["id"]))
        for r in ordered:
            track, role = r["track"], r["role"]
            if role == "fit" and track in ("FT", "B2", "B6"):
                candidates = [c for c in r["candidates"] if c["kind"] == "reference" and c["origin"] == "legacy/d03-v2"]
                tier = "historical_sft"
            elif role == "unassigned" and track == "A1" and any(v["verdict"] == "ACCEPT" for v in r["reviews"]) and not any(v["verdict"] != "ACCEPT" for v in r["reviews"]):
                candidates = [c for c in r["candidates"] if c["kind"] == "reference_candidate" and c["origin"].startswith("wave02/")]
                tier = "reviewed_candidate"
            else:
                candidates, tier = [], "pending"
            if len(candidates) != 1:
                counts["outside_pilot"] += 1
                continue
            c = candidates[0]
            reasons = checks(r["source"], c["text"], r["direction"])
            if "historical_group_collision" in r["flags"] or "mixed_role_group" in r["flags"]:
                reasons.append("catalog_collision")
            if has_legacy and role != "fit":
                reasons.append("legacy_group_collision")
            if r["direction"] in chosen:
                reasons.append("group_direction_duplicate")
            record = {"id": r["id"], "group": gid, "direction": r["direction"], "source": r["source"],
                      "target": c["text"], "target_origin": c["origin"], "tier": tier, "track": track}
            if reasons:
                rejects.append({"id": r["id"], "group": gid, "reasons": reasons})
                counts.update("filter:" + x for x in reasons)
                continue
            chosen.add(r["direction"])
            bucket = int(sha(SEED + ":" + gid)[:16], 16) % 1000
            split = "fit" if role == "fit" or bucket < 800 else "cal" if bucket < 900 else "dev_probe"
            record["split"] = split
            out.append(record)
            counts[tier + "|" + split + "|" + r["direction"]] += 1
    # Keep unreviewed candidate texts in a separate queue for later semantic review.
    selected = {r["id"] for r in out}
    for r in rows:
        if r["id"] in selected or r["kind"] != "pair" or r["direction"] not in ("zh-my", "my-zh"):
            continue
        if r["role"] == "unassigned" and r["candidates"]:
            queue.append({"id": r["id"], "catalog_group": r["catalog_group"], "track": r["track"],
                          "direction": r["direction"], "source": r["source"], "flags": r["flags"],
                          "candidates": r["candidates"], "reviews": r["reviews"]})
    args.output.mkdir(parents=True)
    ordered = sorted(out, key=lambda r: sha(SEED + ":order:" + r["id"]))
    for split in ("fit", "cal", "dev_probe"):
        write_lines(args.output / (split + ".jsonl"), (r for r in ordered if r["split"] == split))
    write_lines(args.output / "baseline_fit.jsonl", (r for r in ordered if r["split"] == "fit" and r["tier"] == "historical_sft"))
    write_lines(args.output / "review_queue.jsonl", queue)
    write_lines(args.output / "filtered.jsonl", rejects)
    summary = {"schema": "r39-screen-v1", "seed": SEED, "catalog_records_sha256": hashes["records.jsonl"],
               "builder_sha256": file_sha(pathlib.Path(__file__)), "counts": dict(sorted(counts.items())),
               "review_queue": len(queue), "release_ready": False,
               "limitations": ["Semantic fidelity of historical and reviewed candidates remains unverified.",
                               "New cal/dev are provisional and drawn only from A1.",
                               "Protected non-fit texts were not compared; additional isolation is required.",
                               "Heuristic filters do not establish translation correctness."]}
    summary["files"] = {f.name: file_sha(f) for f in sorted(args.output.glob("*.jsonl"))}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

