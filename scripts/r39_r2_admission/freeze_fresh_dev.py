"""Freeze a same-lineage development cross-check from fully unexposed families.

Only original fit, selected scale training data and the public development
record are used as overlap anchors. Protected evaluation data are never read.
The resulting panel remains synthetic and is not independent certification.
"""
import argparse
import collections
import json
from pathlib import Path

from overlap_audit import Index, digest, file_hash, read_lines

SALT = "r39-r2-v2-fresh-dev-20261223:"


def rank(text):
    return digest((SALT + text).encode())


def anchors(cache):
    old = cache / "r39-r2-data-catalog-v1/prepared-final-v1/fit_tokens.jsonl"
    if file_hash(old) != "452786ef4ea87e4d4a46ba831577eafab856793b44c74aad2f6a0802b2fa79c7":
        raise ValueError("original fit identity mismatch")
    index = Index()
    for row in read_lines(old):
        if row["split"] != "fit":
            raise ValueError("expected fit-only anchors")
        index.add_pair(row)
    scale = cache / "r39-r2-gemini-scale-v1"
    summary = json.loads((scale / "prepared/summary.json").read_text())
    selected_path = scale / "selected_ids.jsonl"
    selected = {r["id"] for r in read_lines(selected_path)}
    if len(selected) != summary["selected_10k"]:
        raise ValueError("scale selection count mismatch")
    seen = set()
    hashes = {}
    for name, expected in sorted(summary["input_sha256"].items()):
        path = scale / "input" / name
        hashes[name] = file_hash(path)
        if hashes[name] != expected:
            raise ValueError("scale input identity mismatch")
        for row in read_lines(path):
            if row["id"] in selected:
                index.add_pair(row)
                seen.add(row["id"])
    old_ids = {r["id"] for r in read_lines(old)}
    if seen | (selected & old_ids) != selected:
        raise ValueError("unbound selected ids")
    dev = cache / "r39-r1-p01-hf18-fp16-vv1/records.json"
    if file_hash(dev) != "7d8a08b47a7763761665bafeaa9645d86a2cba73d570f3288516daf6b8b42c65":
        raise ValueError("historical development identity mismatch")
    historical = json.loads(dev.read_text())
    source_hashes = {r["source_sha256"] for r in historical}
    for row in historical:
        index.add(row["direction"].split("-")[1], row["text_reference"])
    return index, source_hashes, {"original_fit": file_hash(old), "scale_selection": file_hash(selected_path),
                                  "scale_inputs": hashes, "historical_dev": file_hash(dev)}


def all_reviewed_rows(root):
    all_rows = []
    for frag in sorted(root.glob("review-bound*/manifest-fragment.json")):
        manifest = json.loads(frag.read_text())
        for item in manifest["files"]:
            source = root / "generation" / item["input_path"]
            review = frag.parent / item["output_path"]
            if file_hash(source) != item["input_sha256"] or file_hash(review) != item["output_sha256"]:
                raise ValueError("review identity mismatch")
            raw = {r["id"]: r for r in read_lines(source)}
            marks = read_lines(review)
            if len(marks) != len(raw) or len(marks) != item["reviewed_rows"]:
                raise ValueError("only fully reviewed sheets are supported")
            for mark in marks:
                r = raw[mark["id"]]
                if any(r[k] != mark[k] for k in ("direction", "family_id", "domain")):
                    raise ValueError("review identity mismatch")
                all_rows.append((r, mark["verdict"]))
    if len({r["id"] for r, _ in all_rows}) != len(all_rows):
        raise ValueError("duplicate reviewed rows")
    return all_rows


def choose(all_rows, index, source_hashes):
    groups = collections.defaultdict(list)
    for row, verdict in all_rows:
        groups[(row["direction"], row["family_id"])].append((row, verdict))
    eligible = collections.defaultdict(list)
    for (direction, family), members in groups.items():
        # Exclude the entire family if any member overlaps a prior fit or dev anchor.
        if any(index.overlaps_pair(r) or digest(r["source"].encode()) in source_hashes
               or digest(r["target"].encode()) in source_hashes for r, _ in members):
            continue
        accepted = [r for r, verdict in members if verdict == "ACCEPT"]
        if len(accepted) >= 8:
            eligible[direction].append((family, members[0][0]["domain"], accepted))
    chosen, reserved = [], []
    for direction in ("my-zh", "zh-my"):
        by_domain = collections.defaultdict(list)
        for family, domain, rows in eligible[direction]:
            by_domain[domain].append((family, rows))
        for values in by_domain.values():
            values.sort(key=lambda x: rank(x[0]))
        selected = []
        while len(selected) < 12:
            added = False
            for domain in sorted(by_domain, key=rank):
                if by_domain[domain]:
                    selected.append(by_domain[domain].pop(0))
                    added = True
                    if len(selected) == 12:
                        break
            if not added:
                raise ValueError("fewer than 12 unexposed reviewed families for " + direction)
        for family, rows in selected:
            reserved.append({"direction": direction, "family_id": family})
            for r in sorted(rows, key=lambda x: rank(x["id"]))[:8]:
                chosen.append({"token_record_sha256": rank(r["id"]), "semantic_family": family,
                               "direction": direction, "source": r["source"], "reference": r["target"],
                               "_id": r["id"]})
    for direction in ("my-zh", "zh-my"):
        rows = [r for r in chosen if r["direction"] == direction]
        screen = {r["_id"] for r in sorted(rows, key=lambda x: rank(x["_id"]))[:32]}
        for row in rows:
            row["screen"] = row.pop("_id") in screen
    return chosen, reserved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    index, source_hashes, anchor_hashes = anchors(args.cache)
    root = args.cache / "r39-r2-gemini-v2-raw"
    rows = all_reviewed_rows(root)
    panel, reserved = choose(rows, index, source_hashes)
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    path = args.out / "panel.jsonl"
    with path.open("x", encoding="utf-8") as f:
        for row in panel:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    fragments = {str(p.relative_to(root)): file_hash(p) for p in sorted(root.glob("review-bound*/manifest-fragment.json"))}
    manifest = {"schema": "r39-r2-v2-fresh-dev-v1", "panel_sha256": file_hash(path),
                "rows": len(panel), "reserved_families": reserved, "anchors": anchor_hashes,
                "review_fragments": fragments, "protected_evaluation_read": False,
                "limitations": ["same synthetic generation lineage as training",
                                "not independent bilingual certification",
                                "near detection cannot exclude semantic overlap",
                                "reserve all listed families from future training"]}
    with (args.out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    print(json.dumps({"rows": len(panel), "families": len(reserved), "panel_sha256": manifest["panel_sha256"]}))


if __name__ == "__main__":
    main()
