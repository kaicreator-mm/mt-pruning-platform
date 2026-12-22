"""Audit reviewed R39-R2 v2 data against the existing fit pool, CPU only.

No protected evaluation data is read. The result contains no bilingual text.
"""
import argparse
import collections
import hashlib
import json
import unicodedata
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not unicodedata.category(c).startswith(("P", "Z", "C")))


def grams(text):
    return {text[i:i + 3] for i in range(max(0, len(text) - 2))}


class Index:
    """Conservative exact and character-trigram screening of prior fit data."""
    def __init__(self):
        self.exact = set()
        self.post = collections.defaultdict(list)
        self.items = []

    def add(self, language, text):
        s = norm(text)
        if not s or (language, s) in self.exact:
            return
        self.exact.add((language, s))
        g = grams(s)
        idx = len(self.items)
        self.items.append((s, g))
        for t in g:
            self.post[(language, t)].append(idx)

    def overlaps(self, language, text):
        s = norm(text)
        if (language, s) in self.exact:
            return True
        g = grams(s)
        if len(s) < 12 or not g:
            return False
        candidates = set()
        for t in g:
            posting = self.post.get((language, t), ())
            if len(posting) <= 150:
                candidates.update(posting)
        for idx in candidates:
            other, og = self.items[idx]
            if min(len(s), len(other)) / max(len(s), len(other)) < 0.8:
                continue
            if len(g & og) / len(g | og) >= 0.80:
                return True
        return False

    def add_pair(self, row):
        a, b = row["direction"].split("-")
        self.add(a, row["source"])
        self.add(b, row["target"])

    def overlaps_pair(self, row):
        a, b = row["direction"].split("-")
        return self.overlaps(a, row["source"]) or self.overlaps(b, row["target"])


def read_lines(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def checked_review(root):
    rows, hashes = [], {}
    for fragment in sorted(root.glob("review-bound*/manifest-fragment.json")):
        data = json.loads(fragment.read_text(encoding="utf-8"))
        hashes[str(fragment.relative_to(root))] = file_hash(fragment)
        for item in data["files"]:
            source = root / "generation" / item["input_path"]
            review = fragment.parent / item["output_path"]
            if file_hash(source) != item["input_sha256"] or file_hash(review) != item["output_sha256"]:
                raise ValueError("review lineage hash mismatch")
            original = {r["id"]: r for r in read_lines(source)}
            marks = read_lines(review)
            if len(original) != item["total_rows"] or len(marks) != item["reviewed_rows"]:
                raise ValueError("review count mismatch")
            for mark in marks:
                row = original[mark["id"]]
                if any(row[k] != mark[k] for k in ("direction", "family_id", "domain")):
                    raise ValueError("review identity mismatch")
                if mark["verdict"] == "ACCEPT":
                    rows.append(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate reviewed ids")
    return rows, hashes



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    reviewed, review_hashes = checked_review(args.cache / "r39-r2-gemini-v2-raw")
    old = args.cache / "r39-r2-data-catalog-v1/prepared-final-v1/fit_tokens.jsonl"
    if file_hash(old) != "452786ef4ea87e4d4a46ba831577eafab856793b44c74aad2f6a0802b2fa79c7":
        raise ValueError("unexpected original fit identity")
    scale = args.cache / "r39-r2-gemini-scale-v1"
    summary = json.loads((scale / "prepared/summary.json").read_text(encoding="utf-8"))
    selected_path = scale / "selected_ids.jsonl"
    selected = {r["id"] for r in read_lines(selected_path)}
    if len(selected) != summary["selected_10k"]:
        raise ValueError("selected pool count mismatch")
    index = Index()
    seen = set()
    for row in read_lines(old):
        if row["split"] != "fit":
            raise ValueError("original anchor is not fit-only")
        index.add_pair(row)
        if row["id"] in selected:
            seen.add(row["id"])
    input_hashes = {}
    for name, expected in sorted(summary["input_sha256"].items()):
        path = scale / "input" / name
        input_hashes[name] = file_hash(path)
        if input_hashes[name] != expected:
            raise ValueError("scale input hash mismatch")
        for row in read_lines(path):
            if row["id"] in selected:
                index.add_pair(row)
                seen.add(row["id"])
    if seen != selected:
        raise ValueError("selected ids not bound to input data")
    result = {}
    for direction in ("my-zh", "zh-my"):
        own = [r for r in reviewed if r["direction"] == direction]
        counts = collections.Counter()
        for row in own:
            a, b = direction.split("-")
            flags = []
            for label, lang, text in (("source", a, row["source"]), ("target", b, row["target"])):
                if (lang, norm(text)) in index.exact:
                    kind = "exact"
                elif index.overlaps(lang, text):
                    kind = "near"
                else:
                    kind = "clean"
                counts[label + "_" + kind] += 1
                flags.append(kind)
            if all(k == "clean" for k in flags):
                counts["both_clean"] += 1
            if all(k == "exact" for k in flags):
                counts["both_exact"] += 1
        families = collections.defaultdict(list)
        for row in own:
            families[row["family_id"]].append(not index.overlaps_pair(row))
        counts["families_total"] = len(families)
        counts["families_all_clean"] = sum(all(v) for v in families.values())
        counts["families_at_least_eight_clean"] = sum(sum(v) >= 8 for v in families.values())
        result[direction] = {"reviewed_accept": len(own), "counts": dict(counts)}
    report = {"schema": "r39-r2-v2-fit-overlap-v1", "scope": "reviewed ACCEPT against full original fit and selected scale10k fit pool",
              "selected_pool_rows": len(selected), "selected_ids_sha256": file_hash(selected_path),
              "original_fit_sha256": file_hash(old), "scale_inputs": input_hashes,
              "review_fragments": review_hashes, "directions": result, "protected_evaluation_read": False,
              "method": "NFKC casefold remove punctuation/separators/controls; exact, then trigram Jaccard >= 0.8 with length ratio >= 0.8, minimum length 12, posting cap 150",
              "limitations": ["selected pool is a conservative bound on actual sampled rows",
                              "near detection can miss semantic equivalents and capped postings",
                              "data are reviewed synthetic candidates, not independent certification"]}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
