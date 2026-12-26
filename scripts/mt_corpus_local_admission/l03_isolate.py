"""L03: Train / Dev / Test isolation check by fingerprint.

Usage (venv python): python -I l03_isolate.py --candidates CAND.jsonl.gz --protected DIR[,DIR2 ...]
                      --out isolation_report.json [--overlap overlaps.json]

Protected sets are read only to derive normalized hashes and char-4-gram sketches; no protected text is
written anywhere. Output lists the offending candidate ids with the protected file they hit.
Checks per language (zh/en/my): normalized exact hash, near-dup (4-gram Jaccard >= 0.75), and
family-id intersection between candidates and protected units.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NEAR_JACCARD, iter_jsonl, jaccard, norm, norm_hash, shingles, sketch, write_json

FAM_KEYS = re.compile(r"^(semantic_family_id|family_id|family|semantic_family|group|group_id|reconciled_group_id|scenario_family_id)$")
MIN_SHARED = 8


def walk_strings(o, cb, key=""):
    if isinstance(o, str):
        cb(o, key)
    elif isinstance(o, dict):
        for k, v in o.items():
            walk_strings(v, cb, k)
    elif isinstance(o, list):
        for v in o:
            walk_strings(v, cb, key)


def protected_strings(path: Path, strings: dict, fams: set):
    """Collect natural-language strings and family ids from one protected file (never printed)."""
    def cb(s, key):
        if FAM_KEYS.match(key) and 3 <= len(s) <= 120 and " " not in s and "\n" not in s:
            fams.add(s)
            return
        if len(s) < 2 or len(s) > 5000 or re.fullmatch(r"[0-9a-f]{16,64}", s) or s.startswith(("{", "[", "http")):
            return
        if not re.search(r"[A-Za-z\u00c0-\u024f\u4e00-\u9fff\u1000-\u109f]", s):
            return
        strings.setdefault(norm_hash(s), s)

    try:
        if path.suffix == ".gz" and not path.name.endswith(".jsonl.gz"):
            return "archive_skipped"
        if path.suffix in (".jsonl", ".json", ".gz"):
            if path.suffix == ".json":
                walk_strings(json.loads(path.read_text(encoding="utf-8", errors="replace")), cb)
            else:
                for _, o in iter_jsonl(path):
                    walk_strings(o, cb)
        elif path.suffix in (".txt", ".tsv", ".csv", ".md"):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                for piece in re.split(r"\t|,{1,}", line)[:6]:
                    cb(piece, "")
        else:
            return "type_skipped"
    except Exception as e:  # noqa: BLE001
        return f"error:{type(e).__name__}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--protected", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overlap")
    a = ap.parse_args()

    cands = [json.loads(l) for l in gzip.open(a.candidates, "rt", encoding="utf-8")]
    sh_of, by_nh, sk_idx = {}, defaultdict(list), defaultdict(list)
    meta = {}
    for o in cands:
        for lang in ("zh", "my", "en"):
            t = o.get(lang) or ""
            if not norm(t):
                continue
            k = len(sh_of)
            sh_of[k] = shingles(t)
            by_nh[norm_hash(t)].append(k)
            for v in set(sketch(sh_of[k])):
                sk_idx[v].append(k)
            meta[k] = (o["id"], lang, o.get("fam") or o.get("semantic_family_id"))
    print("candidate strings", len(sh_of))

    files, hits, prot_fams, n_str = [], [], set(), 0
    roots = [Path(p) for p in a.protected.split(",")]
    for root in roots:
        for p in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if not p.is_file():
                continue
            strings, fams, shs = {}, set(), {}
            status = protected_strings(p, strings, fams)
            rel = p.as_posix().split("_tmp/mt-localadm-v1/")[-1].split("mt-pruning-platform/")[-1]
            if status:
                files.append({"file": rel, "status": status})
                continue
            n_str += len(strings)
            prot_fams |= fams
            fh = []
            for h, s in strings.items():
                for k in by_nh.get(h, ()):
                    fh.append((k, "exact", 1.0))
                sh = shingles(s)
                if len(sh) < 3:
                    continue
                cnt = Counter()
                for v in set(sketch(sh)):
                    for k in sk_idx.get(v, ()):
                        cnt[k] += 1
                for k, c in cnt.items():
                    if c >= MIN_SHARED:
                        j = jaccard(sh, sh_of[k])
                        if j >= NEAR_JACCARD:
                            fh.append((k, "near", round(j, 4)))
            # collapse: one line per (candidate string, type) with the best jaccard
            best = {}
            for k, t, j in fh:
                key = (k, t)
                if key not in best or j > best[key]:
                    best[key] = j
            for (k, t), j in best.items():
                hits.append({"candidate_id": meta[k][0], "lang": meta[k][1], "semantic_family_id": meta[k][2],
                             "type": t, "jaccard": j, "protected_file": rel})
            files.append({"file": rel, "status": "checked", "unique_strings": len(strings), "family_ids": len(fams), "hits": len(best)})
    fam_hits = sorted({m.get("fam") or m.get("semantic_family_id") for m in cands if (m.get("fam") or m.get("semantic_family_id")) in prot_fams})
    cand_ids = {h["candidate_id"] for h in hits}
    fams = {h["semantic_family_id"] for h in hits}
    by_type = Counter(h["type"] for h in hits)
    by_src = Counter(h["protected_file"].split("/")[0] for h in hits)
    report = {
        "label": "L03_ISOLATION_FINGERPRINT_CHECK", "threshold_jaccard": NEAR_JACCARD,
        "candidates_checked": len(cands), "protected_files": len(files),
        "protected_files_checked": sum(1 for f in files if f["status"] == "checked"),
        "protected_unique_strings_per_file_sum": n_str, "protected_family_ids": len(prot_fams),
        "overlap_records": len(cand_ids), "overlap_semantic_families": len(fams), "overlap_by_type": dict(by_type),
        "overlap_by_source_group": dict(by_src), "family_id_intersections": fam_hits,
        "verbatim": len(by_type) and by_type.get("exact", 0) == 0,
        "note": "Protected text was read only inside this process to derive hashes/sketches; no protected text is emitted. "
                "Near-dup uses char-4-gram Jaccard >= 0.75 after NFKC+casefold+punctuation/space removal.",
        "overlaps": hits, "files": files,
    }
    write_json(a.out, report)
    if a.overlap:
        Path(a.overlap).write_text(json.dumps(hits, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("candidates_checked", "protected_files_checked", "overlap_records", "overlap_semantic_families",
                                              "overlap_by_type", "overlap_by_source_group", "family_id_intersections")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
