"""Paired, CPU-only diagnostics for R39-R2 placement experiments.

Reads development outputs only. Does not change the frozen gate or emit text.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "r39_specialization" / "p01_baseline"))
import p01_scores  # noqa: E402


def load(path):
    raw = Path(path).read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("expected a record list")
    return rows, hashlib.sha256(raw).hexdigest()


def pair(base, candidate):
    left = {r["key"]: r for r in base}
    right = {r["key"]: r for r in candidate}
    if len(left) != len(base) or len(right) != len(candidate) or left.keys() != right.keys():
        raise ValueError("record keys differ or are duplicated")
    out = []
    for key in sorted(left):
        b, c = left[key], right[key]
        for field in ("direction", "family", "source_sha256", "text_reference",
                      "prompt_ids", "budget", "screen"):
            if b[field] != c[field]:
                raise ValueError("unaligned record field: " + field)
        out.append((b, c))
    return out


def statistics(pairs):
    return [(p01_scores.segment_statistics(b["text"], b["text_reference"]),
             p01_scores.segment_statistics(c["text"], c["text_reference"])) for b, c in pairs]


def corpus_delta(stats):
    return (p01_scores.corpus_chrfpp([c for _, c in stats])
            - p01_scores.corpus_chrfpp([b for b, _ in stats]))


def summarize(pairs, stats):
    if not pairs:
        return {"rows": 0}
    deltas = [c["chrfpp"] - b["chrfpp"] for b, c in pairs]
    return {
        "rows": len(pairs),
        "sentence_delta": sum(deltas) / len(deltas),
        "corpus_delta": corpus_delta(stats),
        "improved": sum(d > 0 for d in deltas),
        "worsened": sum(d < 0 for d in deltas),
        "tied": sum(d == 0 for d in deltas),
        "reference_chars": sum(len(b["text_reference"]) for b, _ in pairs),
        "base_chars": sum(len(b["text"]) for b, _ in pairs),
        "candidate_chars": sum(len(c["text"]) for _, c in pairs),
        "base_budget_hits": sum(b["finish"] == "budget" for b, _ in pairs),
        "candidate_budget_hits": sum(c["finish"] == "budget" for _, c in pairs),
        "base_digit_flags": sum(bool(b["digit_multiset_diff"]) for b, _ in pairs),
        "candidate_digit_flags": sum(bool(c["digit_multiset_diff"]) for _, c in pairs),
    }


def analyze(pairs):
    out = {}
    for direction in sorted({b["direction"] for b, _ in pairs}):
        own = [(b, c) for b, c in pairs if b["direction"] == direction]
        stats = statistics(own)
        total = summarize(own, stats)
        # Equal-count bins ordered by reference length and key. Diagnostic only.
        order = sorted(range(len(own)), key=lambda i: (len(own[i][0]["text_reference"]), own[i][0]["key"]))
        bins = []
        for k in range(4):
            ix = order[k * len(order) // 4:(k + 1) * len(order) // 4]
            bins.append(summarize([own[i] for i in ix], [stats[i] for i in ix]))
        total["length_quartiles"] = bins
        if len(own) > 1:
            full = total["corpus_delta"]
            effects = [(full - corpus_delta(stats[:i] + stats[i + 1:]), i) for i in range(len(own))]
            total["most_negative_leave_one_out_influence"] = min(x[0] for x in effects)
            total["most_positive_leave_one_out_influence"] = max(x[0] for x in effects)
            worst = sorted(effects)[:min(5, len(own) - 1)]
            omit = {i for _, i in worst}
            total["corpus_delta_without_five_most_negative_influences"] = corpus_delta(
                [s for i, s in enumerate(stats) if i not in omit])
        out[direction] = total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidate", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base, base_hash = load(args.base)
    report = {"schema": "r39-r2-paired-audit-v1", "base_sha256": base_hash,
              "scope": "development-only; diagnostics do not alter the frozen gate", "candidates": {}}
    for item in args.candidate:
        name, path = item.split("=", 1)
        if not name or name in report["candidates"]:
            raise ValueError("duplicate or empty candidate name")
        rows, digest = load(path)
        report["candidates"][name] = {"sha256": digest, "directions": analyze(pair(base, rows))}
    with open(args.out, "x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
