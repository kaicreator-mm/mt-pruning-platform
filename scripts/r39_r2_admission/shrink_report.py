"""Paired, family-bootstrap analysis of the single fixed shrink experiment."""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fresh_dev_eval as dev  # noqa: E402
import paired_audit as audit  # noqa: E402

CACHE = Path.home() / ".cache/mt-pruning"


def interval(values):
    values.sort()
    return [values[int(len(values) * 0.025)], values[int(len(values) * 0.975) - 1]]


def bootstrap(pairs, stats, repeats=1000):
    grouped = collections.defaultdict(list)
    for (base, candidate), stat in zip(pairs, stats):
        grouped[base["family"]].append((candidate["chrfpp"] - base["chrfpp"], stat))
    groups = []
    for rows in grouped.values():
        groups.append((len(rows), sum(x for x, _ in rows),
                       [sum(col) for col in zip(*(s[0] for _, s in rows))],
                       [sum(col) for col in zip(*(s[1] for _, s in rows))]))
    if len(groups) < 2:
        return None
    rng = random.Random(42)
    sentence, corpus = [], []
    for _ in range(repeats):
        sampled = [rng.choice(groups) for _ in groups]
        sentence.append(sum(g[1] for g in sampled) / sum(g[0] for g in sampled))
        b = [sum(col) for col in zip(*(g[2] for g in sampled))]
        c = [sum(col) for col in zip(*(g[3] for g in sampled))]
        corpus.append(audit.p01_scores.corpus_chrfpp([c]) - audit.p01_scores.corpus_chrfpp([b]))
    return {"families": len(groups), "repeats": repeats, "sentence_95": interval(sentence),
            "corpus_95": interval(corpus)}


def compare(base_path, candidate_path):
    base, b_hash = audit.load(base_path)
    candidate, c_hash = audit.load(candidate_path)
    pairs = audit.pair(base, candidate)
    out = {"base_sha256": b_hash, "candidate_sha256": c_hash, "directions": {}}
    for direction in ("my-zh", "zh-my"):
        selected = [(b, c) for b, c in pairs if b["direction"] == direction]
        stats = audit.statistics(selected)
        out["directions"][direction] = dict(audit.summarize(selected, stats),
                                           family_bootstrap=bootstrap(selected, stats))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", type=Path, required=True)
    args = ap.parse_args()
    run = args.directory
    fresh = CACHE / "r39-r2-fresh-dev-eval-v1"
    historical_base = CACHE / "r39-r1-p01-hf18-fp16-vv1/records.json"
    historical_bidir = CACHE / "r39-r2-bidirectional-sentence-v1/eval-reviewed_augmented/records.json"
    fresh_half = run / "half/records.json"
    hist_half = run / "historical-half/records.json"
    fresh_receipt = json.loads((run / "half/receipt.json").read_text())
    hist_receipt = json.loads((run / "historical-half/worker_receipt.json").read_text())
    if dev.sha(fresh_half) != fresh_receipt["records_sha256"]:
        raise ValueError("fresh output identity mismatch")
    if dev.sha(hist_half) != hist_receipt["records"]["sha256"]:
        raise ValueError("historical output identity mismatch")
    result = {"schema": "r39-r2-bidir-half-analysis-v1",
              "scope": "exploratory; repeated development panels; no semantic qualification",
              "registration_sha256": dev.sha(run / "registration.json"),
              "fresh_vs_base": compare(fresh / "base/records.json", fresh_half),
              "fresh_vs_bidir": compare(fresh / "bidir/records.json", fresh_half),
              "historical_vs_base": compare(historical_base, hist_half),
              "historical_vs_bidir": compare(historical_bidir, hist_half)}
    dev.write_new(run / "paired-analysis.json", result)


if __name__ == "__main__":
    main()
