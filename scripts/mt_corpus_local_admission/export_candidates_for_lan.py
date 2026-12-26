"""Export READY candidates (id, family, dataset, pool, direction, texts) for the LAN200 read-only matcher.

The delivery carries text only for READY rows (repair/quarantine rows are hash-only), so only READY is exported.

Usage: python -I export_candidates_for_lan.py --download DIR --out candidates_for_lan.jsonl.gz
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import iter_jsonl, write_jsonl_gz

PARTS = ["ready_for_local_admission.part01.jsonl.gz", "ready_for_local_admission.part02.jsonl.gz",
         "ready_for_local_admission.part03.jsonl.gz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for f in PARTS:
        for _, o in iter_jsonl(Path(a.download) / f):
            rows.append({"id": o["semantic_id"], "pool": o["pool"], "ds": o["source_dataset"], "fam": o["semantic_family_id"],
                         "dir": o["direction"], "zh": o["zh"], "my": o["my"], "en": o["en"]})
    write_jsonl_gz(a.out, rows)
    print("exported", len(rows))


if __name__ == "__main__":
    main()
