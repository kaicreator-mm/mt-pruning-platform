#!/usr/bin/env python3
"""Verify the pinned R39 R2 v2.5 training handoff without opening calibration text."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path

EXPECTED_SHA256 = {
  "subset_5k.jsonl.gz": "bd76565973ed53e438f7b36d00ca6f5ec0d972373671527acad8c8e34d739ce7",
  "subset_10k.jsonl.gz": "4894cc0aadce9f86f5510bb9368760bd9d5cb6c43ce5d68b301161bb6e30d8bd",
  "subset_25k.jsonl.gz": "22a77c7cb2b87f777414629848e153cc38216181b52685411c8465c8fdcbcb93",
  "revision_ledger.jsonl": "da790439d6f058eae10513aff20fe5939bece04c2d5966cec1e66c226c94c979",
  "grouping_manifest.jsonl": "cf6a56c87b721c4cf4046ee46a7f8c23943e514991219c508d5955d4e44d07ed",
  "review_queue.jsonl": "5608dc7e7c2d28555953ee5cc4cc6aabd6417417cea1686981fd449274142eb9",
  "quarantine_part01.jsonl": "7bb3f47afd1ba8abb62e547460c61ffb31e03deff872bcd7e128e480014cefaa",
  "quarantine_part02.jsonl": "2884803cd6b66b0580837e45e23a2ae931dac328372ffa2c352006c648f962a6",
  "quarantine_part03.jsonl": "238dd43778a0093958ae90eebb3781c0081da2f5583d01aae051ee9d4044d5e0",
  "source_lineage_part01.jsonl": "215cd4b3ab1b813046219e61f3dae14aee56e9c9180cbe628bf3ebd2a894efec",
  "source_lineage_part02.jsonl": "9fbb1a1d652cdd6553e47ee5f81963533cd441a961b21fe76cbacd1543fb31ee",
  "source_lineage_part03.jsonl": "3380d0733fc52b7af2c04c9191ff2369a3746eeaf55373fb44322f7450045340",
  "source_lineage_part04.jsonl": "20b6685f9db53672a58b747c7ce91dd41a44d2a347db5f057ac96ee126e4f449",
  "source_lineage_part05.jsonl": "b4840ba10c6633dd5e32771f2250cf459da361f019ad2fb5cfef92a26d0c3a5e",
  "source_lineage_part06.jsonl": "093baa5f33a3ed746a96e4d1ef8bac49469306e09a4d0f37c4947999251ea684",
  "source_lineage_part07.jsonl": "d8a2c78ccf806d3929c06e0712ab3bb91cfafb7f99cbc4b7c9f813d731a3445f",
  "source_lineage_part08.jsonl": "4441be7e97a34639b2655fdb0d5a201b1669032b2cad357848528632f630040f",
  "source_lineage_part09.jsonl": "ba8b4e7f538314fc6e654f46ec36e17bdd79310a893b1df954e41d98d81449bf"
}

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

def verify(root):
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)

    for name, expected in EXPECTED_SHA256.items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected,
              "File checksum mismatch: " + name)

    def index(name, expected):
        records = rows(root / name)
        result = {r["id"]: r for r in records}
        check(len(records) == len(result) == expected, "Invalid IDs or count: " + name)
        return result

    five = index("subset_5k.jsonl.gz", 5000)
    ten = index("subset_10k.jsonl.gz", 10000)
    full = index("subset_25k.jsonl.gz", 25000)
    check(all(ten.get(i) == r for i, r in five.items()), "5K is not an identical subset of 10K")
    check(all(full.get(i) == r for i, r in ten.items()), "10K is not an identical subset of 25K")
    check(set(five) == {i for i, r in full.items() if r["subset_assignment"] == "5K"},
          "5K assignment mismatch")
    check(set(ten) == {i for i, r in full.items() if r["subset_assignment"] in ("5K", "10K")},
          "10K assignment mismatch")
    check(all(sha(r["source"]) == r["source_sha256"] and
              sha(r["target"]) == r["target_sha256"] for r in full.values()),
          "Training text checksum mismatch")
    check(all(r["external_accepted"] is False and r["training_admitted"] is False
              for r in full.values()), "Unexpected admission flag")

    groups = rows(root / "grouping_manifest.jsonl")
    membership, family_splits = {}, collections.defaultdict(set)
    group_ids = set()
    for g in groups:
        gid, tier = g["reconciled_group_id"], g["subset_assignment"]
        check(gid not in group_ids, "Duplicate group ID")
        group_ids.add(gid)
        check(g["member_count"] == len(g["member_ids"]), "Group count mismatch")
        for i in g["member_ids"]:
            check(i not in membership, "Duplicate group member ID")
            membership[i] = g
        for family in g["scenario_families"]:
            family_splits[family].add(tier)
    check(len(membership) == 29984, "Unexpected grouping membership count")
    check(all(len(splits) == 1 for splits in family_splits.values()), "Family crosses splits")
    check(all(i in membership and membership[i]["reconciled_group_id"] == r["reconciled_group_id"]
              and membership[i]["subset_assignment"] == r["subset_assignment"]
              and r["scenario_family_id"] in membership[i]["scenario_families"]
              for i, r in full.items()), "Training group mismatch")
    calibration = {i for i, g in membership.items()
                   if g["subset_assignment"] == "CALIBRATION_POOL_NON_25K"}
    check(len(calibration) == 4984 and not (calibration & full.keys()),
          "Calibration membership mismatch")

    parent, parent_quarantine = {}, {}
    for n in range(1, 10):
        for r in rows(root / f"source_lineage_part{n:02d}.jsonl"):
            dest = parent if r["disposition"] == "NORMALIZED_CANDIDATE" else parent_quarantine
            check(r["id"] not in dest, "Duplicate parent ID within disposition")
            dest[r["id"]] = r
    check(all(i in parent and r["source_sha256"] == parent[i]["source_sha256"]
              for i, r in full.items()), "Training source differs from parent")
    check(calibration <= parent.keys(), "Calibration IDs missing from parent metadata")
    check(not ({r["source_sha256"] for r in full.values()} &
               {parent[i]["source_sha256"] for i in calibration if i in parent}),
          "Training and calibration source hashes overlap")

    ledger = rows(root / "revision_ledger.jsonl")
    new = [r for r in ledger if r.get("ledger_origin_version") == "v2.5"]
    check(len(ledger) == 227 and len(new) == len({r["id"] for r in new}) == 38,
          "Unexpected ledger count")
    check(all(sha(r["old_target"]) == r["old_target_sha256"] and
              sha(r["new_target"]) == r["new_target_sha256"] and
              r["id"] in parent and r["old_target_sha256"] == parent[r["id"]]["target_sha256"]
              for r in new), "Revision ledger hash or parent mismatch")
    check(all(r["id"] in full or r["id"] in calibration for r in new),
          "New revision outside training and calibration")
    check(all(full[r["id"]]["target_sha256"] == r["new_target_sha256"]
              for r in new if r["id"] in full), "Revised training target mismatch")
    changed = {i for i, r in full.items()
               if i in parent and r["target_sha256"] != parent[i]["target_sha256"]}
    check(changed == {r["id"] for r in new if r["id"] in full},
          "Unregistered or missing training target changes")

    quarantine = {}
    for n in range(1, 4):
        for r in rows(root / f"quarantine_part{n:02d}.jsonl"):
            check(r["id"] not in quarantine, "Duplicate quarantine ID")
            quarantine[r["id"]] = r
    held = {r["id"] for r in rows(root / "review_queue.jsonl")}
    check(not (held & (full.keys() | membership.keys())), "Held ID in candidate pool")
    check(not ({r["source_sha256"] for r in full.values()} &
               {r["source_sha256"] for r in quarantine.values()}),
          "Quarantine source hash in training")
    return {
        "errors": errors,
        "training_rows": len(full),
        "calibration_ids": len(calibration),
        "new_revisions": len(new),
        "revised_training_rows": len(changed),
        "quarantine_ids_reused_in_training": len(full.keys() & quarantine.keys()),
        "parent_candidate_quarantine_id_overlap": len(parent.keys() & parent_quarantine.keys()),
        "held_ids": len(held),
        "scope": "Structural and hash checks; no independent semantic certification."
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the pinned files")
    result = verify(parser.parse_args().directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(bool(result["errors"]))
