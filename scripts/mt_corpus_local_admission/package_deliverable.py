"""Package step: experience files (skill learning process), tools README, compact approval summary, SHA256SUMS.

Usage: python -I package_deliverable.py --out OUT_DIR
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

RUN = "mt_corpus_existing_data_local_admission_v1"
EV = "MT-Corpus/admission/MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    O = Path(a.out)
    m = json.loads((O / "manifest.json").read_text(encoding="utf-8"))
    c = m["counts"]
    exp = [
        {"id": "EXP-LOCAL-ADM-001", "run_id": RUN, "input_version": "MT_CORPUS_EXISTING_DATA_ADMISSION_V1", "direction": "zh-en-my", "category": "independent_verification_of_producer_claims",
         "evidence_ref": EV + "/evidence_l01_delivery_verification.json", "action": "Re-derived every integrity check (byte hash, gzip/JSONL, id uniqueness, set exclusion, family consistency, upstream text identity) instead of accepting the producer's completion claim.",
         "result": "improved", "limitations": "repair/quarantine rows arrive hash-only; two SHA256SUMS versions disagree on manifest.json", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-002", "run_id": RUN, "input_version": "all_7_parallel_datasets_33416", "direction": "zh-en-my", "category": "near_duplicate_prefix_splice",
         "evidence_ref": EV + "/dedup_report.json", "action": "Independent char-4-gram Jaccard>=0.75 over unique normalized texts found in-dataset splice variants (relationship, ecommerce, general) that the producer reported as zero; clique dedup keeps the shortest base sentence.",
         "result": "improved", "limitations": "bottom-k sketches; pairs below 0.75 (including minimal-contrast pairs) are kept by design", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-003", "run_id": RUN, "input_version": "all_ready_33364", "direction": "zh-en-my", "category": "train_dev_test_family_isolation_by_fingerprint",
         "evidence_ref": EV + "/isolation_report.json", "action": "Fingerprinted 243 sealed Drive Dev/Test files and the V100 dev/probe/panel files without emitting protected text; excluded every overlapping semantic family.",
         "result": "improved", "limitations": "near-dup threshold 0.75; paraphrase-level leakage below the threshold is not excluded", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-004", "run_id": RUN, "input_version": "v100_fit_pools", "direction": "zh-my", "category": "historical_training_exposure_tracking",
         "evidence_ref": EV + "/training_exposure_registry.jsonl.gz", "action": "Bound each historical fit pool to its COMPLETE receipts by token-file sha256, decoded token-only pools with the real tokenizer and matched candidates at text and token level.",
         "result": "improved", "limitations": "R29-R38 runs without receipt-bound fit hashes were covered only through their text artifacts", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-005", "run_id": RUN, "input_version": "mobile_v1_0_2_and_hard_v2", "direction": "zh-my", "category": "bilingual_admission_without_english_backfill",
         "evidence_ref": EV + "/approval.json", "action": "Admitted verified bilingual records for zh-my/my-zh only; bilingual rows never enter trilingual pools or directions.",
         "result": "improved", "limitations": "English backfill remains open for 7B trilingual recipes", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-006", "run_id": RUN, "input_version": "all_trilingual_21392", "direction": "zh-en-my", "category": "per_model_direction_token_limits",
         "evidence_ref": EV + "/tokenizer_report.json", "action": "Measured real 1.8B/7B tokenizers on every direction; dropped over-limit directions per model instead of dropping whole records.",
         "result": "improved", "limitations": "Burmese-target directions lose ~10-20% of rows to the 1024 limit", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-007", "run_id": RUN, "input_version": "repair_queue_40", "direction": "zh-my", "category": "minimal_targeted_repair",
         "evidence_ref": EV + "/repair_ledger.jsonl", "action": "Reviewed all 40 rows; 27 repaired (12 pronoun unification, 9 upstream revised expressions verified, 6 upstream V2 patch targets adopted), 13 accepted unchanged, none lowered in standard.",
         "result": "improved", "limitations": "model-assisted review, no native-speaker confirmation", "rule_version": "1.1.0", "merge_status": "pending"},
    ]
    reg = [
        {"id": "REG-LOCAL-ADM-001", "category": "near_duplicate_prefix_splice", "input": "A: 正好想起一件事，你好呀… / B: 其实我刚想到，你好呀… (same family)", "expected": "one clique, one keeper; not counted as two samples"},
        {"id": "REG-LOCAL-ADM-002", "category": "dev_overlap_family", "input": "record in family F matches a dev shard by normalized exact hash", "expected": "all records of family F excluded from every training pool"},
        {"id": "REG-LOCAL-ADM-003", "category": "bilingual_not_trilingual", "input": "zh/my record without en", "expected": "exported for zh-my and my-zh only; never for en-* directions or 7B trilingual pools"},
        {"id": "REG-LOCAL-ADM-004", "category": "number_spelling_is_not_error", "input": "六点半 -> ၆ နာရီခွဲ; 120万缅币 -> ၁၂ သိန်း", "expected": "not a numeric mismatch; only alnum model codes must be preserved verbatim"},
        {"id": "REG-LOCAL-ADM-005", "category": "bracket_convention", "input": "【细节核对】 -> [အသေးစိတ်စစ်ဆေးချက်]", "expected": "not a placeholder mismatch"},
        {"id": "REG-LOCAL-ADM-006", "category": "unicode_myanmar", "input": "မင်္ဂလာ (U+1039), ကျ (U+103B), ဖြ (U+103C), asat before visarga", "expected": "valid Unicode Burmese; only asat directly followed by a vowel sign or medial is a Zawgyi suspect"},
        {"id": "REG-LOCAL-ADM-007", "category": "screening_is_not_evaluation", "input": "candidate near-dup in catalog screen-v1/review_queue.jsonl", "expected": "not a Dev/Test overlap; a screening batch is an admission artifact"},
    ]
    (O / "experience").mkdir(exist_ok=True)
    for name, rows in (("experience.jsonl", exp), ("regression.jsonl", reg)):
        (O / "experience" / f"{RUN}.{name}").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (O / "experience" / f"{RUN}.proposals.md").write_text(f"""# Skill Revision Proposals — mt-multilingual-corpus (from {RUN})

## 1. Independent re-verification is mandatory
A producer's `READY_FOR_LOCAL_VERIFICATION` counts are not evidence. The receiving side re-derives hashes, set algebra, family consistency and upstream text identity, and records every disagreement.

## 2. Near-duplicate check must run inside datasets
Cross-dataset zero does not mean zero. Prefix/suffix splice variants inside one dataset sit at Jaccard 0.75-0.95 and inflate volume; dedup on unique normalized texts with bottom-k sketches, keep the shortest base sentence.

## 3. Exposure registry by receipt-bound pools
Label candidates NEW / SEEN / NEAR_SEEN / UNKNOWN against fit pools that are bound to COMPLETE run receipts by token-file hash. Token-only pools must be decoded with the real tokenizer before matching. "Present in a prepared dataset" is UNKNOWN, not SEEN.

## 4. Isolation is family-level and text-free
Fingerprint sealed sets inside the comparison process only; emit ids, never text. Any hit excludes the whole family. Check what a hit file actually is: screening batches and review queues are not evaluation sets.

## 5. Bilingual admission and per-direction limits
Admit bilingual zh/my records for two directions without waiting for English backfill; never export them as trilingual. Measure both tokenizers and drop over-limit directions per model rather than whole records.

## 6. Repair ledger discipline
Keep old/new text and hashes; prefer an upstream revised expression over new writing; accept rows that were only flagged, without inventing changes.

Applicable to all zh-en-X corpora. False-positive boundaries: spelled-out numbers, bracket conventions and standard Unicode Burmese sequences are not errors.
""", encoding="utf-8")
    appr = json.loads((O / "approval.json").read_text(encoding="utf-8"))
    summary = {k: appr[k] for k in appr if k != "pairs"}
    summary["pairs_note"] = f"full per-direction whitelist ({appr['pair_count']} pairs) is in approval.json on Drive"
    (O / "approval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (O / "tools" / "README.md").write_text(f"""# Tools — {m['label']}

Stdlib Python 3.10+ except the two tokenizer steps (transformers/tokenizers, repo pins). Run from any directory with `-I`; nothing is hand-edited.

| Step | Script | Produces |
|---|---|---|
| L01 | `l01_verify_delivery.py --download DIR --report l01_report.json` | byte/parse/schema/set/family verification |
| L02/L03 (V100 side, read-only, nice) | `lan_inventory.py` -> `lan_match.py CAND inventory.tsv OUT TOKENIZER [idonly]`, `lan_evidence*.py` | id-only match lists, receipt-bound fit pools |
| export | `export_candidates_for_lan.py` | candidate file for the V100 matcher |
| L03 (sealed sets) | `l03_isolate.py --candidates CAND --protected DIRS --out isolation_report.json` | fingerprint overlaps without protected text |
| L04 | near pairs come from `common.candidate_pairs` (see l01 for the pattern) | cliques |
| L05 | `l05_quality_rules.py --candidates CAND --out-dir DIR` | rules + reproducible stratified sample |
| L06 | `l06_tokenizer.py --candidates CAND --tok18 DIR --tok7b DIR --repo ROOT --out …` | token limits per model/direction |
| L07-L09 | `build_deliverable.py --base BASE --out OUT --tools DIR` | admission matrix, pools, reports, manifest, SHA256SUMS |
| package | `package_deliverable.py --out OUT` | experience files, approval summary |

Result of this run: {c['admitted_unique_records']:,} admitted of {c['total_candidates'] + c['quarantined_upstream']:,}; status {c['admission_status']}.
""", encoding="utf-8")
    files = sorted(p for p in O.rglob("*") if p.is_file() and p.name != "SHA256SUMS.sha256")
    (O / "SHA256SUMS.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(O).as_posix()}\n" for p in files), encoding="utf-8")
    print("packaged", len(files), "files")


if __name__ == "__main__":
    main()
