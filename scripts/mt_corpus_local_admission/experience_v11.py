"""Experience files for the V1.1 focused delta (skill learning process of mt-multilingual-corpus).

Usage: python -I experience_v11.py --out OUT_DIR/experience
"""
import argparse
import json
from pathlib import Path

RUN = "mt_corpus_local_admission_v1_1_focused_delta"
EV = "MT-Corpus/admission/MT_CORPUS_LOCAL_ADMISSION_V1_1_FOCUSED_DELTA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    O = Path(ap.parse_args().out)
    O.mkdir(parents=True, exist_ok=True)
    exp = [
        {"id": "EXP-LOCAL-ADM-011", "run_id": RUN, "input_version": "MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1", "direction": "zh-en-my", "category": "single_matrix_reporting",
         "evidence_ref": EV + "/counts_reconciliation.json", "action": "Recomputed every summary from the admission matrix with one function and published raw hits, overlapping hits and final mutually exclusive status next to the V1 numbers.",
         "result": "improved", "limitations": "the matrix itself is inherited from V1 except for 112 decided records", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-012", "run_id": RUN, "input_version": "v1_pools", "direction": "zh-my", "category": "consumer_loader_contract",
         "evidence_ref": EV + "/actual_loader_validation.json", "action": "Validated the pools with the real trainer code on CPU: plan.admitted needs plain fit.jsonl, six flags, sha256 and review_sha256; plan.extra adds a response < 512 token rule and only two directions.",
         "result": "improved", "limitations": "the 7B formal trainer has no admission contract, only a token-path check", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-013", "run_id": RUN, "input_version": "train_zhmy_1p8b", "direction": "zh-my", "category": "loader_negative_tests",
         "evidence_ref": EV + "/actual_loader_validation.json", "action": "Tampered pool copies (wrong fit hash, wrong review hash, false flag, missing key, unadmitted row, illegal direction, dev-panel family, dev source text) and required a refusal by the real code for each.",
         "result": "improved", "limitations": "refusals are the trainer's own ValueError/KeyError; harness faults must be told apart from refusals", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-014", "run_id": RUN, "input_version": "planned_sample_245", "direction": "zh-en-my", "category": "row_level_review_records",
         "evidence_ref": EV + "/quality_review_delta.jsonl", "action": "Re-read the whole planned stratified sample with per-row verdict files because the V1 count had no row records and only the clean stratum had been read.",
         "result": "improved", "limitations": "model-assisted review; minor omissions were recorded, not repaired", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-015", "run_id": RUN, "input_version": "template_clusters", "direction": "zh-my", "category": "template_cluster_repair",
         "evidence_ref": EV + "/repair_ledger.jsonl", "action": "Located the exact offending span of each severe finding across the corpus and adjudicated the whole cluster (24 + 9 + 1 records) instead of the sampled row only.",
         "result": "improved", "limitations": "one shared turn rated differently across host dialogues was left unchanged and recorded as minor", "rule_version": "1.1.0", "merge_status": "pending"},
        {"id": "EXP-LOCAL-ADM-016", "run_id": RUN, "input_version": "hard_v2_2000", "direction": "my-zh", "category": "source_chain_byte_verification",
         "evidence_ref": EV + "/source_provenance_report.json", "action": "Hashed the real hard_v2 source chain on the training host (12 audit shards + patch file) and matched all 2,000 records; corrected the registered source path.",
         "result": "improved", "limitations": "6 rows keep an upstream REVIEW_PENDING status", "rule_version": "1.1.0", "merge_status": "pending"},
    ]
    reg = [
        {"id": "REG-LOCAL-ADM-008", "category": "counts_raw_vs_final", "input": "980 duplicate-flagged rows, one of them also a dev overlap, plus 12 text-less upstream rows", "expected": "raw hits 992 reported separately from final 979; never mixed"},
        {"id": "REG-LOCAL-ADM-009", "category": "pool_without_review_sha256", "input": "admission.json lacking review_sha256", "expected": "real plan.admitted refuses (KeyError); the pool is not loadable"},
        {"id": "REG-LOCAL-ADM-010", "category": "response_token_rule", "input": "zh-my dialogue with a Burmese response of 512+ tokens", "expected": "within the 1024 total limit but rejected by the real loader; removed from the 1.8B whitelist"},
        {"id": "REG-LOCAL-ADM-011", "category": "unicode_myanmar_kya_syllable", "input": "ယောက်ျား (asat + medial ya + vowel)", "expected": "valid Unicode Burmese; not a Zawgyi suspect"},
        {"id": "REG-LOCAL-ADM-012", "category": "unit_spacing", "input": "12×8×15cm (zh/my) vs 12×8×15 cm (en)", "expected": "not a code mismatch"},
        {"id": "REG-LOCAL-ADM-013", "category": "joke_idiom", "input": "နောက်ပြီး ပြောလိုက်တာပါ", "expected": "misspelling of နောက်ပြေး; repaired in every record carrying the span"},
        {"id": "REG-LOCAL-ADM-014", "category": "review_without_row_records", "input": "a reviewed count and an id list but no verdicts", "expected": "not inheritable; re-read the sample"},
    ]
    for name, rows in (("experience.jsonl", exp), ("regression.jsonl", reg)):
        (O / f"{RUN}.{name}").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (O / f"{RUN}.proposals.md").write_text(f"""# Skill Revision Proposals — mt-multilingual-corpus (from {RUN})

## 1. One matrix, derived reports
Admission status lives in one matrix per record; manifests, inventories and receipts are computed from it. Publish raw hits, overlapping hits and final status separately (duplicates vs isolation vs text-less upstream rows).

## 2. The consumer's loader is part of the contract
Validate exported pools with the real consumer code on CPU. Pool layout: plain fit.jsonl + review.md + admission.json (six flags, sha256, review_sha256). Include the consumer's per-row rules (response token cap, accepted directions). Publish a consumer-shaped pool when the consumer accepts a subset; never widen the consumer silently.

## 3. Negative tests are mandatory
Wrong hashes, a false flag, a missing key, an unadmitted row, an illegal direction, a dev-panel family and a dev text must each be refused by the real code before a pool is called loadable.

## 4. Row-level review records
A review counts only if every row has a verdict record (verdict, issue type, language, note, quote, proposed fix, reviewer). Read every planned stratum. Model-assisted review is labelled as such.

## 5. Cluster extension
A severe sampled row triggers a search for its exact offending span across the corpus; the whole cluster is adjudicated. Minor omissions are recorded with a proposed fix and left to a native pass.

## 6. Minimal repair
Repair only objectively determined defects, anchored on the pair's declared source language; keep NFC normalization as the fix for canonical-order faults; leave unresolvable conflicts pending with the reason.

Applicable to all zh-en-X corpora.
""", encoding="utf-8", newline="\n")
    print("experience files written")


if __name__ == "__main__":
    main()
