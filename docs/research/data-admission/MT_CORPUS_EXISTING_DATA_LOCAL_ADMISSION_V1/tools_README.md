# Tools — MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1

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

Result of this run: 32,294 admitted of 33,416; status {'ADMITTED': 32294, 'QUARANTINED': 109, 'PENDING_VERIFICATION': 34, 'DUPLICATE_EXCLUDED': 979}.
