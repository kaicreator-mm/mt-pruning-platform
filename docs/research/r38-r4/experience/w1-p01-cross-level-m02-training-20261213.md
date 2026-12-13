# R38-R4 W1/P01 — township/city cross-level diagnosis and M02 training completion (2026-12-13)

## Actual V100 observations

Readback job job_01M9Q40KFM003X030W19V0KS6G at 07:14:01 UTC established NGRAM both actual generations and hierarchical 10/12 updates. Latest readback job job_01M9Q48KSC00HSJ0V8C0MSFNFQ EXIT0 at 07:18:25 UTC: M02 controller and all three successor controllers active, GPU 11517 MiB used / 4628 MiB free / 33% utilization. M02 36/36 updates (UNIGRAM, NGRAM, HIERARCHICAL each 12), six scored generation results and one additional hierarchical raw text; hierarchical paired scores pending, worker not terminal. Total completed training 36/84 maximum scheduled steps. Keep local serial M02 -> L01 -> R01 -> T01 unchanged; no new GPU submission.

Exact four fit-only probe rows:
| Arm | NLL | Token accuracy |
|---|---:|---:|
| BASE/off | .9270451344049777 | .8083067092651757 |
| UNIGRAM | .9231235842449597 | .805111821086262 |
| NGRAM | .923659249426077 | .8115015974440895 |
| HIERARCHICAL | .9237954960273097 | .805111821086262 |

NGRAM shuffled NLL .9276844846745269; hierarchical shuffled .9263632245623646. Hierarchical did not surpass Unigram's probe NLL and ties its accuracy; no claim of best mechanism. Actual NGRAM my-zh hypothesis identical to BASE SHA256 48927848e9913fcbc30c5df62a61eb8b235b104ed0d6e6ce8e9dbad51a35d4c3, chrF++ 32.600972, 13 tokens, EOS, digit flag. zh-my BASE chrF++ 23.00837712086708 -> NGRAM 23.289924590594527 (+.281547469727447), hypothesis changed to SHA256 7b7a9912f6bf8119791531ff2c21c0d5e0d711b23be0cd730d061c24c1313b9a, 137 ->144 tokens, EOS no truncation, digit flag false. NGRAM generation seconds 61.907/656.415. One paired score increase is not evidence of general semantic gain; source-grounded review remains pending. Do not promote or expand solely on this observation.

## P01 new actual cross-level diagnostic

Pinned secondary source Open Admin Data Myanmar Administrative Divisions, commit 1f962897a457070e8638bfbcc1217bd725bed8b1; data/all-township.json blob 02a4eee45191c94550ddc845fdeb86bb658a493e, 491 published records. Selected exact 83 Yangon/Mandalay rows (49/34), source-order projection verified by connector-derived FNV 34b1ddfc and SHA256 ce20b024f8bf50c6c9db7665d610e51b86ddde0cb533818e5b3a40bc30c6882e. Publisher CC-BY-4.0 declaration; upstream lineage/rights/source independence remain unestablished.

New 106/950 V3 priority entities, disjoint from previous 93: 75 township and 31 city/town. For township: 68 unique contextual prefix matches with level unconfirmed, 5 prefix field differences, 2 missing prefixes; eight prefixes have multiple secondary rows. For city/town: 29 exact code/context matches with declared level conflict, 2 absent codes. All selected secondary records have 12-character IDs, but source declares level 3 as township; overlap with V3 city/town IDs is a specific cross-level ambiguity. Do not remove suffix digits and claim identity. Cumulative 199/950 secondary review; remaining 751. Official MIMU row verification 0, Chinese verification 0, training admission 0, no split assignment. No change to original datasets, source identity or rights flags.

Two local executions produced byte-identical row delta and report; six SHA256 checks pass. Private Drive full archive id 1tMiohYjaef1PYAv_iv-dUxk3r-0VAYFl, 16208 bytes, SHA256 677875ef440a5124ca1b3f9c4cdd77275971cca5d5d318e0ddc27e9efe47c917. Five files verified by Drive metadata. Public GitHub exact code, aggregate, attribution and checksum blobs verified, no restricted row payload. Source URL and extraction rule in ../p01/secondary-town-crosswalk-source-v2.json.

## Reusable experience

- Differentiate actual changed decoding from small teacher-forced NLL differences. Paired output hashes and EOS/cap evidence establish what changed, not semantic correctness. Keep matched controls and direction-specific review.
- Cross-level POI crosswalk must preserve the original identifiers, declared categories and parent contexts. A prefix can generate candidate links, never an entity merge. Ambiguous town-versus-township data is useful to train an abstention policy only after a separately qualified lawful scope; it is not automatic admission.
- Concurrent CPU data work does not need GPU; keep the existing bounded queue and do not repeat successful training steps. The real GPU terminal and hierarchical generation still need readback; P01 official verification and teacher/final authority remain pending.
- No formal Task DAG closure or additional teacher/data/protected use. Retain negative outcomes and all exact receipts.
