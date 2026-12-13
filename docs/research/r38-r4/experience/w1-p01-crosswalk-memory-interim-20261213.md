# R38-R4 W1/P01 — interim memory results and secondary source crosswalk (2026-12-13)

## Actual V100 evidence

At 07:07:37 UTC, readback job job_01M9Q3MVVX00YAFTP4NJZKKCQ4 EXIT0 verified the M02 controller active, 11517 MiB used, 4628 MiB free, 34% utilization. BASE and UNIGRAM both COMPLETE. UNIGRAM 12/12 steps, NGRAM 12/12 steps (generation pending); hierarchical training not started. All four controllers active; L01/R01/T01 remain sequential waiters, no duplicate launch. Total completed optimizer updates 24/84 maximum scheduled.

On the four fit-only probes:
- BASE/off NLL 0.9270451344, token accuracy 0.8083067093.
- UNIGRAM after NLL 0.9231235842, accuracy 0.8051118211; shuffled NLL 0.9294438423.
- NGRAM after NLL 0.9236592494, accuracy 0.8115015974; shuffled NLL 0.9276844847.
- Both actual UNIGRAM hypotheses have exactly the same SHA256 as their corresponding BASE hypotheses, not merely equal scores. my-zh chrF++ 32.600972, 13 tokens; zh-my 23.008377, 137 tokens. Both EOS, uncapped, digit flag only my-zh. No independent semantic adjudication or quality promotion.
- NGRAM generation not yet scored; no inference of superiority from teacher-forced probes.

## P01 actual data work

Crosswalk V3 priority subset against Open Admin Data Myanmar Administrative Divisions, pinned commit 1f962897a457070e8638bfbcc1217bd725bed8b1, 15 region and 77 district records; external source blobs recorded in secondary-crosswalk-source-v1.json. Publisher declares CC-BY-4.0, but upstream lineage, rights and source independence are not established. The exact 92-row projection was checked against connector-derived FNV, and V3 archive SHA256 verified.

93/950 priority entities processed: 20 region/state and 73 districts. 72 exact code, English/Burmese names under stated normalization and parent-code matches; 14 same-code differences (2 split-versus-aggregate region names and 12 same-bilingual-name parent-code differences); 7 absent codes (5 region, 2 district). Other 857 priority records unchanged. Preserve distinct Bago/Shan partition and aggregate concepts; same codes or names alone cannot establish equivalence. No automatic Chinese label correction or merge. Official MIMU row verification 0, Chinese verification 0, independent bilingual verification 0, training admission 0, no split assignment.

Reproducibility: two identical local runs; all six manifest files passed SHA256 check. Full delta and source extract private Drive archive https://drive.google.com/file/d/1VoGba76zMjxSNCQL2hzEJ1GamU5LD6b4/view?usp=drivesdk bytes 14246 SHA256 fa1cac1e1027a59b76990fb2da2ab37f380b57ee7a354f95d82a53a77531b36f. Five uploaded files verified by Drive ID/size readback. Public GitHub stores exact reproducible code, aggregate report, provenance and checksums only; no restricted raw rows. File blobs verified after commit.

## New reusable experience

1. Loss/accuracy effects and decoded translation changes are distinct. Exact hypothesis hashes are inexpensive paired evidence; equal chrF++ alone does not prove identical text. Neither two fit-only generations nor the NGRAM small probe establish general quality.
2. Build entity crosswalks at the correct administrative level using code, bilingual name and parent jointly; explicitly retain version/aggregation conflict. A secondary dataset that may share source lineage is corroboration, not independent confirmation. Record exact source version, attribution, input identity, comparison rules and unresolved flags before qualification.
3. CPU data research can progress while GPU queue runs; do not occupy GPU for crosswalks. Existing lawful fit pool is limited; POI remains candidate-only until verified source/rights/semantic evidence. No new teacher calls or protected data use.
4. Keep M02 -> L01 -> R01 -> T01 local order unchanged. Current queue needs no repeated submissions; inspect terminal evidence before deciding later experiments.

No formal Task DAG closure. P01 not complete; official MIMU and Chinese provenance still need verification, P02/P03 actual use remains gated.
