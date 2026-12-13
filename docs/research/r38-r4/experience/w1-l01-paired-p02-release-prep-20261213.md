# W1 L01 paired evidence and P02 release prerequisite — 2026-12-13

## Actual GPU readback
Gateway job job_01M9Q81HTS00VG1RJT2311W1B9, EXIT0, 08:24:27Z. GPU 11481 MiB used, 4664 MiB free, 33% utilization. M02 controller inactive rc0, L01 active, R01/T01 controllers active waiting; queue M02 -> L01 -> R01 -> T01 unchanged. PAR_STATE and LOOP_STATE each 12 updates, cumulative W1 60/84 maximum planned updates. LOOP_STATE generation not yet scored; do not claim terminal. No new GPU submission.

Actual paired L01 generated samples (one per direction; not independent quality qualification):
- BASE my-zh 52.948498, zh-my 31.787517.
- SHARED my-zh 44.395757 (-8.552741), zh-my 31.986471 (+0.198954).
- PAR_STATE my-zh 52.948498 (same hypothesis hash), zh-my 31.327710 (-0.459808). All six outputs EOS, uncapped, digit flag false.
- PAR_STATE fit NLL 0.091797095 -> 0.091659820, token accuracy unchanged. Lower fit loss did not improve paired generation. PAR_STATE generation seconds 116.777/892.815 vs BASE 107.374/804.703. Compare within matched direction only; sample sizes prohibit generalization.
- M02 historical hierarchical zh-my +0.736524 chrF++ vs BASE; my-zh unchanged; retain as hypothesis, not quality promotion.

## Actual P02 CPU preparation
Added scripts/r38_r4/p02/release_builder.py and tests/r38_r4/p02/test_release_builder.py at storage commits 5247e381e062ab9ac9392a0e6719f1b6705acc0e and 749d98f557c1f264a1a6193f357df1aa41c179e4. Gateway job job_01M9Q833KQ007XK3GG1KARRQ2M EXIT0, 29/29 synthetic tests (18 inherited + 11 new).
SHA256 source 8e117d87b7218011a593d114eb8c8b748f317b3cf160ffda5d23fc8fce5aa05b; tests 44ae406db019fc31f768093c3bc49b399fa01f62562ca1f674618e3f879e62f3.
Builder checks historical and current group/role assignment consistency, exact admitted row receipts even for other roles, duplicate identity, unresolved candidate alias quarantine; returns role-specific index and proposed ledger without mutating inputs. Historical map is a trusted input, not authentication; entity pairs must be supplied as tuples per contract. No real release ledger or actual POI admission executed; actual index count remains zero. External independent receipts and complete historical group inventory still needed.

## Data analysis and experience
P01 495/950 full secondary reviews (52.11%), 144/950 additional structural preflights (not counted as bilingual reviews), 311 remaining other categories. Split-region aggregate mapping does not establish entity identity. No formal qualification or training admission. Prior 144 preflight has 86 unique structural links, 21 multi, 17 unconfirmed, 20 absent. Prioritize unique links for bilingual comparison; ambiguity/absent require official source rather than guessing. Do not generate receipts from structural links.
1. Match translation generation before expanding any training; reduced NLL can coexist with worse translation.
2. Run release isolation tests on CPU while GPU queue proceeds; never add a GPU job for data plumbing.
3. Keep admission and lookup separate; quarantine unresolved aliases across candidate sets; history is external evidence, not self-issued qualification.
4. Record terminal results only after local controller releases; GitHub storage only. No formal DAG closures or new resource/data/teacher authorizations.
