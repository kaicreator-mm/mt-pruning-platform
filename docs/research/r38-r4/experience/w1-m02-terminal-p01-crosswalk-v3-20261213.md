# R38-R4 W1 — M02 terminal and P01 cross-level V3 (2026-12-13)

## Actual M02 result and local handoff
Readback job job_01M9Q5C4TJ00V0G6AFHHY2CAG7 EXIT0, 07:37:49 UTC. M02 terminal rc0, 36/36 updates, 8/8 generation requests, result SHA256 8d2da9940026cf747984b3b6b2a9444bddecf25aea02214112519ea02ca24cdd matches actual file. Lease released 07:27:07Z, wall 3722910 ms, tree_terminated true. L01 active with BASE probe NLL .09179709538894414/accuracy .9741602067183462 and one raw generation text, no scored generation or training updates yet. Different probe panel: do not compare L01 baseline NLL directly to M02. GPU 11391 MiB used, 4754 MiB free, 35% utilization. R01/T01 waiting; preserve local serial order, no new launch.

| Arm | Fit-only probe NLL | Token accuracy | my-zh chrF++ | zh-my chrF++ |
|---|---:|---:|---:|---:|
| BASE | .9270451344049777 | .8083067092651757 | 32.60097226176857 | 23.00837712086708 |
| UNIGRAM | .9231235842449597 | .805111821086262 | 32.60097226176857 | 23.00837712086708 |
| NGRAM | .923659249426077 | .8115015974440895 | 32.60097226176857 | 23.289924590594527 |
| HIERARCHICAL | .9237954960273097 | .805111821086262 | 32.60097226176857 | 23.74490114836028 |

All 8 generations EOS, uncapped. All four my-zh hypotheses identical and digit multiset flagged; BASE/UNIGRAM zh-my hashes identical. Hierarchical zh-my changed hypothesis SHA256 18ef5ed61af36da7fb998df985c7df44ae09689fe0000959ad4e4a57513e5ba6, 141 tokens vs BASE137 and NGRAM144, elapsed 644.9200559s, chrF++ delta +.73652402749320 over BASE and +.45497655776575 over NGRAM. Higher score only on one fit-only sample; no semantic or general quality conclusion. Hierarchical probe NLL and accuracy do not dominate Unigram/Ngram, respectively. Do not increase budget or promote based on this panel alone. Preserve four-arm matched results and await source-grounded review, independent-role qualification and broader paired evidence. Formal M02 closure not asserted.

## P01 V3 actual work
New 90 priority entities in Sagaing and Magway (52 township /38 city_town), disjoint from V1 93 and V2 106; cumulative 289/950, remaining 661. Source pinned Open Admin Data commit 1f962897a457070e8638bfbcc1217bd725bed8b1, all-township.json blob 02a4eee45191c94550ddc845fdeb86bb658a493e. Exact 74 selected rows, source projection FNV-1a UTF16 03ae2f1c and SHA256 c5745374d5c2773348f2fdf6499cded326472820943b6c4abd968264ccf577a3. Source publisher CC-BY-4.0; upstream lineage/rights and independence unestablished. Township unique context matches 48, field difference 2, missing prefix 2; 13 multiple-prefix cases. City/town 34 code/context matches with level conflict, 2 field differences with level conflict, 2 absent. No entity merges or category corrections. Original V3, V1/V2 archive identities checked; two local runs byte-identical report and rows, six checksums passed. Official MIMU/Chinese verification 0, training admission 0, split assignment 0. Raw source and row delta private Drive archive id 1yT8FjkVxmwklW49Z7f6pTU5GGiYcIlge size15133 SHA256 04c442f83ef77d236da1fb9285bcfad67d3d1fc4a84c284a3a662f4628b30022. Five files uploaded and verified, public GitHub exact code, aggregate, source and checksum blobs verified only. Public raw download endpoint inaccessible; actual source obtained via exact GitHub connector and verified projection, not assumed official.

## Experience
- Select mechanisms by decoded translation, directional metrics and actual semantic errors together. Lower NLL does not guarantee decoded change; hierarchical has higher one-sample chrF++ but weaker probe accuracy than NGRAM. Keep negative and positive evidence together. Shared my-zh digit flag is an appropriate target for later lawful error analysis, not an automatic severe error finding.
- Serial queue handoff confirmed in actual execution; lease released before next task. CPU crosswalk independent; avoid new GPU tasks while existing W1 executes.
- Cross-level matching uses prefix only as candidate retrieval and exact code/name/region/district as corroboration; 13 multiple-prefix cases illustrate why context and type cannot be dropped. Maintain original entity IDs and unresolved status; no source rights inferred from corroboration.
- Prior review and source/protected/data gates remain; no formal DAG closure or new teacher/data authority.
