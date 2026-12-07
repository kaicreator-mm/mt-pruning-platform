# R34 wave07 — D03 actual historical Fusion native200 raw replay

D03 remains Gate-only native200 READY, no new GPU dispatch. At initial source-host job_01M97WKCJ700TF6X647E9EERD2 V100 12075MiB/32%; final job_01M97WQHCJ00WSTNG8JWG6F6GF 11599MiB/5%, another voxcpm Python compute process holds 11596MiB; no shared lease record. Do not preempt or infer idle from low utilization/absent lease. Frozen plan SHA256526c581b1f00b27c87e8ef7034a81715113abaf2c8ef45963853d44a80b2dbc4 unchanged, run root absent. No new inference, candidate, training or additional scope.

Actual read-only low-priority CPU replay job_01M97WPRCF00H8PZGK7JVNJZQ5 rc0, exact script commit a1a50aa6b901606381928bfba9e9a83f680e87e6/blob f7821bbbb6019760a83cd56a29bc9300292087ba. Machine result [wave07-native200-baseline-replay.json](wave07-native200-baseline-replay.json) commit72198aa7e793f889351ae3aefd145c5fd36dcb81. Reused pinned driver and native protocol/scorer (existing conda environment, metric code and library versions enforced). Verified exact panel SHA, prior result SHA, 200 unique IDs (100 per direction), admission/runtime profile, prior full model SHA recheck receipt, 202 ordered journal records and 606 raw capture files (request, response, server log per request), SHA match, exact prompt/settings, raw response and journal equivalence, increasing actual tasks, and 2 repeat token/text witnesses. Recomputed corpus chrF++ exactly within 1e-10 of recorded, flags match both directions.

| Metric | zh-my | my-zh |
|---|---:|---:|
| Fusion chrF++ |37.11044949691679|19.43251940126127|
| Required native200 absolute |39.069|21.135|
| Baseline gap |1.95855050308321|1.70248059873873|
| Length truncation |0|0|
| Digit-reference flags (heuristic) |15|18|

Historical baseline exact journal26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2, result4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74, ordered request SHA list digest7b1c7e8ed876c966b256ddbca81e04ce9150efcc658a7981dd225fad8816208d. Historical speed112.3401tok/s, prefill.496714ms/token, peak11297MiB; not simultaneous hardware control. 99 zh-my heuristic repetition flags are not independently adjudicated semantic errors. No new full weight rehash this wave; prior admission and full hash receipt checked.

The same code has a --paired mode, not yet executed (Gate raw outputs absent): replays both complete arms, requires 202 exact raw request SHA matches, reports direction-specific chrF++/fixed absolute gates and paired bootstrap 2000 resamples/seed42, changed-output counts and resource ratios. Semantic review remains mandatory and separate; no qualification merely from metrics. No tuning on exposed panel. D03 current candidate/plan/gates unchanged. Next actual action: after GPU is available obtain #27 GPU lease and execute existing Gate-only 202-request plan, then --paired and source-grounded review. H01/H02 remain conditional. Avoid unnecessary new experiments while resource busy.
