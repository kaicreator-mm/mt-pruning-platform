# R34 wave08 / EXP-291 — actual Gate native200 terminal NO_GO

Actual GPU execution job_01M97ZC83F005B7Y2VB0T8B87Y rc0 (2026-12-07T10:08:18Z). Shared GPU lease acquired 10:04:24Z, 35min max, 0 GPU apps/0MiB precheck and four locks held. Readback job_01M97ZGT500085NE660YFYPQ6J confirms full Gate SHA e2fe80c3a07f9bbc6d94d833cd920d60ec99b2cd5377951f9ec8d635b31ad641 and pinned runtime. Frozen plan SHA526c581b1f00b27c87e8ef7034a81715113abaf2c8ef45963853d44a80b2dbc4 unchanged. No baseline inference repetition, extra candidate or training.

Actual paired raw replay job_01M97ZJPW8000P48QVZMM1M9CM rc0, exact script blob f7821bbbb6019760a83cd56a29bc9300292087ba. Machine result [wave08-gate-native200-actual.json](wave08-gate-native200-actual.json) commit12ec6fd2c41633e5b9880cdc457cd1abef930bfe. Each arm202 requests/200 unique/606 raw files, both repeats exact, 202/202 request SHA parity, both scores independently recomputed using pinned scorer. Gate result SHA ade3e966053467924e468b7e41277d9fbb647573eb7ad1ff8e36afb532c00604, journal f34cca74ed8f49ea358157829cc96a5b09efe5a0544e30e98e617715a81378d1.

| direction | Fusion | Gate | delta | paired corpus delta 95% CI | required | disposition |
|---|---:|---:|---:|---|---:|---|
| zh-my |37.110449|36.950412|-0.160038|[-0.670086,0.322296]|39.069|FAIL |
| my-zh |19.432519|19.129482|-0.303037|[-1.053186,0.341552]|21.135|FAIL |

Bootstrap 2000 paired resamples, seed42; exposed panel not independent qualification. Neither direction positive, CIs include zero (not conclusive statistical degradation). Gate has one additional zh-my length truncation; Fusion zero. Output texts differ61/100 zh-my and47/100 my-zh. Flags not semantic gold. Full source semantic adjudication not necessary to establish NO_GO since numeric and truncation gates already fail; do not claim semantic pass. 

| metric | Fusion historical | Gate actual |
|---|---:|---:|
| file bytes |11294002976|11067510560|
| decode tok/s |112.340140|113.862494|
| prefill ms/token |0.496714|0.542053|
| peak MiB |11297|11093|
| wall seconds |215.734|219.859|

Resource gate passes (decode +1.355%, prefill time +9.128%, peak -204MiB, bytes -226492416), nonconcurrent baseline caveat. The dev02 +0.721353/+1.668983 positive signal fails native200 replication. This rejects the exact combined precision reallocation, not proof that Gate Q6 intrinsically hurts quality or all mixed precision is ineffective; shared Attention conversion confounds component attribution versus Fusion.

**D03 terminal scoped NO_GO, C04 bounded portfolio exhausted.** D01–D03 actual research completed; H01 BLOCKED_NOT_ADMITTED, H02 DEFERRED. Fusion remains incumbent and remains below original formal gates. No new configuration, post-hoc tuning, K48, #13 dispatch or scope change. Preserve the candidate evidence; no model cleanup without existing authorization. R34 reaches bounded negative terminal; any new distinct research direction must use a new owner-approved basis, not automatic sweep. 
