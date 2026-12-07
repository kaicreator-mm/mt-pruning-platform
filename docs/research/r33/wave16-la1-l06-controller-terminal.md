# R33 wave16 — L06 controller terminal (2026-12-07)

## Evidence and decision
Owner supplied executor terminal MT_PRUNING_R33_LA1_L06_ACTUAL_REPLAY. Executor #30 comment [7465741225](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7465741225). Controller read-only job job_01M9789HQR0034HYBE6P8YVB2F succeeded; actual server result ~/.cache/mt-pruning/r33-evidence-v1/loop-budget-replay-v1/result.json, 102804 bytes, SHA256 d9a3ffb2ec058c40e42be98a3c57f611cc1c3bd8a41ee444b8535a89b52be78b. Controller independently verified SHA, 84 raw hash entries, 252 finite nonnegative four-arm error rows grouped into 84 distinct source groups, exactly three positions each, recomputed both dev and protected source-level mean gains, worst relative worsening, improved counts, read nominal call counts and bridge/gate fields. This is controller readback, not a second real weight replay or formal independent #13 qualification. Executor reports 84/84 raw file hashes verified, both full capture manifests 160/160 and 40/40, exact 42-file scripts/r33 tree at commit11f0f81ae9fc3555748e11ce016a4f31a36a688a blob39105dbd6538c618b9fe7333ed2300fd1f310a94, model hashes Fusion a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 and teacher 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619; no changed candidate/threshold. Executor ran 8 CPU bounded batches under #27 and reports tests and actual execution, including two setup attempts failing before experiment input; not repeated by controller.

| Check | Actual | Gate |
|---|---:|---|
| Route weight relative L2 | 4.6289278543554246e-07 | <=.02 pass |
| Routed output relative max | .02599460445344448 | <=.15 pass |
| Inferred residual norm relative max | 2.487568337983248e-07 | <=.02 pass |
| Same-state split control relative max | 1.9799475126092148e-07 | <1e-5 pass |
| dev zh-my gain vs Top8 | -.36135765658012575 | >=.01 fail |
| dev my-zh gain vs Top8 | -.1977096794616573 | >=.01 fail |
| dev zh-my worst worsening | 1.533442985181718 | <=.05 fail |
| dev my-zh worst worsening | .5596039258354908 | <=.05 fail |
| protected my-zh gain | -.18434971007085754 | >=0 fail |
| protected worst worsening | .3689041029092702 | <=.05 fail |

Top8 / Top4 / old loop / split mean error dev zh-my .20151422979931038/.46982201375067234/.5698905537525814/.2743329396471381; my-zh .28083472776537144/.489935090765357/.6284240695337454/.3363584717735648. New split improves over old loop .5186217110623663/.46475877026301127, all 16/16 dev sources each, but zero of 16/16 dev sources in either direction and zero of 8 protected improve vs Top8. Same eight routed calls, two shared calls and norms vs one for Top8. Not total equal compute or measured speed.

Executor diagnostic (reported in issue, not independently rerun by controller): second state relative L2 drift mean26.3%, max46.6%; rank5–8 route mass35.5%, expert output change37.4%, second shared half change35.1%; combined output displacement15.8%, teacher gap cosine median -.063. This supports a state-distribution mismatch explanation, not a universal causality claim. No state update -> same-state split identity, not a new gain. Fixed L18 candidate is decisively negative under local teacher proxy, not actual translation quality proof; neither general Loop nor recurrence-trained architectures ruled out. Close this exact frozen configuration. No gamma/layer/count/forced-diversity sweep. Future genuinely distinct trained recurrence/identity-preserving mechanism requires new explicit admission and fresh validation; no L08 shortcut around L07. L06 COMPLETE_SCOPED_ACTUAL_REPLAY_NEGATIVE_LOCAL_PROXY_GATE_FAIL; L07 blocked negative prerequisite; L08 blocked upstream; L03/L04/L09/H02 deferred, H01 blocked; preserve original L02/D02 negatives. No new GPU or other ready node. GPU readback 0MiB/0%; Fusion research incumbent unchanged.

## Integration boundary
Executor reports local branch task/mp-r33-la1-l06-zc, head2ea10a0215976e7cf5943e4ebc494536f62f009f based on 7b22ec2, seven commits, not pushed. GitHub fetch_commit returned 422 no commit found for that SHA. Controller cannot review or push the unpushed Git objects from GitHub. This receipt records the actual verified outcome separately on canonical research branch, not a claim of merging local worktree or independently validating executor-only diagnostic code. Preserve all seven commits and logs on the local task branch; publish that branch without history rewrite through normal Git workflow, then reconcile exact code/evidence with canonical controller receipt and EXP-276 (do not duplicate ledger ID, force-push, or blindly fast-forward over controller updates). No model/data mutation or cleanup.

## Transferable lesson
Numerical parity and route budget conservation do not imply functional recovery. Compare against strongest same-physical-weight single pass, not only weakened baselines; quantify state displacement and update alignment before assuming repeated compute yields capacity recovery. Distinguish actual local proxy from translation quality and trainable architecture hypotheses. Preserve exact negative configuration and stop once source-wise gate clearly fails.
