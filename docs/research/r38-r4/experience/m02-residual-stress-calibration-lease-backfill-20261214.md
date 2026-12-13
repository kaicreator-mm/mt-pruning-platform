# R38-R4 M02 residual intervention — stress calibration and cumulative GPU lease audit

## CPU attempts (2026-12-14)
Independent ChatGPT CPU torch2.10.0+cpu; no model weights, project corpus, protected data or GPU execution. Frozen synthetic width24 hidden state, random fixed head12 classes and 64 memory vectors (48 known); constructed teacher uses memory only in designated contextual region. Train3072/cal4096/test8192 independent RNG streams per seed/regime. CE learns a continuous sigmoid residual multiplier; outcome selector learns three outcomes harm/neutral/fix from training-only candidate and baseline predictions. Not parameter-matched (one vs three output neurons), no actual translation evidence. Hard selectors use same full residual candidate; unknown tags never intervene. Matched low-confidence controls use same intervention count. 100 AdamW updates/fit. Frozen threshold grid 0,.05,.1,.15,.2,.3,.4,.5,.6,.8,1. Each calibration condition requires harm<=.25pp of all rows, activation<=50%. Test labels excluded from selector and calibration. Actual synthetic screening requires both non-null regimes >=.5pp gain, >=4/5 positive seeds, harm<=.5pp, unseen delta exactly zero, >=.5pp beyond calibrated CE, null delta>=-.25pp.

### Attempt 12: nominal calibration — NO_GO
Seeds587/593/599/601/607 x3 regimes x2 fit types; 30 fits,3000 updates,90 test comparisons,330 calibration records. Shift: test activation boundary .65 vs train/cal 0. Exact source commit809a3a4859936f2df86cadb61ddaa0085c7b1df9; blob c158a9a90a4c31cab51fbba7b18cd085bc431d0e matched local. Source SHA256782eedc20d06a3ee8bd6a6b28ebf5ff529d1fed14373a51728cb41a2a10b9a2e; result SHA256077e48a73c8073845b24b39d856f7588c7cd42de286f6bffacea7774b4ffbc39.
| regime | base % | always known gain pp / harm pp | soft CE gain / harm | calibrated CE gain / harm | outcome gate gain / harm | matched confidence gain / harm |
|---|---:|---:|---:|---:|---:|---:|
| localized |82.803|.005/17.192|11.567/4.624|0/0|10.742/.210|.227/6.631|
| shift |90.779|-15.947/25.168|-2.610/11.763|0/0|4.624/3.269|-6.130/9.810|
| null |100|-34.390/34.390|-4.282/4.282|0/0|0/0|0/0|
Outcome 5/5 positive in both, activation21.101%, but shifted harm3.269pp >.5pp. Negative retained. Nominal validation can fail badly under drift even when nominal harm small.

### Attempt 13: independent stress calibration — CPU_PASS_CONDITIONAL
New seeds613/617/619/631/641, same geometry, 30 fits/3000 updates,120 test comparisons,660 calibration records. Extra separate stress calibration4096 per panel, activation boundary .65 in shifted regime, test .9 (more severe shift); calibrate worst domain gain subject to harm and coverage gates in both calibration domains. Source commitd258943fa9be6cca9338cf9ce51a61724f221cd3; blob156cababd4200c3679b4291f85c9c8b6a243762b matched local. Source SHA256fb7cce0a82a49a3cad4f4d1e7beb03b2078b7860bafcd5f6e73f7e940b8593c6; result SHA25658e52bccaebeb5a5697e6ab136a91531b9e3ee2c07548ce8b444bc49ed274dc6.
| regime | base % | always known gain/harm pp | soft CE gain/harm | nominal outcome gain/harm | robust outcome gain/harm |
|---|---:|---:|---:|---:|---:|
| localized |83.071|-.273/17.202|11.125/4.978|11.204/.225|10.642/.173|
| shift |93.210|-20.552/27.341|-7.644/14.424|.955/5.349|1.248/.271|
| null |100|-34.131/34.131|-5.149/5.149|0/0|0/0|
Robust selector 5/5 positive each non-null, activation20.713% localized/2.817% shifted, exact unseen no degradation. Calibrated CE gate abstains in both regimes. Within same independent round, stress-calibrated shift reduces harm from5.349 to.271pp, gain .955->1.248pp. This is not guaranteed robustness outside tested stress. Stress regime is constructed with related shift, not unknown real-world drift. Null zero activation and loss. Candidate method only; current actual Engram position experiment still waiting, no real positive mechanism or eligible labels for selector. Do not dispatch new GPU training or open M03 on toy evidence. Preserve simple calibrated fallback; investigate actual position/term-specific benefit before changing the memory residual. No new DAG node or promotion, no replay/reroute/delegation of refused fit operation.

### Per-seed outcome selector evidence
Tuple baseCorrect/correct/harm/activated/threshold, n8192 each. Round12 nominal, localized then shifted:
587 6744/7637/25/1657/.3 | 7396/7797/271/1657/.3
593 6802/7764/14/1991/.15 |7427/7873/272/1991/.15
599 6773/7470/7/1302/.3 |7476/7821/183/1302/.3
601 6818/7824/19/2094/.15 |7475/7807/356/2094/.15
607 6779/7621/21/1599/.3 |7409/7779/257/1599/.3
Round13 robust:
613 6794/7798/28/2033/.1 |7602/7768/36/354/.5
617 6859/7578/7/1363/.3 |7648/7811/39/391/.6
619 6802/7790/10/1938/.15 |7651/7740/23/226/.6
631 6788/7712/13/1800/.2 |7646/7696/4/90/.8
641 6783/7507/13/1350/.3 |7632/7675/9/93/.8
All null outcome selectors 8192/8192/0/0/1. Full 210 individual test rows and 990 threshold calibration rows incl rejected thresholds preserved in raw JSON and CSV in conversation archive V3. Exact SHA256 test CSV ce4d3830c533daeb40f1255552a269d3e79d7501fd11e369bbc6984940bf52ed; calibration CSV580b262a54e83c046cf9c79334da20b50ae2608f5fab1a72bccb7434db96b255. Archive verified previous V2 checksum, added two exact scripts/results and CSVs; r38r4_cpu_experience_20261214_v3.zip SHA256f0c1faacc3355b8c1720f67d430488dc0329e9fc485c219b738825005fce1937,153325 bytes,36 entries, integrity PASS. 13 cumulative synthetic experiments,1015 final test configurations,38650 synthetic optimizer updates; 990 newly retained calibration records counted separately. Older calibration-grid inner trials not emitted, unrecoverable as original logs; no fabrication. V3 ZIP in conversation, not GitHub. Source, report, prior primary ledger in GitHub. 

## Historical GPU lease metadata backfill
Actual Gateway job_01M9RHB88F008YD77N6C84HTD4 EXIT0; read-only filtered R38-R4 lease history, project=mt-pruning-platform; parse errors0. Lines1784–1826, 15 distinct batch IDs,22 acquired attempts,21 releases,14 rc0,7 nonzero, all21 released process trees terminated, one active. Times UTC 2026-12-13. Each entry acquisition→release (rc,wall_ms), not quality acceptance.
| batch | exact lease attempts |
|---|---|
|r38-r4-m02-memory-v1-01|06:25:04→07:27:07 (0,3722910)|
|r38-r4-l01-loop-v1-01|07:27:13→08:41:43 (0,4470253)|
|r38-r4-r01-cache-trace-v1-01|08:41:44→08:45:04 (0,200531)|
|r38-r4-t01-error-ce-v1-01|08:45:16→09:47:29 (0,3732972)|
|r38-r4-l02-minimal-local-integration-v1|10:30:21→10:30:50 (4,29498);10:31:17→10:31:59 (3,41592);10:32:43→10:33:46 (0,63374)|
|r38-r4-l02-target-matched-arm-v1|11:49:52→11:50:22 (3,29462);11:50:39→11:51:42 (0,62844)|
|r38-r4-l02-chain-integration-v1|12:48:57→12:48:59 (1,2060);12:50:06→12:50:08 (4,2123);12:52:36→12:52:54 (4,18343);12:53:33→12:53:51 (4,18330);12:54:43→13:01:45 (0,422069)|
|m02-r38r4-gen-ablation-20261213-v1|14:49:26→14:54:21 (0,294543)|
|m02-r38r4-error-family-20261213-v1|14:55:56→15:09:52 (0,835875)|
|r38r4-contrast-eos-20261213-v1|15:10:09→15:13:33 (0,203473)|
|r38r4-long-context-20261213-b01|15:17:01→16:25:30 (0,4109014)|
|r38r4-long-context-20261213-b02|16:25:31→17:15:11 (0,2979711)|
|r38r4-long-context-20261213-b03|17:15:11→19:03:39 (0,6507680)|
|r38r4-long-context-20261213-b04|19:03:39→20:14:07 (0,4227475)|
|r38r4-long-context-20261213-b05|20:14:07→active|
L02 historical documentation distinguishes import/path, bridge layout, JSON guard and receipt issues, plus one no-replay refusal not represented by a separate acquired lease. The lease audit cannot map all seven individual exit codes to exact root causes without original logs, and does not include no-worker dispatches, other batch-name conventions, or pre-R38-R4. No historical quality result upgraded solely from rc0. 
Final GPU job_01M9RHAMY100Q4SPPNEEV22S6C at20:25:57Z: 24/36 long-context requests, b05 active; 11411MiB/39%; all eight waiting, maximum160 pending including conditional; numeric waiter cutoff20:34:32Z still a risk, not an observed terminal. No new lease or new GPU training. 
Experience: record failed leases, no-worker dispatches, and actual outputs separately. Stress-calibrate the benefit/harm selector against independently constructed plausible shifts, do not mistake nominal validation for retention. Select candidate on net factual correction and actual retention rather than output confidence; only promote when target-model evidence and qualified inputs support the mechanism.