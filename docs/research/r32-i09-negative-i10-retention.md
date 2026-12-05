# R32 I09 actual negative terminal and I10 incumbent preservation (2026-12-05)

## I09: one differential-only candidate terminal

Export/actual evaluation controller job_01M936V6M700VD3P8KESJ64NG3 and paired analysis controller job_01M937126K00EKMMJW3FA095QB both exit0. Model bcc7dcab76a1eb7f111deacc6dd127be50e5abc49647dadd0bf81407028e7788; export receipt 2a28d1b043d5486236c8a42099eba6d0d3bc6be446fb1bb83c170ebec2a8b1e5. Native200 result a39bc8eb97d6aebb488acbcd2c60de24f505241638cdd8564642f5cb73e69f79, dev16 result ac2b92896d7c3d33d0f8f7a4112188025251f7932cc5a4062a9ff7746701d5b1, paired result 4e281247d2b41102aab3a096177d430af0ab47b975c080a59b55fbd9f9ac51e3. Actual 220 new requests and 8 new paths, 2640 verified raw files including historical arms.

| Panel | Direction | Fusion | CE | Contrast | Difference |
| --- | --- | ---: | ---: | ---: | ---: |
| native200 | zh-my | 37.110449 | 36.812182 | 36.893757 | 37.008124 |
| native200 | my-zh | 19.432519 | 19.315331 | 19.237243 | 19.217265 |
| dev16 | zh-my | 40.124077 | 39.918957 | 39.382775 | 39.553064 |
| dev16 | my-zh | 41.511501 | 42.004110 | 39.996517 | 42.237707 |

Difference-only vs Fusion native sentence mean delta -.066709/-.211691; paired bootstrap CI95 [-.358837,.206776]/[-.581837,.096978]. Both existing native corpus gates 39.069/21.135 fail. New same length-finish ID direct-dev:zh-my:298 (all three new arms, Fusion EOS); no new semantic acceptance. Difference peak VRAM11297MiB, decode112.3465 tok/s, prefill .497795ms/token, 11294002976B. No new matched RAM evidence. Native is exposed development, dev16 not independent human gold; not a claim of significant global harm.

Define C=CE update, D=contrast minus CE update. Four-cell corpus interactions native +.183900/+ .137166, dev +.034831/-2.733799. Native paired sentence interaction intervals both cross zero. Descriptive conditional effects, not additive model output or causal gradient decomposition.

| Canonical training pair | Fusion mean margin | CE | Contrast | Difference |
| --- | ---: | ---: | ---: | ---: |
| time | .012657 | .017134 | .011268 | .025621 |
| fraction | .020176 | .019869 | .024385 | .017275 |
| action | -.930134 | -.275209 | -.172769 | -.916074 |
| role | -.609142 | -.160959 | -.078474 | -.579021 |

Action/role C-at-anchor +.654926/+.448184 vs D-at-anchor +.014060/+.030122. The observed local improvements primarily track CE update on these two training sources, and D effects depend on C. D-only did not preserve incumbent task behavior despite its small delta norm. Do not generalize four training pairs; do not scale or search difference coefficients. I09 terminal negative, original Fusion remains incumbent, I07 blocked, K48 paused.

## I10: source-grounded incumbent retention and a different mechanism

Decision: test preservation explicitly instead of guessing from update geometry. Existing I01 recovery rows may be reused only under a fixed matched budget; do not train on native200/dev16 or calibration labels. Select new low-risk TRAIN sources, then evaluate actual incumbent and admit only adequate outputs; do not preserve known incumbent errors. This is builder-screened pilot data, not human gold.

- Source-only deterministic selection (8/direction): 392 zh-my and 413 my-zh eligible prior to stratification; group/normalized source exclusions against I01, frozen dev/native, previous diagnostic source groups, finite trigram Jaccard guard <.8. Code 5090e2e95f4aebd95e68fc0cc1cbe1795f725bcd, source selection job_01M939N0B300VWTE36X1P0PE37 exit0. Panel SHA 6d396bad8a871e282780a6dd22d9dfcc070ac997f7e5e2411518307f81482924.
- Real Fusion probe job_01M939P4JX00YV2XH94D3XWFFQ exit0, 16 unique/18 actual requests, plan 428edbbbb906e6c5d43cc2a599328d1e647f458d88cb91a2642eaa929ba11675, result 95b38d9579f7f49a20873d65472c8a68da18184cbd9a6047ed57a78179f891a7. 11293MiB peak, 112.578 tok/s, 15.89s generation wall. All unique outputs EOS; that does not establish semantic adequacy.
- Reviewed 16 actual outputs; 7 retained (3 zh-my/4 my-zh, 537/72 response tokens), 9 HOLD. Examples HOLD: 30%→70%, pear/cough, socket/plug, hail→rain drops. Some conservatively held for terminology/detail uncertainty. Retained core source relations (delivery conditional fallback, renewal timing, shipping/customs, gas cylinder replacement, accounting, silicone seal, mountain town morning). The 9 HOLD are not new training targets.
- Review code 762d04985e3e69da6916a96561e7a1eccf641737, job_01M939VHAX00JG5HXX251XV6KQ exit0, 54 raw files checked, review receipt 3d370c05eaeedfaef525a9af55c4545c5cc0cec268d6eb7f39bf5684e2b0117d, retain manifest 8cfedd02adc736e16faac191a7639b86a6e3871f4fd04e44a14458c899f325fd. Canonical re-tokenization of actual output, raw equality separately recorded. Disproportionate directional token counts require per-direction/per-source normalization.

## I10 proposed fixed loss/preflight; no new training

On adequate retained output paths (including EOS), preserve the initial hybrid training representation distribution, not MP logits masquerading as NF4 equivalence. Cache reference top-32 token IDs/log-probabilities plus the exact aggregated complement event. Calculate KL(P_ref||Q_current) of these 33 events using logsumexp for complement, not top-K-only renormalization or subtracting a rounded probability from one. This is coarse categorical KL, not full vocabulary KL. A later matched CE vs CE+preservation test must keep recovery examples, initialization, optimizer, steps, direction balance, export/evaluation identical. Fix auxiliary weight only after preflight; no coefficient sweep. No automatic quality qualification from KL.

Code 3cce50a58dcb396a356c34dd25f22e04df949353 SHA 698e833d2a714c1c9d8278cb65f8c7ca48c425bb799647bc18a1bc39b49a79bf. Actual assistant CPU torch 2.10.0+cpu synthetic direct categorical comparison: loss error 3.725290298461914e-08, gradient max error 5.960464477539063e-08, same distribution loss 0, same gradient max 4.470348358154297e-08, extreme logits finite. Test emitted a scalar-conversion warning but passed. This is not actual GPU qualification.

Actual 7-path bridge reference/backward preflight implementation 9da663501d8b12213d09e06f1c7e9a80d619d2c4 SHA 12a01dbd510e29675308338f4bd7cb31103f599e8f24775251486b0b1325aa97. Same exact Fusion F16 target weights, frozen NF4 routed bridge, seed127, same grad-enabled graph for cached and replay loss to avoid earlier no-grad/grad assumption; zero KL and finite gradients then controlled logit perturbation nonzero gradient; no optimizer update, reload cache. Both source files deployed and syntax checked (jobs job_01M939XMZ300B2EY4HTRMSHVC1 and job_01M939XVSS002V1ZNN5Q4RY8QA exit0). Controller script commit 668eb077d4aebb7a1cfb154d1e9493b9dec14fa5.

Launch job_01M939YYMS007HAF5GMDGAPNP2 exit255, both SSH banner exchange attempts timed out; status probe job_01M939ZJBE00JVRJ9BEWHP9652 exit255. No actual GPU preflight or controller deployment confirmed, no new optimizer run. Do not assume GPU is idle or fail model; verify connectivity and exact controller/output state before successor launch, no blind repeat. Aliyun-sg only jump host. Existing evidence unaffected.
