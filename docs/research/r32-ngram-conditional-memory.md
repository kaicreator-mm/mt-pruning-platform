# R32 — Hy-MT3 conditional N-gram memory and expert-function transfer

Status: research proposal + executed frozen-corpus coverage pilot; actual logit pilot dispatched. K64 first; no change to quality gate or mask. K48 remains paused. Current incumbent full fusion.

## 1. Distinguish three mechanisms

- **Drafting**: existing pinned llama.cpp docs expose ngram-simple/map/cache/mod. A draft is verified by main model. It can reduce decoding cost, not independently recover removed knowledge. Exact token equivalence and throughput must be measured on deployed build, not inferred from docs.
- **External bilingual memory**: source token n-gram retrieval, direction-specific target continuation distribution, optional source-aligned phrase candidates. Fuse with K64 output probabilities under confidence gate, default miss is identical K64. This changes predictions and must qualify on actual held-out translation.
- **Internal conditional memory**: learned sparse hash/dictionary embeddings and gated residual injection. Inspired by DeepSeek Engram; not drop-in compatible with Hy-MT3. HF/GGUF/llama.cpp graph changes and training/export needed. A table alone is not an expert conversion.

References: [Engram paper](https://arxiv.org/abs/2601.07372), [official implementation](https://github.com/deepseek-ai/Engram), [Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3), [kNN-MT](https://arxiv.org/abs/2010.00710), [discrete translation lexicons](https://aclanthology.org/D16-1162/), [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md). These precedents support the mechanisms, not evidence that existing Hy-MT3 weights can be exactly mapped or that a new hybrid improves this project.

## 2. Transfer eligibility and target

Low activation is a sampling statistic, not a proof of dispensability or static knowledge. Rank with per-direction/phase routing, selected mass, weighted output magnitude, exact interventions and task harm; classify:
1. redundant/near-zero task impact: delete, no memory required;
2. repeated context-predictable lexical or phrase function: candidate for memory;
3. low frequency but dynamic/critical semantic function: retain or recover by neural distillation; do not replace merely because rare;
4. context-dependent combinations: retain neural fallback; a short n-gram may not encode distant source roles, negation, ambiguity, morphology or dates/units.

At each candidate layer use the *same hidden input h*: R(h)=MoE128(h)-MoE64(h), including rerouting and renormalization, not just dropped expert weights. A train-only table maps causally available keys to residual values or a low-dimensional basis. Evaluate on disjoint sources. Cross-model hidden difference alone is confounded by changed preceding layers and precision. Compare zero residual, direction mean, shuffled keys, n-gram-only, source-conditioned keys, oracle or low-rank baseline. Use existing local same-hidden HF machinery; record HF-vs-GGUF precision gap. No claim of expert-specific transfer until directly measured on held-out same-hidden outcomes.

Proposed internal branch: r_l = g_l(h, source_summary, confidence) * U_l e_l(key); h'_l = h_l + r_l. Source n-gram keys can be pre-indexed at prefill; decode keys include direction and previous target tokens, plus source-aligned retrieval/attention context. Use no future target tokens. Hash collisions, low support and ambiguity must gate to zero. A small learned projection/gate and table can be trained with backbone frozen, using local residual fit plus teacher-logit and task objective; later only limited joint recovery if evidence warrants it. Train/test separation by source group, not individual token.

Storage example, not measured: 100k entries x128 Q8 elements =12.8 MB raw payload; 1M x256 Q8 =256 MB raw payload; keys/index/scales/projection extra. CPU RAM/mmap possible but random access and CPU/GPU transfer latency must be measured. Lookup is conditional memory, not automatically a reduction in total bytes or latency; compare full package and real throughput. Start with two layers max, e.g. L18/L22 from earlier actual diagnostics, add another only if new evidence supports. No wholesale table replacement or universal expert label.

## 3. Actual first pilot, M0/M1

Use exact existing R31 risk-frozen admitted data: train2000 (1000/direction) and dev400 (200/direction), independent of train by exact ID/article/source SHA. Risk-selected teacher labels, not gold or independent task validation. Manifest b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d, admission 5510169a59d5748bbd08639d6b3e6fa567da6c2471897bedce9deb03091656c2.

Train-only global target history 1–3 tokens (orders2–4); source-conditioned version retrieves up to8 train sources via weighted Jaccard over source token 2–4 grams (>=2 shared and >=.05 similarity). Both choose longest history with >=3 observations and max probability>=.5; no gate search. Exclude EOS in coverage. Actual offline:
| Direction | Positions | Global gate | Global top1 on gate | Source gate | Source top1 on gate |
|---|---:|---:|---:|---:|---:|
| zh-my | 32607 | 18821 | 13621 | 656 | 347 |
| my-zh | 4128 | 259 | 110 | 91 | 51 |

Global distinct context keys 8031/42696, context-token entries 29513/58511; source postings 51800/348283. Burmese byte-fallback can inflate exact short-token coverage; no claim of word/phrase semantic coverage. Small source-retrieval pool may have limited support. No actual model-quality gain yet.

M1 fixed-prefix pilot prepared: 32 length-stratified dev rows, 16/direction, first <=32 gold target tokens, 804 total positions. Capture exact teacher K128 Q4 and incumbent K64 Fusion no-hook partial offload. Offline probability mixture p=(1-.15)p_K64+.15p_mem only on gate; compare NLL, KL(teacher||hybrid), target argmax, teacher argmax. No runtime integration, no optimizer, no free-generation. Source conditioning is a comparison, not assumed superior. If favorable, next actual free-generation gated injection against same incumbent and separate fresh evaluation, with factual semantic review, no native200 training. If weak, investigate word/phrase-aware segmentation or source alignment only from measured failures, not broad hyperparameter search.

M0 result f1a9203defa50bdecb17314c2829ebdafb24e9fce368dd69aff3ceeb925f7499; M1 plan d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc, input 9e9116cc37962d1b1949a3c3e9215ebe47feb314d44cf48699dcc316cee72edb. Script e63f6368b5477c6db938a085d03e99bcd698d961 SHA7ae5e1e7f698a2c59956c96d294b9dc228600bc6926383998a5f4927c7a1d97c; CPU prep job_01M92GPCPG00CZNX1S81AF7WPZ exit0. Runner commit 0fa24b09f36af1c82d8ccc518bcd03d04bbaee65, controller job_01M92GQV7900HTC72S7359QZ1M submitted, terminal pending.

## 4. Bounded roadmap

M0 actual coverage complete; M1 measured probability interpolation running; M2 bounded same-hidden residual predictability (existing actual calibration traces, train/test by source, use 2 candidate layers, compare shuffled/mean/zero and oracle); M3 only if evidence supports, implement gated memory in runtime, test actual generation and deployment cost; M4 only if actual native/task gains, learn internal memory/gate, compare K64 hybrid with incumbent and exact K128. Do not promote K48 or remove additional experts based on proxy results. K64 quality and unchanged gates remain the main line.

## 5. M1/M2 actual terminal and next split (EXP-036/037)

M1 64/64 verified no-hook traces, 804 positions. Global interpolation worsened both NLL and teacher KL in both directions (zh-my NLL .484018→.507757; my-zh 1.574883→1.577742). Source conditioning barely changes the aggregate with only 13 gated positions; NLL .483967/1.573421, KL .254285/.684735. Do not sweep global mix or treat byte-token coverage as missing knowledge. Actual result b6e7df3f3500961686abd41ab0056a8ad8d41fd1c381f8700d36cf64a741c3dc, controller/verification both exit0.

M2 same teacher h actual original HF FP32 local computation, L18/L22, 414 positions each, 22 fit source-index groups (198) and 22 held-out (216). Zero vs static ngram vs rank8 hidden relative output errors L18 zh-my .247637/.290136/.269237, my-zh .319272/.323909/.336754; L22 zh-my .305179/.332651/.315902, my-zh .301665/.312030/.318760. All tested simple predictors fail to beat zero in group means; ngram better than shuffled but insufficient. 46 trace SHA and 712 source tensor hashes; HF/GGUF local gap .105–.108. This does not reject all learned conditional memory. No further expert pruning or memory deployment justified. CPU result a4c2456c2a44a5380c60ec90345a96834c2f0521e4b2ce7f7d42c3dc488dc47d, job_01M92J7JTY00K66ECN9SRN03QZ exit0. Next inspect route-dependent residual predictability and conditional gates before learned branch.

External alternative M3a: source Unicode 2–4 gram retrieval from frozen train, related bilingual reference vs length-matched same-direction unrelated reference vs original historical Fusion. Source-only eligibility/selection found only 17 native200 examples (11/6); preserve threshold, no reference-dependent selection, no new optimizer. Prepare job_01M92JD12A00PCWEX0PM8TNWTC exit0, selection SHA88cc8715b1c035e4865783df9040af2565a3cd94ef6deaf725ce102547352864. Preparation c195e9c161633bc36a024a827bc8354407980253, analysis cb39ec83a4f198310fc0d692f01ed2e6915438e1, runner 2120eaa8a9b42295ae121529c3249a467402fc62. SSH 22022 banner timed out during deployment and retry (job_01M92JFKDP009CV9CSXK9H9YC8/job_01M92JGG4900W6BD8GBMRGD76K exit255). GPU followup not started. No claim of actual contextual-memory gain.

## 6. Parallel context retrieval and retained-route residual experiment (EXP-038)

Connection recovered; both experiments reached actual exit0. M3a related example and unrelated approximately length-matched example each 19 requests; reuse original Fusion 17 selected source cases (11/6). Controller job_01M92K34S8001HCX1WD7WQA9GJ exit0, result c53acd5cb2f1d692dc69e13077c99d30507b9f4474ec7de81c25bed675853464. Original/retrieved/control sentence-mean chrF++ zh-my 33.882800/31.272972/31.018702; my-zh 25.718485/19.585372/19.632464. Retrieved-control paired means .254270/-.047092 with CIs crossing zero. No quality benefit demonstrated; stop simple example concatenation. Next external approach should preserve original translation prompt and use source-aligned lexical/phrase candidates, gated local probability correction; not another arbitrary context expansion.

M2b code a4eb4b2473e6cb5a478742f86a7dc813182d84c4, SHA3688f75e62a3465e4f0da19d8339587c23fd8181d0bede49336580f0d7b7914e, job_01M92K5CQY001S1HYJ0SVH2TM5 exit0, result SHA65704e6332294057bf416f49246041c5c76adffe2746535cb047cbba63e46873. Same teacher h/group split, original HF FP32 residual. Fixed retained-route, hidden, joint, and conditional history kernels; rank8 output basis, four-fold group-out fit-only shrinkage gate; retained output norm available at prediction. Target-informed rank8 projection oracle measures representation ceiling only. Result exists but subsequent SSH timed out before reading per-group metrics; do not infer outcome, do not rerun. Read existing result on recovery; only advance learned conditional memory based on actual benefit and student-side validation. No changes to model or gates.
