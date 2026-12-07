# R34 wave02 — B01/B02/B03 actual inherited functional evidence reaggregation

Actual source-host read-only job job_01M97JAH1V00R4XK6GP3MNHRJ0 succeeded, using repository code 345d49751cf413421d489e2c40be8e179dfb5c20/blob bb2b06af76d7bea22431726a73c71f5eaea51674. Machine result [wave02-functional-evidence.json](wave02-functional-evidence.json) commit eebab6be75d739fd8aa3e93d2fd043fe3a5370a7 binds eight input JSON hashes, per-layer outputs and actual job identity. Source inventory jobs job_01M97J700C0055M2H6QJXV27TQ, job_01M97J7HX600PPTE2T0X10X2FS, job_01M97J8ACF0084MV24E93WRR90 succeeded; V100 11923MiB/52% at first readback, no GPU dispatch or lease interference. Low-priority CPU analysis only. Historical raw binaries and model weights not rehashed, no new inference or training. All cohorts are already exposed research data.

## B01 Layer function and residual propagation
Recomputed 29,184 layer observations, four models (base/s214/s250/Fusion), 12 historical calibration sources (6 per direction), prefill/decode separately. Equal source weighting: mean positions within source-layer, mean layers within fixed bands, then mean sources. Reused layer file matches prior result's exact SHA. Ratios are same-prefix cross-model residual distances, not isolated local function or same-state cross-layer equivalence.

| direction/phase | L00 base/Fusion | L01–15 | L16–31 | L32–47 |
|---|---:|---:|---:|---:|
| zh-my prefill | .094829/.128008 | .232433/.276127 | .275390/.323975 | .385717/.455291 |
| zh-my decode | .063907/.097997 | .243551/.312769 | .311053/.363310 | .419594/.490816 |
| my-zh prefill | .065719/.099267 | .247996/.314329 | .332228/.365886 | .435440/.538145 |
| my-zh decode | .060652/.081042 | .198131/.244677 | .254380/.301430 | .289842/.377956 |

All 16 aggregate band/phase cells Fusion farther from K128 than base, despite actual historical native200 Fusion vs robustMP +5.717403/+1.994136 chrF++ (EXP-212). Different precision and learned weights confounded; this directly falsifies monotone hidden-distance-as-quality on these models/cohorts, not teacher state matching in general. No inference that a band implements a unique named task or that bigger distance means less importance.

I21 five of six valid greedy/observer witnesses, only L11/L32/L41 physical mask intervention. First nonzero residual difference L11 four cases/L12 one; 34 unchanged-weight MoE layers after L11 exhibit changed output in each case. Final hidden distance closer 5/5, teacher KL and absolute target-margin distance closer only 3/5. Two deteriorating year/repetition witnesses retained. This is evidence of propagation, not proof of per-layer causal ownership. I47 reciprocal L41 transfer flips four target directions but one protected margin fails; I48 shared rank-one projection weaker than complement. EXP-033/034 layer-band update not a reliable importance ranking.

**B01 conclusion:** distinguish upstream state, per-layer transition and downstream readout. Loop's still-unverified hypothesis is shared transition function on comparable inputs; historical relative distances and adjacent route associations cannot establish substitutability. Reuse C02 full-block technical runtime only if B05 can identify a new physical replacement hypothesis. Do not run exhaustive pairwise layer sweep or repeat old loop. B01 scoped evidence complete with cross-layer same-state equivalence unknown, not a positive admission.

## B02 Attention/MoE/shared collaboration
Actual stored matched native factorial 202 request objects equal, 0=s214, A=Attention-only update, F=dense/shared-only update, AF=Fusion combined. Original expert tensors unchanged in these interventions.

| direction | A alone gain | F alone gain | AF gain | corpus interaction AF-A-F+0 | paired sentence interaction 95% CI |
|---|---:|---:|---:|---:|---:|
| zh-my | +.1680 | +.1871 | +.3233 | -.0318 | [-.7984,.7810] |
| my-zh | +.1904 | -.0395 | +.9249 | +.7740 | [-.6106,1.3110] |

my-zh full fusion vs s214 paired mean +1.199 (CI [.157,2.428]); component interaction CI crosses zero both directions; no statistical synergy claim. F bundles dense/shared so cannot isolate shared expert by this experiment. Actual trace my-zh decode teacher KL s214 .34951/A .27119/F .27349/AF .29462: either single update closer than combined while actual combined translation better. On both directions final hidden distance worse in AF vs s214; route overlap with anchor also lower. Non-routed weight changes can alter subsequent routed computation. Attention, shared/dense, router and residual cannot be treated as independent semantic channels. Same-state I40 identifies deleted and redistribution components locally, but I41/I42 fail downstream decision gates. No new component transfer experiment admitted. B02 scoped evidence complete; causal attribution of specific head/shared/individual semantics unknown. Candidate needs controlled same-input functional change and actual retained facts, not KL/route similarity alone.

## B03 Expert map and phase-conditioned specialization
Actual B01 SQLite inventory read-only: source table 2400 (1000 train/200 dev each dir), actual main Fusion traces only 160 groups (64 train/16 dev each dir); teacher I11 four train diagnostic sources separate. Never use full source table count as capture coverage. Existing source-balanced route profile 3008 retained original-ID layer/expert keys (64x47), with split/direction/phase mean routing mass; raw expert ID is layer-local.

For each physical layer, subtract mean my-zh expert mass from zh-my mass, separately on historical train64/dir and dev16/dir, then Pearson correlation over all 64 retained experts. Top8 absolute contrasts independently ranked for diagnostic overlap only; these are not new masks. Summary medians across 47 layers:

| phase | train/dev contrast Pearson | min–max across layers | top8 overlap | top8 train sign agrees in dev |
|---|---:|---:|---:|---:|
| prefill_last | .983091 | .493996–.999396 | 7/8 | 8/8 |
| forced_decode | .972827 | .837805–.993700 | 7/8 | 8/8 |

Across phases, median per-layer train direction-contrast Pearson only .294982. This is new descriptive aggregation of existing actual data, not causal specialization or unseen evaluation. Source/target language, position, prefix lengths, tokenizer/teacher-forced decode, and other corpus factors confounded. Do not label any expert "Chinese" or "Myanmar"; direction preference is phase- and state-conditioned. Strong within-phase repeatability makes phase-conditioned routing an evidence-backed analysis axis, not proof of separable knowledge or substitutable parameters. B04 can connect frequent semantic categories and matched source facts to this map, using already-existing evidence.

I40 32 states from four unique zh-my source IDs, equal source weighting within each of four layers. Mean remaining local error ratio after ideal component subtraction (lower better, local oracle not deployable):

| layer | deleted | redistribution |
|---|---:|---:|
| 3 | .650225 | .798005 |
| 15 | .738380 | .676789 |
| 30 | .456167 | .887656 |
| 33 | .558274 | .884673 |

The relative role of lost expert output vs redistributed routing varies by layer. Cannot generalize to my-zh from four zh-my sources, nor claim exact semantic knowledge transfer. EXP-245 local complement passes all 32 dev and 20 outcome functional cases, EXP-248 actual candidate regresses facts; I13 adjacent association causal replication fails I14. Adjacent 45 selected pairs,42 positive held lift,33 with at least3 held sources, not replacement. B03 scoped evidence complete with phase-conditioned routing association and local oracle, no verified whole-model expert semantics or safe expert substitution.

## Next B04 / B05
B04 READY: map actual ordinary bilingual task errors to source-grounded categories and existing mechanism evidence; separate input lexical representation, context/relations, factual fidelity and generation continuity, and direction/phase. Reuse EXP-089/205/244 and actual I52/I54/Primary-Fusion evidence. No new model inference unless one distinct necessary gap changes B05/C-route decision. B05 then establish parameters vs memory vs compute tradeoffs and choose bounded mechanism portfolio. B01–B03 scoped complete does not mean whole model fully understood. No C/D candidate authorized. Preserve all R34 gates, no new GPU or same-config sweep.
