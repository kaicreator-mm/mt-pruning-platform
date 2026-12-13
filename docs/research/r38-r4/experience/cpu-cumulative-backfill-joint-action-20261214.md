# R38-R4 CPU-first cumulative experience backfill and joint action screen (2026-12-14)

## Actual scope
Backfill the nine preceding CPU mechanism screens and the new joint screen (10 experiments, 745 retained evaluated configurations, 32,650 actual synthetic optimizer updates, including 30 count-memory builds without optimizer). These are not actual Hy-MT3 parameter updates. Independent ChatGPT container PyTorch 2.10.0+cpu, NumPy 2.3.5, CUDA unavailable. All old source/result SHA256 checked against the original local files and previous issue records; no historical experiments rerun. 
- Three original missing source files now committed: loop_selective_pilot.py 50f7e9759d6623866f2e626f91c07d8afc23b470; loop_state_pilot.py 7d3778a6500e806afc235712cd9bcfee69005ebf; engram_selective_pilot.py 354ee36b3eb573aca74dbbb252f82d0a7cc80306.
- Ten source blobs at 31452a3ede03751796f6dee792fa3e2054f98b94 match git hash-object of all original local files, including previously committed six and new joint source. No silent source replacement.
- Per-seed/per-regime/per-arm primary outcome counts and retention metrics for all 745 retained evaluation records now in cpu-attempt-ledger-20261214.txt, commit1979404e9a1401074e3f914c88150d5f5e074e0b; readback canonical FNV64 c7f19381d5f22b3c matches local original-derived ledger; canonical SHA256 c712d5f7a364094de915ffffeb9119f0cbb0bb18b01d32ff2a2086c99bccfa68. Exact correct/harm counts except inactive loss rounded to 3 decimals. Missing raw metrics in ledger retained in original JSON.
- Full local evidence bundle r38r4_cpu_experience_20261214.zip SHA256 395c5bf160074be0af2b2f60e2c2e64e91bb72e84bed4e41305b9631b0212ca8, 98,951 bytes, 24 archive entries, includes exact 10 .py, exact 10 .json, full 745-row CSV, manifest, canonical ledger, README. Archive verified by readback and file hashes. Full archive delivered in conversation, not uploaded to GitHub; GitHub stores source, full primary-outcome ledger and hash manifest. Original JSON tar.xz SHA256 90e631b2b434124434d3a4e65694e3727b537b5c5f2622d49d784e23803535fb. Inner calibration grid trials were not separately emitted by original scripts: preserve chosen parameters and final arms, don't fabricate missing logs. This backfill is for the 10 accessible CPU screens; not a claim of exhaustive audit of all historical R38/R4 GPU executions or inaccessible artifacts.
- Prior discussion references #30/7679072803,7679122460,7679159546,7679281534,7679400524. Previous GPU and CPU technical evidence already registered under own receipts, not relabeled new experiments.

## Attempt manifest and experience
| experiment | evaluation rows | optimizer updates | decision and practical experience |
|---|---:|---:|---|
| boundary_pilot |60|4800|NO_GO. Pair contrast may improve pair win but not target top1; ordinary accuracy can fall. Retain CE; no lambda GPU sweep. |
| loop_state_pilot |30|4800|NO_GO. Loop adaptive +0.752pp vs parallel but worse frozen base; inactive -6.352pp. Compare frozen and matched parallel, not just learned branch. |
| loop_retention_pilot |40|6400|NO_GO. Retention +1.953pp vs matched parallel, -1.075pp vs frozen base, inactive -5.138pp. Need abstention, not higher depth. |
| loop_selective_pilot |120|3600|NO_GO. Recurrent +9.165pp, mixed shift harm .625pp exceeds .5pp gate. Calibrate conservatively on separate data. |
| loop_selective_confirm |120|3600|CPU_PASS_CONDITIONAL. Recurrent +8.940pp, mixed shift +.325pp/harm .229pp, null no change. L03 requires actual positive L01/L02, not just synthetic result. |
| engram_selective_pilot |75|0|NO_GO. Low-frequency backoff +.133pp vs exact and greater harm; pooled collisions harmful. Keep exact lookup. |
| engram_tagged_slots |60|0|CPU_PASS_HIGH_COLLISION_ONLY. Top2 +12.128pp stable/+10.260pp shift vs reject. Actual index collision buckets 42/2633 (1.60%); support coverage more relevant, no address migration yet. |
| moe_route_pilot |60|3600|NO_GO. Global lowrank localized -12.461pp, shift -31.418pp; bounded swap abstains. |
| moe_route_gated |60|3600|CPU_PASS_CONDITIONAL. Context-gated bounded swap +2.046/+1.179pp, but synthetic teacher scores and unequal parameter count; actual route diagnostic pending. |
| joint_selective_pilot |120|2250|NO_GO for additional joint complexity. Single-action selection and coordinated selection both improve constructed task; joint not sufficiently better. Do not stack all three mechanisms or prematurely enter X01. |

Exact raw result SHA256 (source blob verified separately above):
- boundary_pilot: 9ec17c830e0a2601eb995b5fb6fa4ab9ed712b296be1aee491ea615b20e347bd
- loop_state_pilot: a019314fc9f440b8f3a5ac0041f53efe2fcba9e84ad7678aba44b92d0c43e798
- loop_retention_pilot: db77fbd456cbe864ff552cf368de4eca110d11cd16308e1c028b5199785fb0c7
- loop_selective_pilot: de639f0c0f606ebea4704b9b7e0ef49195d97b8f4a12be986ecf52b4b6d06612
- loop_selective_confirm: 3c7fdfdacea502e00aa4f288bbfdcc795f17c417805f95bfed41837f344e5e49
- engram_selective_pilot: acfedc93ede7962659b209859a7bc10e229d5ed6ce3b26cd566ef5e4bd0837fc
- engram_tagged_slots: 4ff7a5e3e1d579da3adf5ca733164516efb5899cea409e0fc9a64bd3b3ea4aac
- moe_route_pilot: ef6ea1785d6a4f14082b2405b1f632d551767e1a3b77e7794c84ab1d4ef5d114
- moe_route_gated: d97e913d25de671e6243e93a45a7f5210a23673d97ae894f6ef228c59b19b2d5
- joint_selective_pilot: 5d405493b4fc3ed1f33a6caf6d565f286a07f83fd5dac9beae45cd5c15cb9559

## New X01 method-only CPU attempt
Source scripts/r38_r4/x01/joint_selective_pilot.py exact commit31452a3ede03751796f6dee792fa3e2054f98b94 SHA25607a8e70e1a83abd34cb9af8695b5eded2cd67a8094772305bc50c97d0cb366ef. 5 new seeds503/509/521/523/541, 3 constructed regimes, 15 gate fits, 150 updates each, 120 evaluation rows. Train3072/cal4096/test8192 disjoint RNG streams. Frozen width20 residual block, random known-tag memory, one repeated visit, fixed top2 of8 experts with at most one substitution, 12 classes. Eight action subsets incl off. Teacher constructed from the actions, not real translation supervision. Common predictor predicts fix/harm/neutral for seven actions, no eval labels or candidate outputs as inputs. Three policies independently gate, exclusively select one, or choose joint subset, same predictor; all-on and matched random controls. Separate calibration harm<=.25pp and mean action count<=.5; test overlap/shift changes teacher activation distribution. Prior screen: joint adds >=.5pp over best simple policy under shift, disjoint within .5pp exclusive, >=4/5 positive seeds, <=.5pp harm, <=1pp inactive loss, mean actions<=.55, null loss<=.25pp.
| regime | frozen base | independent | exclusive | joint | all on |
|---|---:|---:|---:|---:|---:|
| disjoint |81.531|84.783|85.120|85.115|66.692|
| overlap shift |75.613|76.626|76.523|76.733|68.608|
| null |100|100|100|100|61.880|
Joint overlap shift gain+1.121pp vs baseline, +.107pp vs independent, +.210pp vs exclusive; mean actions .04597 vs .03274 independent/.02849 exclusive. Joint harm .205pp, disjoint .159pp. Both non-null 5/5 positive seeds, no null harm, but incremental improvement below .5pp: FAIL. All-on -14.839/-7.004/-38.120pp. Matched random joint -0.369/-0.149/0pp. This is a deliberately constructed teacher and synthetic mechanism screen; not actual combined model proof. Do not use it to override X01 qualification (at least two actual independently positive mechanisms). One-at-a-time and calibrated abstention preferred for simplicity; exact real mechanism efficacy pending. First tool call had invalid container argument and did not run; corrected tool invocation executed once, no unrecorded optimizer trial.

## V100 actual progress and continuing experience
Readback job_01M9RG4RZK00HS36FYYH6VVRY3 at 20:05:16Z b04 20/36; final job_01M9RGH60500AM9R4V1TZA3XQA at 20:12:04Z 23/36, 11411 MiB,38% GPU utilization, all eight downstream controllers still waiting. Remaining max161 model requests =45 free gen +116 forwards incl conditional. Numeric waiter deadline20:34:32Z still possible defer; no assumed terminal or duplicate dispatch.
Readback job_01M9RGHNVA00718WEHB636J0D3 b04 5 actual completed EOS rows:
| direction/arm | tokens | seconds | SHA256 |
|---|---:|---:|---|
| zh-my BASE |293|1244.252|c0e81a35f039ac050451e7f700878bc6b578c88b7b3af1f35b3054294111da74|
| zh-my NGRAM |293|1242.803|9070bf69fa253d8465838431abafa03ab44d7271f20423c1f3852a4543940c31|
| zh-my HIERARCHICAL |293|1250.462|1e93fd5eb5cf82a49d9b7de4e3c197b6eae79d1d035e598236d36fc721004941|
| my-zh BASE |35|153.481|c988e27b81e2ef93298f74110b1b67ef76a628ab62109467ce5d2f8cd513897b|
| my-zh NGRAM |36|158.002|4dd339756dee999434ed0ab2c27b45b3566150d34960d8deeb0bbdddaf49abd3|
zh-my three preserve major directional/recipient facts; memory arms identical output, small wording variation vs BASE (responsible staff). my-zh BASE and NGRAM change an instruction to completed action (already marked on map), so EOS is not semantic success. HIERARCHICAL reverse still pending; no full batch verdict. 
No new GPU dispatch, no new actual Hy-MT3 training, no DAG closure, no changes to existing qualification, no retry/reroute/delegation of refused specific fit operation. Each next experiment should record objective, frozen controls, exact input/output/code identity, individual evaluated arms, failures (including no-worker or partial), findings/limits, and keep/drop decision. No repeated review gates or speculative experiments for bookkeeping.