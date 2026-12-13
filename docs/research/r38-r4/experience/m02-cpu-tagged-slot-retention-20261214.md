# R38-R4 M02 CPU-first tagged memory research (2026-12-14)

## Execution and scope
Independent ChatGPT CPU container NumPy 2.3.5; actual scripts ran to completion. No Hy-MT3 model weight access, actual fit source, protected data, or GPU training. Five independent seeds per screen, three constructed regimes (stable context rules, stronger test distribution drift, no context override). Per seed/regime 14,000 train, 6,000 calibration, 12,000 test draws from separate RNG streams; ~12% context keys excluded from train. These are synthetic count memories, not neural Engram training or translation evaluation. 30 distinct seed/regime memory builds, 420,000 training draws; 135 matched evaluated arms (75+60), shared panels within each comparison. No optimizer updates.

## Screen 1: selective memory and backoff
Seeds 307/311/313/317/331, 384 slots, 64 tokens, 12 contexts/classes. Test mean accuracy (%), harm is percentage of all test rows originally correct and changed to wrong:
| Regime | Base | Unigram | Pooled hash | Collision-reject exact | Calibrated selective |
|---|---:|---:|---:|---:|---:|
| stable |71.533|68.143|55.363|75.477|75.610|
| shift |71.243|68.850|53.327|74.690|74.837|
| null |93.365|97.447|56.432|93.945|97.447|
Stable selective harm .235pp vs exact .012pp; gain above exact .133pp. Shift selective +3.593pp vs base, harm .198pp. Stable unseen -0.139pp. All five seeds positive vs base but predeclared comparison to exact requires >=.5pp extra gain OR within .5pp and >=30% harm reduction; FAIL. Do not enlarge unigram fallback search. Source SHA256 e270ea5147a3e0daa0357329d7ba6862d08aa3aa58d2f685e45d4cb6d41ca311; full result SHA256 acfedc93ede7962659b209859a7bc10e229d5ed6ce3b26cd566ef5e4bd0837fc; local session files engram_selective_pilot.py/json.

## Screen 2: fixed-slot exact-tag retention
Independent seeds337/347/349/353/359. Same synthetic geometry, 384 count-vector/tag slots for each arm. Retain highest training-support keys per set; never serve an unmatched tag. One-way collision reject, one-way top1, two-way top2 (primary predeclared), four-way top4 diagnostic. Separate calibration harm<=.5pp selects support/confidence; no test labels in memory or threshold. Temporary exact training counts discarded in deployment representation; fixed payload/tag capacity, not measured actual runtime overhead.
| regime | Base | Reject | Top1 | Top2 | Top4 |
|---|---:|---:|---:|---:|---:|
| stable |70.188|74.207|84.558|86.335|87.407|
| shift |69.342|72.852|81.572|83.112|84.025|
| null |93.523|94.113|95.512|95.775|95.917|
Top2 relative to reject stable +12.128pp, shift +10.260pp, 5/5 seed wins in each; harm .043/.158pp; unseen delta 0 in every regime. Stable tag-hit coverage 14.42% ->57.482%, mean occupied slots112.2->353.0 of384. Predeclared CPU screen PASS; top4 exploratory only. High collision pressure designed into screen, thus does not predict real translation gain. Source SHA256 a9ecd4ae2216bc55012768198b78b92047e763d490cf6c76e1ffb41e777bb325, full result SHA256 4ff7a5e3e1d579da3adf5ca733164516efb5899cea409e0fc9a64bd3b3ea4aac; source commit451fc013eebb079ddbfb7384a54cb37f260247c7. Local session files engram_tagged_slots.py/json.

## Actual Hy-MT3 relevance check and decision
Read existing exported M02 HIERARCHICAL index metadata only (no underlying fit rows). Gateway job_01M9RFHHTG00XW06DM5YQG2P13 exit0, SHA cc1eb078926021fcc2c54b0cd42776af9b982a3d3501a5920813e61fe9414509. Existing four heads (8192,8192,32768,32768 slots) occupancy300/305/733/1295; collision buckets11/6/8/17 (3.67/1.97/1.09/1.31% of occupied); collision-support counts178/128/70/69 of2572 per head. Aggregate42 collision buckets of2633 occupied (1.60%), support445/10288 (4.33%) across heads; these are training-index support counts, not independent probe coverage or realized loss. Current deployed table is very sparse, unlike high-collision synthetic fixture; low source-side ngram support remains the more plausible bottleneck. A change in addresses cannot simply reuse trained table weights without explicit migration/retraining and new qualification. No dispatch based on synthetic pass alone; retain two-way exact-tag retention as a future scaling candidate, revisit when expanded eligible data demonstrates collision pressure or qualified M02 positive candidate. Frozen M03 promotion conditions unchanged; no new DAG nodes, no protected access or retry/reroute/delegation of refused fit binding.
V100 job_01M9RFEK8400TQDZAV6KY282JH 2026-12-13 19:53:09Z: b04 active20/36,11411MiB/37% utilization, eight later controllers waiting, max164 requests remaining (48 free generations +116 forwards conditional); no new GPU dispatch.
Experience: distinguish missing support from collision loss; prioritize measured real bottleneck. Compare identical slot capacity and exact tags before adding ways; use independent calibration and unseen abstention; never treat synthetic count oracle as learned neural memory. Keep negative selective fallback and positive collision-heavy method evidence separately.