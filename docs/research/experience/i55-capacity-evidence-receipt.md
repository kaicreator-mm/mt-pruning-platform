# I55 / EXP-212 — exact historical common-panel capacity and training comparison

**Disposition: COMPLETE_SCOPED_CAPACITY_EVIDENCE_NEW_FULL_MASK_TRANSFER_HYPOTHESIS.** No new native200 inference, training, or model promotion. Historical native200 is used to compare existing measured candidates, not to select individual experts or optimize a new mask.

- Implementation 379eafa4b1d02b5355dad48d7a4fdecfe8aeaaa7; test 8645da421ce658380ba8a63496f8e62db767ab0f. SSH deployment job_01M95MVYXS00QANXRH2YYQ1NNT rc255 banner timeout; probe job_01M95MWZHP004M0TH5GF2Z4ZSB rc255. Local isolated extracted paired/request functions and exact test blob 6c723040a67bfb1f90e0adca7517309dcba100be passed4/4. Recovery probe job_01M95MYYHQ00Z7A705FYB11KP2 rc0, no prior files. Exact deployed full code job_01M95MZJJ000YDE7Q26FRCK2FJ rc0,4/4 tests. CPU-only, lease protected.
- Pinned existing native200 (100/direction) SHA256 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63. 11 historical actual model arms,2200 unique matched outputs,6600 distinct request/response/server.log files; exact serialized request dictionary equal per source across all arms, prompt matches panel, raw response tokens/content match journal. Result dcc59576f1c0a909ff3422cc906d1ea4dffad072cf72e895ad21d5d59334de65. Separate job_01M95N0K5W001E24YGC1M4Y1FW rehashed6600/6600 files and18 pinned result/journal files. No new inference. Resource observed12:24:49Z0MiB all locks free82708328448 bytes.
| Arm | zh-my chrF++ | my-zh chrF++ | zh-my length | my-zh length |
|---|---:|---:|---:|---:|
| robust64_q4 |31.531350|16.652295|10|0|
| primary64_q4 |33.373957|19.140292|9|0|
| early64_q4 |33.949568|18.372016|8|0|
| robust64_mp |31.393046|17.438383|11|0|
| s214_mp |36.787106|18.507605|1|0|
| s250_mp |30.919566|19.519417|12|0|
| fusion |37.110449|19.432519|0|0|
| three64_mp |36.720576|19.102750|2|0|
| swap96_q4 |39.276071|20.840967|0|0|
| distill96_mp |39.357406|20.865896|0|0|
| teacher128_q4 |40.069283|22.135310|0|0|

## Findings and causal limitations
- Primary64 Q4 vs robust64 Q4 corpus delta +1.842607/+2.487997, paired mean sentence delta +1.934860/+1.875731, descriptive bootstrap95 intervals [.582083,3.321474]/[.816839,2.966058]. Same expert count and Q4 type; masks and original physical payload integrity must be verified to isolate. Early64 vs primary64 +.575611/-.768276 corpus, no both-direction gain; three-layer trained transplant vs Fusion -.389874/-.329770. Do not repeat local layer sweeps.
- Same robust64 mask MP vs Q4 -.138304/+.786088, both paired intervals include zero. S214 vs robust MP +5.394060/+1.069222; S250 -.473480/+2.081035. Fusion vs S214 +.323343/+.924915; training can matter strongly, but more steps/data do not guarantee balance. I54 tiny CE failure not proof all training fails.
- K96 Q4 vs robust64 Q4 +7.744721/+4.188672; vs Fusion +2.165622/+1.408448. K96 distill MP vs Fusion +2.246957/+1.433377, paired sentence intervals [.967240,3.071815]/[-.447052,2.925997]. 10 zh-my and15 my-zh teacher-vs-Fusion >=10 sentence-score gaps; K96 Q4 recovers >=10 on6/10 and9/15; K96 distill8/10 and9/15. This is metric opportunity only, not semantic correctness, selection, or inference routing. K96 models miss the my-zh21.135 gate despite zh-my >=39.069; no promotion. Original historical cohorts, runtime/quantization/training/selection differ; speed not matched benchmark. No isolated expert-count causal claim. Descriptive intervals not adjusted for multiplicity.
- New distinct hypothesis: transfer complete fixed historical Primary mask, not a new mask search, while preserving trained Fusion nonrouting tensors; match untrained primary-MP control. Probe job_01M95N3G6Z00SAKH4S3RJYRZ6K rc0 confirmed same766 tensor names,336 precision differences restricted to MP targets; routed expert bank format examples match. Probe job_01M95N54SP00EYQGE2PFVJWW3A verified mask hashes robust b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3, primary 0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc and donor receipt. Probe job_01M95N634C00C6NETJ6J0TCKWD confirmed552 slot changes across47 layers and slot-major routed layout. I56 requires exact full-model pins, common original expert payload equality, all nonrouting Q4 equality, matching routed payloads across robust Q4/MP/Fusion; fail closed if not. New arms no training, evaluate non-native frozen I52 all32; no native200 re-evaluation without semantic benefit and retention. No assumption that trained dense deltas transfer across router masks. Preserve Fusion, I07 blocked, K48 paused.
