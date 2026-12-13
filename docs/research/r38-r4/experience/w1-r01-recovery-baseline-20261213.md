# R38-R4 W1 — R01 recovered deployment and baseline timing

## Actual evidence (2026-12-13)

SSH recovery readback job job_01M9Q1X4W500N9H70E4SMNY3H6 confirmed the previous R01 transport failure created no stage or running worker. No duplicate execution. Fresh deployment job job_01M9Q1ZRSR00XE420W2R4NVKTW EXIT0; controller el03-r38-r4-w1-cache-trace-v1.service invocation 412e10a0d9f54ebe9eb09cb03e19cbe4 active, waiting for M02 and L01 terminal without a GPU lease. Local exact contract and 12/12 CPU analyzer fixtures passed; actual four fit-only technical rows 253/249/227/231 tokens, two modes each, eight bounded diagnostic comparisons, zero training or generation. Source digests and readback are in ../r01/w1-cache-trace-preflight.json. No GPU R01 outcome yet.

Readback job job_01M9Q20KJE002XYVXRVCC4BAWF at 06:39:03 UTC: M02 GPU worker active, BASE both generated and scored, UNIGRAM 4/12 updates, remaining trainable arms not started. L01/R01 controllers waiting. GPU 11529 MiB used, 4616 MiB free, 32% utilization. BASE my-zh sentence chrF++ 32.600972, 13 generated tokens, 61.918 s, EOS yes, digit multiset mismatch flagged; zh-my 23.008377, 137 tokens, 619.153 s, EOS yes, digit flag false. Both uncapped. These are single fit-only samples, not independent quality or semantic judgments; raw texts remain local.

## New experience

1. Distinguish remote transport failure from local execution failure; reconcile actual directory, service and lease before retry. The two existing controllers persisted through SSH loss, and the previous failed R01 transfer did not create a stage. Reuse a single fresh stage and do not duplicate science.
2. Instrumentation itself needs comparison: R01 checks observer versus uninstrumented full and split results, both argmax and .002 error. Only then analyze per-visit differences. Exact order of physical layers and logical visits, route set overlap/weights, full-versus-split, and rewind/replay are separate evidence. Hold an observer-drift case rather than using it to infer a root cause. Recomputed routing margin is shape-sensitive and observational; causal interventions require subsequent evidence.
3. The full-prefix baseline took 681.071 s for 150 generated tokens (approximately .220 tokens/s including measured generation work), with the longer zh-my example accounting for roughly 91% of generation time. This is actual scoped runtime, not a general device benchmark. Do not optimize quality by truncating output, and do not conflate NLL or sample chrF++ with semantic correctness. A verified incremental path would have practical value; prioritize targeted R01 rather than broad repeated precision sweeps.
4. Keep the existing .002 technical threshold, native/product qualification and data authority untouched. R01 does not gate full-prefix research. Separate future semantic review from digit-only diagnostics; no new teacher, POI or protected data admitted. No formal node closure.

## Next

M02 -> L01 -> R01 via local resource-aware sequential controllers. R01 is independent of scientific outcome, waits only for predecessors to stop and checks the shared resource guard. No GPU claim before actual worker admission. Analyze actual completed evidence per direction; T01 and P01 remain independent work, not part of this deployed wave.
