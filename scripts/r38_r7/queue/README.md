# R38-R7 queue scripts

The queue scripts as they ran on the V100 on 2026-12-17, each one a transient user unit that
starts the workers of this tree under the shared GPU lease. They are kept as the record of
which script started which batch; a script that changed while it was in use is kept once per
version.

| file | what it ran |
|---|---|
| `a02_queue.sh`, `a02_exact_queue.sh` | the A02 localization and exact-check batches |
| `a03_baseline_queue.sh` | the A03 kvcheck batches v1 and v2 (cached-decoder validation) |
| `b02_queue_cached_generate_superseded.sh` | superseded before any generation: it still issued the cached-decoder generation command |
| `b02_train_queue.sh` | B02 profile v3 and check v1 (the check that ran out of memory) |
| `n01n02_queue.sh` | the N01/N02 full-prefix batches a, b, c and their analysis |
| `l01_queue_not_run.sh` | never started a batch; L01 runs inside the staged queue |
| `fullprefix_queue_v1_ran_pre_stage.sh` | the pre stage: A03 kvcheck v3, S0 on SCREEN-64 |
| `fullprefix_queue_v2_ran_post_stage.sh` | the first B02 stage attempt (stopped after a passed check by a gate line that named the receipt without its version letter) and the post stage up to the native T0 batch |
| `fullprefix_queue_v3.sh` | the B02 stage (training, generation, analysis) and the post stage behind it |
| `fullprefix_queue_v4_base.sh`, `fullprefix_queue_v4_b01.sh` | the base stage (native T1, S1 on SCREEN-64, baseline analysis; its analysis step stopped on a code defect and the result was produced by hand) and the same-state capture with its frozen reading |
| `b02_redo_queue.sh` | the B02 redo: check v4, training v2 of F3 and F4, generation v2 of F0, F3@64 and F4@64; its analysis step stopped on the deployed code and the result was produced by hand at `71cca238` |
| `fullprefix_queue_v5_l01.sh` | the L01 stage after the output-norm correction: check v2 passed; the L4 training v3 failed before its first update on a device mismatch |
| `routed_tokens_queue.sh`, `single_batch_queue.sh` | the routed-token count of the F4 experts |
| `b03_queue.sh` | the B03/B04 candidate stage: the build from a same-state reading, the native screen against N0 and the analysis; takes VERSION, TARGET (both or zh-my), READING_VERSION and the capture commit; v1 stopped in the build, v2 screened E1 and B4, v3 E2 |
| `fullprefix_queue_v6_l01.sh` | the L01 stage again: training v4 for L4 and L3, generation v2, analysis v2 |
| `post_handoff.sh` | stops the post queue between two phases, after the T0 chain receipt is terminal, and hands the GPU to the B02 stage |
| `restart_queues*.sh` | the unit start commands of the earlier queue restarts |

Each stage skips a batch whose chain already ended `CHAIN_TERMINAL` and never replays a failed
identity. The unit names avoid the lease pattern `^r[0-9]+-`. Technical failures and their
lessons: `docs/research/r38-r7/experience/queue-chain-failures-20261217.yaml`.
