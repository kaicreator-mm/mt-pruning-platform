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
| `post_handoff.sh` | stops the post queue between two phases, after the T0 chain receipt is terminal, and hands the GPU to the B02 stage |
| `restart_queues*.sh` | the unit start commands of the earlier queue restarts |

Each stage skips a batch whose chain already ended `CHAIN_TERMINAL` and never replays a failed
identity. The unit names avoid the lease pattern `^r[0-9]+-`. Technical failures and their
lessons: `docs/research/r38-r7/experience/queue-chain-failures-20261217.yaml`.
