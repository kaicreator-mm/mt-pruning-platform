# D04 actual evaluation report (R37.1)

Issue #50, branch `task/r37-d04-r37-1-local`, pack `R37-D04-f4e83f69b065`, base `f4e83f69b06574fe2f992fdc168897b69e172603`, common contract `R37.1-COMMON-RESEARCH-CONTRACT-v1` (SHA256 `9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc`). Role: authorized local implementer on the V100 shared lease (#27). This report records one matched three-arm greedy free-generation evaluation of pure K64 against the frozen thresholds. It is research evidence: not human gold, not a product gate, not a release.

Every table below was printed from the files under `evidence/` by a local script and can be recomputed from them. `evidence/evidence-index.json` holds the SHA256 of each copied file as measured on the host; `evidence/controller-evidence-index.json` lists the files added on the controller side.

## Result at a glance (`evidence/d04-execution-result.json`)

SHA256 `a8e6cd86febd297c203abd979a45e4bbd59f3605abd348130f66adfa0e76ca1f`.

- `status`: `NO_GO`. 294 requests sent and 294 answered, 0 failed attempts: 98 per arm, one session per arm, the same launch in all arms.
- direct versus Fusion: gain FAIL, retention FAIL, semantic FAIL, resource pass.
- donor versus Fusion: FAIL on gain, retention and semantic; donor versus direct: FAIL on gain, retention and semantic.
- `donor_mechanism_proven` False; `product_qualification` NOT_ESTABLISHED; `significance_claim` False.

| comparison | gain (fresh) | retention | semantic | resource | pass | new serious-error rows | material-regression rows | new truncation | abnormal EOS | unresolved HOLD |
|---|---|---|---|---|---|---|---|---|---|---|
| direct vs fusion | FAIL | FAIL | FAIL | pass | FAIL | 3 | 2 | 0 | 0 | 0 |
| donor vs fusion | FAIL | FAIL | FAIL | pass | FAIL | 6 | 3 | 0 | 0 | 0 |
| donor vs direct | FAIL | FAIL | FAIL | pass | FAIL | 4 | 3 | 0 | 0 | 0 |

- direct vs fusion: new serious error ['SNT.141724.3185', 'SNT.79134.5485', 'SNT.74857.15911']; material regression ['SNT.141724.3185', 'SNT.98557.11693']
- donor vs fusion: new serious error ['SNT.49886.13374', 'SNT.79134.5485', 'SNT.85069.11716', 'SNT.88000.443', 'SNT.60981.298', 'SNT.74857.15911']; material regression ['SNT.49886.13374', 'SNT.85069.11716', 'SNT.98557.11693']
- donor vs direct: new serious error ['SNT.49886.13374', 'SNT.85069.11716', 'SNT.88000.443', 'SNT.60981.298']; material regression ['SNT.112703.15029', 'SNT.49886.13374', 'SNT.85069.11716']
- budget bound in the result: GPU 350.041 s of 3600; CPU 206.452 s of 1800; 294 requests of 294; 17 leases counted (the final ledger has 19 releases; see the lease section)

| arm | model sha256 | complete.json sha256 | runs.jsonl sha256 | peak VRAM MiB | exact repeats equal | chrF++ fresh zh-my / fresh my-zh / retention zh-my / retention my-zh |
|---|---|---|---|---|---|---|
| fusion | `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170` | `981c16ab40ea851024cc8b7e02e42ed21f11cd4a3fc0b6117504f47f5d254ce9` | `a759a7bfdba5519c4b2813f4a8bebc6d96f500478a7aa902b6d581e8d5633766` | 11299 | True | 32.4424 / 23.9594 / 35.7202 / 24.9962 |
| direct | `69df1efda44a1d0197b6f2791b860c0874060c278fdbdfe4381a9989db5efe44` | `f94a90f50a12b40b32b83e82eabc3440cd7bca016c32675f382ea42f638238e2` | `9ac5a84e3a5584d4becce994fc514b1b4edb8c9acf33fde5ae6e237faf9b6e8b` | 11299 | True | 32.9820 / 24.1059 / 35.1033 / 24.9327 |
| donor | `d1fba3e3c90903de91ef9f12670478d6a3635ff19ca4dcac446a7455d121e9bd` | `7c78692f9c090b680c396987a4b747f253802a6943b2a8b46413995174cbda05` | `7b6bad041031474465afeb38149e1c51fffcfd831ce373920d348422c6a11451` | 11299 | True | 32.5704 / 24.6180 / 34.5743 / 24.8788 |

Under the frozen thresholds pure K64 shows no advantage over Fusion and the outcome is NO_GO. No parameter sweep, extra training or further export followed.

## What was compared

**Models.** The Fusion anchor named by the contract and the two physical exports of D03; the compatibility gate read the full SHA256 of each file again.

- fusion: path `/home/cc/.cache/mt-pruning/r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf`, sha256 `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`, 11294002976 bytes, full hash re-read True
- direct: path `/home/cc/.cache/mt-pruning/r37-d03-donor-migration-v1/direct/k64-r37.gguf`, sha256 `69df1efda44a1d0197b6f2791b860c0874060c278fdbdfe4381a9989db5efe44`, 11294002976 bytes, full hash re-read True
- donor: path `/home/cc/.cache/mt-pruning/r37-d03-donor-migration-v1/donor/k64-r37.gguf`, sha256 `d1fba3e3c90903de91ef9f12670478d6a3635ff19ca4dcac446a7455d121e9bd`, 11294002976 bytes, full hash re-read True

**Requests.** 96 panel rows in panel order plus the two fixed repeats `SNT.252300.10831` and `SNT.232638.17517`: 98 per arm, the same order and the same request digests in all arms. Each body is the frozen request-spec object (19 parameters, greedy, `n_predict` 640, `cache_prompt` false) plus the prompt token list.

**Compatibility gate** (`evidence/preflight-result.json`, SHA256 `77234508d0b905a9c77c52f67d5efb0e4083b6b350c3bbdbce9fd0f997b1567f`): status PASS; requests verified 96; per model 98; role counts {"fresh_my-zh": 32, "fresh_zh-my": 32, "retention_my-zh": 16, "retention_zh-my": 16}; model_execution NOT_RUN; generation_requests 0.

- versions {"numpy": "2.2.6", "sacrebleu": "2.6.0", "tokenizers": "0.22.2", "transformers": "5.12.1"}; python 3.10.20
- requests.jsonl `db2ad2602d0368b02edc5ef3314c45f4adfb84ac50c60402231a1cc519d3269c`; references.json `aa93f4a3d855a0387999890f2540d007d7a4a5704a3689ee5b01f7abcfa2a9bf`
- ALT archive `05f7b31b517d4c4e074bb7fb57277758c0e3e15d1ad9cfc5727e9bce79b07bbd` (`evidence/prepare.log`)
- native runtime hashes 9; llama-server `5cb0f99a3dd420ef804ce570c76a2e47226497a66f49ec6a3a123753577855cf`; profile {"batch": 512, "context": 2048, "extra_args": [], "n_cpu_moe": 0}

**Launch.** Every arm ran under this command, with only the model path and the port differing:

`/home/cc/.cache/mt-pruning/r28-flex/build/bin/llama-server --model <path> --n-gpu-layers 99 --n-cpu-moe 0 --ctx-size 2048 --batch-size 512 --threads 16 --parallel 1 --cache-type-k f16 --cache-type-v f16 --no-warmup --host 127.0.0.1 --port <port> --log-verbosity 2147483647 --temp 0 --top-k 1 --top-p 1 --seed 0 --n-predict 640`

It is the command recorded for the same anchor by the R34 native evaluation (`evidence/launch-reference.json`: run-plan `a60b5ab7e074167f6d98ad18101c39ba2da6f3f044824ae1721543a47b729279`, driver `cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71`, R34 props `total_slots` 1) and it carries exactly the flags `scripts/r34/verify-d03-native200.py` checks. The frozen profile object is the R34 plan's model entry; its `extra_args` names additions to that base command, and there are none. In every arm the server reported `n_slots = 1, n_ctx_slot = 2048, kv_unified = 'false'` and 16 threads (`evidence/<arm>/server-summary.json`). The scorer refused anything else: it requires the three recorded commands to be identical without the model path and the port, one slot per session, the profile's context, batch and n_cpu_moe, and no warmup.

**Generation** (`evidence/<arm>/complete.json`, `runs.jsonl`, `sessions.jsonl`).

| arm | requests | failed attempts | sessions | output tokens | decode tok/s | prefill ms/token | peak VRAM MiB | wall s | finish | flags | exact repeats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fusion | 98 | 0 | 1 | 10262 | 114.114 | 0.46037 | 11299 | 110.68 | {"eos": 98} | {"degenerate_repetition": 48} | True |
| direct | 98 | 0 | 1 | 10148 | 113.913 | 0.46412 | 11299 | 113.85 | {"eos": 98} | {"degenerate_repetition": 48} | True |
| donor | 98 | 0 | 1 | 10169 | 111.662 | 0.47383 | 11299 | 113.26 | {"eos": 98} | {"degenerate_repetition": 48} | True |

- fusion: stop types {'eos': 98}; truncated 0; empty 0; cache_n {0: 98}; tokens_evaluated equals prompt_n True; prompt tokens 16426; longest output 451 tokens; repeats equal in text and tokens True
- direct: stop types {'eos': 98}; truncated 0; empty 0; cache_n {0: 98}; tokens_evaluated equals prompt_n True; prompt tokens 16426; longest output 451 tokens; repeats equal in text and tokens True
- donor: stop types {'eos': 98}; truncated 0; empty 0; cache_n {0: 98}; tokens_evaluated equals prompt_n True; prompt tokens 16426; longest output 486 tokens; repeats equal in text and tokens True
- same request order in all arms: True; journal request digests equal requests.jsonl in all arms: True

At run time the generator held every response to the server's own account of its request: the model path and the 17 sampling values of the body echoed in `generation_settings`, `tokens_evaluated` equal to `prompt_n` equal to the prompt length, `cache_n` 0 (no cached prompt token reused) and `tokens_predicted` equal to the returned tokens. A response failing that check would have been persisted, written to `failures.jsonl` and stopped the arm; none did, and no `failures.jsonl` exists. The three arms produced different text on a majority of rows, so the comparison is not between identical outputs:

- fusion vs direct: 63 of 96 rows differ in text; by role {"fresh_my-zh": 21, "fresh_zh-my": 23, "retention_my-zh": 7, "retention_zh-my": 12}
- fusion vs donor: 62 of 96 rows differ in text; by role {"fresh_my-zh": 20, "fresh_zh-my": 21, "retention_my-zh": 8, "retention_zh-my": 13}
- direct vs donor: 50 of 96 rows differ in text; by role {"fresh_my-zh": 17, "fresh_zh-my": 16, "retention_my-zh": 7, "retention_zh-my": 10}
- identical in all three arms: 25 of 96

The Fusion arm ran at 114.114 tok/s under the same launch and log level as the R34 baseline of the same anchor, whose journal aggregates to 112.340 tok/s over 202 requests (`evidence/r34-baseline-rate.json`).

## Scores and the frozen gates (`evidence/score-result.json`)

SHA256 `0eb90baac1f1e320aa137cfa89a84012f5e36040d9e94a2494da6383b3e1bbf4`. Status `SCORED_PENDING_INDEPENDENT_BLINDED_SEMANTIC_REVIEW`, as the scorer leaves it before the review is bound.

| arm | fresh_zh-my | fresh_my-zh | retention_zh-my | retention_my-zh |
|---|---|---|---|---|
| fusion | 32.4424 | 23.9594 | 35.7202 | 24.9962 |
| direct | 32.9820 | 24.1059 | 35.1033 | 24.9327 |
| donor | 32.5704 | 24.6180 | 34.5743 | 24.8788 |

| comparison | role | n | control | candidate | delta | 95% interval low | high |
|---|---|---|---|---|---|---|---|
| direct vs fusion | fresh_zh-my | 32 | 32.4424 | 32.9820 | +0.5397 | -0.2205 | +1.3985 |
| direct vs fusion | fresh_my-zh | 32 | 23.9594 | 24.1059 | +0.1465 | -0.7264 | +0.9683 |
| direct vs fusion | retention_zh-my | 16 | 35.7202 | 35.1033 | -0.6168 | -2.0524 | +0.5577 |
| direct vs fusion | retention_my-zh | 16 | 24.9962 | 24.9327 | -0.0634 | -0.5457 | +0.4454 |
| donor vs fusion | fresh_zh-my | 32 | 32.4424 | 32.5704 | +0.1280 | -0.3952 | +0.6912 |
| donor vs fusion | fresh_my-zh | 32 | 23.9594 | 24.6180 | +0.6586 | -0.0921 | +1.4881 |
| donor vs fusion | retention_zh-my | 16 | 35.7202 | 34.5743 | -1.1459 | -2.5310 | +0.0381 |
| donor vs fusion | retention_my-zh | 16 | 24.9962 | 24.8788 | -0.1174 | -1.3429 | +1.0125 |
| donor vs direct | fresh_zh-my | 32 | 32.9820 | 32.5704 | -0.4116 | -1.0566 | +0.1660 |
| donor vs direct | fresh_my-zh | 32 | 24.1059 | 24.6180 | +0.5121 | -0.1475 | +1.2926 |
| donor vs direct | retention_zh-my | 16 | 35.1033 | 34.5743 | -0.5290 | -1.0697 | -0.1463 |
| donor vs direct | retention_my-zh | 16 | 24.9327 | 24.8788 | -0.0539 | -1.3703 | +0.9938 |

- bootstrap: 2000 resamples, seed 127, `random.Random(seed).choices(range(n), k=n)` reset for every role and comparison, as frozen
- gain gate (both fresh deltas at least 0 and at least one at least +1): met by none of the three comparisons; the largest fresh delta is +0.6586
- retention gate (both retention deltas at least 0): met by none; all six retention deltas are negative
- eleven of the twelve intervals include zero; the twelfth, donor versus direct on retention_zh-my, lies below it. The contract allows no significance claim and none is made; the intervals are recorded as computed
- mechanical: {"all_exact_repeats_equal": true, "gain": {"direct_vs_fusion": false, "donor_vs_direct": false, "donor_vs_fusion": false}, "new_flag_ids_vs_fusion": [], "resource": {"direct": true, "donor": true, "fusion": true}, "retention": {"direct_vs_fusion": false, "donor_vs_direct": false, "donor_vs_fusion": false}}

| arm | decode tok/s | relative to Fusion (min 0.95) | prefill ms/token | relative to Fusion (max 1.10) | peak VRAM MiB (max 16384) | bytes (max 11294002976) | pass |
|---|---|---|---|---|---|---|---|
| fusion | 114.114 | 1.0000 | 0.46037 | 1.0000 | 11299 | 11294002976 | pass |
| direct | 113.913 | 0.9982 | 0.46412 | 1.0081 | 11299 | 11294002976 | pass |
| donor | 111.662 | 0.9785 | 0.47383 | 1.0292 | 11299 | 11294002976 | pass |

## Blinded source-fact review (`evidence/review/`, `evidence/review-process.json`, `evidence/reviewer-competence-pilot.json`)

The semantic gate is defined by six rules fixed before any output existed: a new serious error in the candidate where the control has none, a control-adequate output replaced by an inadequate one, a candidate cut at the 640-token limit where the control ended at EOS, an empty or degenerate EOS output the control does not have, and an unresolved HOLD where the two outputs differ; each needs zero rows.

**Reviewer choice.** Before any evaluation output was judged, two agent types were given two short competence tests on six sentences composed by the implementer (not from the panel or the corpus), each containing one deliberate entity, quantity, negation, unit or date error. Both answered all adequacy judgments correctly in both tests and reported no HOLD (`evidence/reviewer-competence-pilot.json`). The `kimi-executor` type was chosen for all four groups because it performed equally and comes from a different model family than the implementer session.

**Process.** Four packets (one per role group, 32 / 32 / 16 / 16 rows) were built on the host with labels M1, M2, M3 mapped per group from a fixed seed; the mapping stayed on the host and never entered the reviewers' directory. Four reviewers, each in a fresh context, read only their packet and wrote one verdict file. The packets' digests are the same before and after; only the four verdict files were added. Each verdict file was checked for the packet's row ids in order, exactly three labels per row and zero HOLD.

| role | rows | outputs judged | adequate | with a serious error | HOLD | serious by category |
|---|---|---|---|---|---|---|
| fresh_zh-my | 32 | 96 | 55 | 41 | 0 | {"entity": 9, "fact": 2, "quantity": 27, "role": 3} |
| fresh_my-zh | 32 | 96 | 56 | 48 | 0 | {"entity": 16, "fact": 14, "quantity": 21, "role": 3} |
| retention_zh-my | 16 | 48 | 44 | 4 | 0 | {"fact": 1, "quantity": 3} |
| retention_my-zh | 16 | 48 | 17 | 31 | 0 | {"entity": 10, "fact": 3, "quantity": 25} |

Labels resolved with `blinding.json` after the verdicts were final (adequate / with a serious error):

| role | fusion | direct | donor |
|---|---|---|---|
| fresh_zh-my | 18 / 14 | 19 / 14 | 18 / 13 |
| fresh_my-zh | 19 / 16 | 19 / 15 | 18 / 17 |
| retention_zh-my | 14 / 1 | 15 / 1 | 15 / 2 |
| retention_my-zh | 5 / 11 | 6 / 10 | 6 / 10 |

- the three arms are judged alike inside every group: no arm separates from Fusion on adequacy or on serious errors
- serious errors concentrate in quantities: 27 of the 41 flagged outputs in fresh_zh-my and 25 of the 31 in retention_my-zh carry the quantity category; in the rows sampled by the controller these were wrong numbers in the output (for example 23,000 seats rendered as a seven-digit figure, 1,800 as 8,000 or 800, 30 million gallons as 3 million)
- the gate nevertheless fails: with 63 of 96 rows differing between Fusion and direct, rows where one output has a serious error and the other none do occur (3, 6 and 4), as do material regressions (2, 3 and 3); there was no truncation, no abnormal EOS and no HOLD

Reviewer receipts as delivered (`evidence/review/*-reviewer-receipt.txt`):

- fresh_zh-my: `3f2b6d877809892baa04d716012562d299478515ca85fd5bf89008c0bc7cf6eb` | LAUNCH=ZCode Agent tool, kimi-executor subagent, fresh context, blinded | MODEL=kimi-for-coding | PROVIDER=UNKNOWN | REVIEWED_AT=2026-12-08T00:00:00Z | ROWS=32
- fresh_my-zh: `5a5275acf0326f9e368f3af9f225e09b22bf25a4267b369cdb3062aa3181f415` | LAUNCH=ZCode Agent tool, kimi-executor subagent, fresh context, blinded | MODEL=a30b918e-b92c-4f89-8246-affac11c5644/kimi-for-coding | PROVIDER=UNKNOWN | REVIEWED_AT=2026-12-08T11:09:58Z | ROWS=32
- retention_zh-my: `7466347105e4e3eddf3aad6b6cbe7d576cfbfd320825666fb8bdbfb2e1cf8cc0` | LAUNCH=ZCode Agent tool, kimi-executor subagent, fresh context, blinded | MODEL=kimi-for-coding | PROVIDER=UNKNOWN | REVIEWED_AT=2026-12-08T11:09:38Z | ROWS=16
- retention_my-zh: `75df4594c5881d8e54a9df10ff76b13e8d15da4f4fef069d5935b2fbfc135c01` | LAUNCH=ZCode Agent tool, kimi-executor subagent, fresh context, blinded | MODEL=a30b918e-b92c-4f89-8246-affac11c5644/kimi-for-coding | PROVIDER=UNKNOWN | REVIEWED_AT=2026-12-08T11:09:05Z | ROWS=16

Disclosures on the review:

- The controller was not blinded and judged nothing. After the verdict files were final it read six rows of one group against the packet text: in five the flags rest on differences visible in the outputs; in the sixth (SNT.23287.11543) the flagged phrase differs from the other outputs and the reference, but the controller cannot independently confirm the Burmese reading. In SNT.10596.14271 one note misstates a number (it calls an output's first number 2,300,000 where the output reads 23,000); that output's other two numbers are wrong, so its quantity flag stands. No verdict was altered, re-requested or re-judged.
- The fresh_zh-my reviewer reported `REVIEWED_AT=2026-12-08T00:00:00Z`, a placeholder; its verdict file carries the modification time 19:09 local (11:09 UTC).
- The reviewers' internal tool calls were not inspected. The harness reported three or four tool uses per reviewer; the directory held only the packets before and the packets plus four verdict files after.
- The pilot sentences were written by the implementer, not a native speaker, and show only basic reading ability. The verdicts are one model's reading, not a human evaluation.

## Corrections, failed attempts and disclosures

All fixes were made before the request that produced them, and every one of the 294 answers was produced by one source state, `b088ac5914ceb0ebff3613d8e72b46719d8b2e84` bound at `7d0d03648f6316c353acf8564d18380a7884e782`.

1. Three defects found by the unit and synthetic tests on the host during bring-up, before any request: the end-to-end test located the contract through a fixed repository depth that does not exist in the deployed layout (`2a7b12f`); the scorer read the reference and source digests from journal records, which never carry them (`6dcbb5d`); and two comprehensions iterated the (record, request) pairs as records (`ae06c62`). By timing, each of the three rc 1 bootstrap leases at 09:07, 09:11 and 09:12 UTC precedes one of these commits. Their console logs were overwritten by later bootstrap runs, which write `bootstrap.log` and `test.log` anew each time.
2. The compatibility gate compared the request-spec file with the contract's request object, which also carries two descriptive fields that are never sent (`context`, `greedy`). The gate stopped before any request was sent; `53050aa` requires those two fields exactly and every sent parameter to equal the request spec.
3. The isolated venv lacked Jinja2, which the chat-template rendering needs; the gate stopped again before any request. Jinja2 3.1.6 and MarkupSafe 3.0.3, the versions of the validated training environment, were installed and recorded (`pip-freeze.txt`, 38 lines before, 40 after).
4. **Launch profile.** The first Fusion launch (lease `lease-20261208T092505Z-179688`, rc 1, 10.2 s) stopped at the generator's own readiness check before any request was sent. The server had been started with only the context and batch flags, so it opened four slots with a unified cache, and the profile item n_cpu_moe was not on the command line. The cause was the generator, not the profile: the R34 plan's model entry defines the profile and the driver's base command supplies the rest. `b088ac59` builds exactly that command, adds a test that compares it with the command recorded for the anchor and with the flags the repository's verifier demands, and binds every response to its request. Raw response bytes are now persisted before they are judged, a failed check is written to `failures.jsonl`, and an orphaned response must pass the same check before adoption. Evidence: `evidence/fusion-attempt1.log` and the first session in `evidence/fusion/server-summary.json` (`n_slots = 4`, `kv_unified = 'true'`, 8 threads). The corrected launch is the `n_slots = 1` session in the same file.
5. The execution contract's sentence about the launch was corrected in the same commit: its parenthetical about the server's internal warmup was the implementer's own gloss, not dispatcher text, and did not describe the R34 launch.
6. Unit tests: 28 after the launch fix (`evidence/test.log`, and `evidence/test-r6-staging.log` from the pre-bind run on the same blobs). The preserved log of the earlier bootstrap at 09:21:53 UTC shows 22 (`evidence/test-r1.log`); the commit of the first bound state reports 20.
7. The batch name `r37-d04-bootstrap-r2` was used twice (09:11:37 and 10:58:57 UTC). The lease table tells them apart by lease unit.
8. Read-only inspections on the host ran outside leases: the 202 recorded R34 responses, the R34 run plan and props, the shared ledger and the D04 journals between leases were read to validate code and to write this report. They executed no model. Two short-lived directories (`_staging` for the pre-bind test run, `_offline_journal_probe`) were created under the work directory and removed.
9. The degenerate-repetition flag does not discriminate Burmese output. Its rule (at least 16 tokens and fewer than half distinct) fires on 47 of the 96 unique rows in every arm, all Burmese outputs, whose mean share of distinct tokens is about 0.31 against about 0.94 for Chinese outputs. The flagged row sets are identical in the three arms, so it produced no new flag against Fusion and no gate row; but as a guard against degenerate Burmese output it is inert, and the blinded adequacy judgments are the effective check there.

| arm | flagged rows by role (of 96 unique rows) | mean share of distinct tokens, zh-my outputs | my-zh outputs |
|---|---|---|---|
| fusion | {"fresh_zh-my": 31, "retention_zh-my": 16} | 0.3093 | 0.9344 |
| direct | {"fresh_zh-my": 31, "retention_zh-my": 16} | 0.3161 | 0.9371 |
| donor | {"fresh_zh-my": 31, "retention_zh-my": 16} | 0.3137 | 0.9393 |

10. No sample, checkpoint, metric, threshold or plan changed after any output existed. The launch correction was made after the compatibility gate had passed and before the first request was answered; the panel (`daa1595d7ccea6ea2ba548aafcf09d702d1ae59c6a5cd10982b9e679b7294119`), the request spec and the three models were the same from the gate to the last answer. The rejected interim panel was never used.

GitHub trail on #50: dispatch `7512074863`, claim `7512097505`, pack current `7512098589` and `7514786465`, progress receipts `7514837208` and `7515027010`.

## Evidence

Host `cc@192.168.100.200` (Tesla V100-SXM2-16GB); persistent work directory `/home/cc/.cache/mt-pruning/r37-d04-matched-eval-v1` (never `/tmp`). 65 files, 1,477,524 bytes, are committed under `evidence/`.

- Committed as copied from the host: the compatibility gate result, the request list and references, the score result and the execution result, the phase logs, per arm the completion record, the journal, the session record and the server properties, the four packets, the four verdict files and the reviewer receipts. Each of the 55 files listed in `evidence/evidence-index.json` was checked against its host digest after the copy.
- Raw request and response bytes: `evidence/<arm>/raw-requests.tar.gz`, 196 members per arm with their digests in `raw-requests-index.json`. On the local copy every member was compared with the index and every response with the digest recorded in the journal: 98 of 98 per arm, and 98 of 98 request digests against `requests.jsonl`.
- fusion: archive sha256 `e5d205e28b93802df775113c249448bfa5baf18b7b90c3fa92fa619d7d2c0589`, 66345 bytes
- direct: archive sha256 `f01b1059350006a95a94e6d760e2815bd06383d0c0e9a0b253cafa65b7f89c0c`, 66372 bytes
- donor: archive sha256 `21a69333958dc8ce811c3322a521b733a18859792f1440e6e46f8f2404d68750`, 66342 bytes
- The full server logs (maximum verbosity) stay on the host; each is represented by `evidence/<arm>/server-summary.json` with its digest, size, line census by level and key lines: fusion 13981736 bytes, sha256 `96ee5024594d2f1be3a70fed4a482da6d14105e5f865bddd70b644f992abd725`; direct 13854378 bytes, `4f0550c3fe3e1717ca2979f6b9a8b4d73d1489ab6ecf622aad58f60b11ea6d50`; donor 13877423 bytes, `7ca60af84f5e234a8cdf058dda9484f39e87855c5b518d228850bd18ddcf932a`. No error-level line was written; the warning lines are the server's key-less local setup, the model's tokenizer note and, in the failed first launch only, two notes about an unsupported fused attention path.
- Controller-side records: `reviewer-competence-pilot.json`, `review-process.json`, the four reviewer prompts, `lease-history-final.jsonl` and `r34-baseline-rate.json` (the aggregate rate of the R34 baseline journal).
- `bootstrap-r1.log` and `test-r1.log` are the logs of the 09:21:53 UTC bootstrap (22 tests, source archive `ccc115236cb324677f7cab99e31f487b2951031ce6f73e1d3811daa5e863d388`); `bootstrap.log` and `test.log` are those of the 10:58:57 UTC bootstrap (28 tests, source archive `1ba3bbfa71049bb617f00b88663977073f1d99793db5587d372edbcdcd872546`).

Sources deployed in `operator/` at generation time, from `evidence/evidence-index.json`; each equals the pack binding for `b088ac5914ceb0ebff3613d8e72b46719d8b2e84`:

| file | deployed on host | bound in the pack |
|---|---|---|
| `prepare.py` | `414bb66721cbd4306eb5845a3f2b614a402a7841c1e363e601a57bea962255fe` | same |
| `generate.py` | `792bf8657f3ca9e03080fe817f5ca7296717bf28a23a4f1434c38cd6c0205ed1` | same |
| `score.py` | `c235ab623edd570fc0c3bccc1796b97248daeef324e75f6595e1412dae901442` | same |
| `review.py` | `7b6274df11a7694d06d5bd16f7b8917cdd5b4ccdf23ce1cb6a60c759a219ee8f` | same |
| `run_phase.sh` | `44b6b6698657a07403ebecc4af56d43084b403e2049357be3eae0244ffb94cdc` | same |
| `test_d04.py` | `2700699b030b8fc62316217003f42cc138458d71de9498e71d32cf2130bd5063` | same |

## Lease timeline and budget (`evidence/lease-history.jsonl`, `evidence/lease-history-final.jsonl`)

Verbatim rows of this holder and project in the shared ledger, 38 rows, 19 releases; first row 2026-12-08T09:07:41Z, last row 2026-12-08T11:12:04Z.

| batch | kind | lease unit | acquired (UTC) | released (UTC) | rc | held s |
|---|---|---|---|---|---|---|
| r37-d04-bootstrap | cpu | `lease-20261208T090741Z-165626` | 09:07:41 | 09:10:01 | 1 | 140.3 |
| r37-d04-bootstrap-r2 | cpu | `lease-20261208T091137Z-168829` | 09:11:37 | 09:11:39 | 1 | 2.1 |
| r37-d04-bootstrap-r3 | cpu | `lease-20261208T091248Z-170812` | 09:12:48 | 09:12:50 | 1 | 2.1 |
| r37-d04-bootstrap-r4 | cpu | `lease-20261208T091432Z-171762` | 09:14:32 | 09:14:36 | 0 | 4.2 |
| r37-d04-prepare | cpu | `lease-20261208T091722Z-173527` | 09:17:22 | 09:17:23 | 1 | 1.0 |
| r37-d04-bootstrap-r5 | cpu | `lease-20261208T092153Z-177967` | 09:21:53 | 09:21:58 | 0 | 4.2 |
| r37-d04-prepare-r2 | cpu | `lease-20261208T092158Z-178157` | 09:21:58 | 09:22:00 | 1 | 2.1 |
| r37-d04-venv-jinja2 | cpu | `lease-20261208T092323Z-178851` | 09:23:23 | 09:23:29 | 0 | 5.9 |
| r37-d04-prepare-r3 | cpu | `lease-20261208T092329Z-179000` | 09:23:29 | 09:24:02 | 0 | 33.5 |
| r37-d04-fusion | gpu | `lease-20261208T092505Z-179688` | 09:25:05 | 09:25:15 | 1 | 10.2 |
| r37-d04-test-r6 | cpu | `lease-20261208T105747Z-207550` | 10:57:48 | 10:57:51 | 0 | 3.2 |
| r37-d04-bootstrap-r2 | cpu | `lease-20261208T105857Z-208168` | 10:58:57 | 10:59:02 | 0 | 4.4 |
| r37-d04-fusion-r2 | gpu | `lease-20261208T105915Z-208477` | 10:59:15 | 11:01:06 | 0 | 111.1 |
| r37-d04-direct | gpu | `lease-20261208T110120Z-210075` | 11:01:20 | 11:03:15 | 0 | 114.4 |
| r37-d04-donor | gpu | `lease-20261208T110315Z-211331` | 11:03:15 | 11:05:09 | 0 | 114.4 |
| r37-d04-score | cpu | `lease-20261208T110613Z-212765` | 11:06:13 | 11:06:15 | 0 | 2.1 |
| r37-d04-packet | cpu | `lease-20261208T110658Z-213089` | 11:06:58 | 11:06:59 | 0 | 1.1 |
| r37-d04-finalize | cpu | `lease-20261208T111143Z-214318` | 11:11:43 | 11:11:45 | 0 | 1.7 |
| r37-d04-collect | cpu | `lease-20261208T111203Z-214596` | 11:12:03 | 11:12:04 | 0 | 1.1 |

- totals: GPU 350.041 s (5.834 min) of 3600 s; CPU 209.202 s (3.487 min) of 1800 s; longest lease 140.305 s; releases with a non-zero rc 6 of 19
- the four GPU leases: r37-d04-fusion rc 1 10.219 s; r37-d04-fusion-r2 rc 0 111.083 s; r37-d04-direct rc 0 114.355 s; r37-d04-donor rc 0 114.384 s. No GPU lease exceeded 20 minutes; peak VRAM reported by the generator was 11299 MiB in every arm (ceiling 16384)
- the execution result bound its budget before the release rows of its own lease and of the collection lease existed (17 leases, CPU 206.452 s); the table above is the complete ledger
- 294 new free-generation requests of the 294 allowed; 3 arms of 3
- every D04 ledger row is readable. The shared ledger still carries the 646-byte NUL run left by the 2026-12-07 power outage, recorded in the D03 report; it was not modified

## Limits and what this result does not say

- One model reviewed each group. The verdicts are a machine reading of source fidelity, supported by a small competence pilot and a six-row controller check, not a human evaluation.
- 32 and 16 rows per role give wide intervals. NO_GO states that the frozen thresholds were not met on this panel with these 11-update adapters; it does not state that the arms are equivalent, nor what more training would do. No sweep, extra training or further export is part of this task.
- The Fusion anchor itself is judged to introduce serious errors, mostly wrong quantities, in a large share of its outputs under this review. That is a property of the K64 Fusion baseline on this panel and is the same in all three arms.
- chrF++ is computed against one reference translation per row.
- Research evidence only. No human gold, no product qualification, no proven donor mechanism, no release. Outputs were not reused for training or tuning.
- Not run: human review, any language pair other than zh-my, K48 or K32, N02.
