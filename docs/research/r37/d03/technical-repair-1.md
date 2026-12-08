# D03 technical repair 1: expert-bank geometry in the native verifier

Recorded by the local implementer. This is the only source change made after training started. It changes a verification script; no training, plan, data, checkpoint or exported model was touched.

## What happened

After both CPU exports succeeded (`r37-d03-export-direct` rc0 at 06:58:49 UTC, `r37-d03-export-donor` rc0 at 07:00:14 UTC), the first native verification of each arm stopped with an assertion before `llama-server` was started:

- `r37-d03-native-direct`, lease `lease-20261208T070132Z-102276`, rc1 after 14.3 s.
- `r37-d03-native-donor`, lease `lease-20261208T070147Z-102466`, rc1 after 13.3 s.
- Both logs end with `AssertionError: (1, 'gate', (64, 768, 1152))` (`evidence/native-direct.log`, `evidence/native-donor.log` keep the failed attempt and the passing rerun).
- The terminal verifier then failed on the missing `native-result.json` (`r37-d03-verify`, rc1 after 1.1 s).

## Root cause

`native_verify.py` compared every expert bank with three constants, `BANK_SHAPES`, that I wrote from memory as `(64, 768, 2048)` and `(64, 2048, 768)`. They were wrong. The preflight never exercises this check, and the unit test only re-asserted the same constants, so nothing contradicted them until the verifier ran.

## Facts read from the frozen anchor

Read with the pinned `gguf-py` from the anchor `k64-q4mp.gguf` (SHA256 `a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`) and from both exports:

- GGUF architecture `hy_v3`: `block_count` 48, `expert_count` 64, `expert_used_count` 8.
- `ffn_gate_exps` and `ffn_up_exps`: `(64, 768, 1152)` on 47 layers.
- `ffn_down_exps`: `(64, 2048, 630)` on 23 layers and `(64, 2048, 432)` on 24 layers.
- The anchor and both exports agree tensor by tensor on all of these, and carry the same hyperparameters.

So the exported models were correct and the verifier was wrong.

## The change

Commit `ce8d2b67fa5a136aa093eee2691af200ba988f6c`, bound in the pack by commit `71e5566`.

| file | before | after |
|---|---|---|
| `scripts/r37/donor_migration/native_verify.py` | `02ec2b215afc8954fd7bcf4a47d70f958623a9a4299ca526d3768036a906567c` | `864ec3b9fab35135801c9d4f408b896f2d24ea5b0aff3eca8bd076ba5ed208c7` |
| `tests/r37/test_donor_migration.py` | `2f61be113775722496f5395c9c3dce25b94a6c3d7885aac4c13fc047f87cb4ff` | `763d7a23fa0ae8129f5ece95f79505a078387a1e61284c44209f5ff009f99c69` |

- The verifier now reads the anchor (SHA256 re-verified, and required to equal the export's `anchor_sha256`), requires every expert bank of the export to equal the anchor's bank with the 64 experts on axis 0, and reads block count, expert count and experts used from the GGUF metadata itself, requiring them to equal the anchor and the contract.
- The receipt records the measured bank shapes and architecture instead of constants.
- The constant-repeating test was replaced by four tests: matching banks pass; a bank that drifts from the anchor or goes missing fails; experts off axis 0 fail; architecture comes from the metadata. 13 tests pass.

Unchanged: `train.py` `dcf4fd098ff91ecb48ef1e26977d5b22a4538f6aaab534f35d3a03ad2e4b0824`, `export.py` `e8a45c4caa29f0c152c2a852714c306f52930439deb1a38fb8cf19ebfb6ae9e5`, `fit_plan.py`, `run_phase.sh`, `verify_terminal.py`; every checkpoint; both exported models (`69df1efd…`, `d1fba3e3…`). Nothing was retrained, re-exported or resampled, and no budget, loss, rank, layer or schedule was changed.

## Rerun

| phase | lease | rc | held s |
|---|---|---|---|
| `r37-d03-native-direct-r2` | `lease-20261208T071058Z-104125` | 0 | 29.0 |
| `r37-d03-native-donor-r2` | `lease-20261208T071127Z-104447` | 0 | 33.5 |
| `r37-d03-verify-r2` | `lease-20261208T071201Z-104746` | 0 | 1.1 |

Cost of the repair: 27.6 s of GPU wall for the two failed attempts and 1.1 s of CPU wall for the failed verifier; both are inside the totals in `execution-report.md`.
