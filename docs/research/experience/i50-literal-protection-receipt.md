# I50 / EXP-202–203 — literal protection, actual paired terminal

**Disposition:** COMPLETE_SCOPED_LITERAL_VALUE_RECOVERY_POSITIVE_RETENTION_FAIL_NO_PROMOTION. I49 identified ordinary fact/term loss. Test one distinct deployable input/output mechanism, not another L41 intervention, digit normalization, post-hoc value guessing or model training.

## Implementation and execution
- Frozen Fusion SHA256 a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170; unchanged greedy runtime. Source-only explicit Arabic/Myanmar digits and hyphenated codes; numbered markers, restore only exactly once in order and EOS, otherwise raw baseline. No reference used to decide restoration. Scope excludes spelled-out quantities and attached codes such as MU2031; marker integrity is not semantic fidelity.
- Module final commit 6f36261f94291bb4702384fe0a961f59baa4c963 blob c3aa4b2569fc67c1ce852f328ae6fa0ef3ce1fd9; tests 0ab85aa48a1ccf4866ac3d9d8ae2abf1d2f65419 blob 7c656c2e7219eb2f7b44adca48f8efc025836bc8; paired driver 6ab7c49fc2951a3e746eaa7b4e21c9912fdb172c blob be7ee12ea456a54b6999b8bae5c923299d0defc4; exact controller 1df6805068f8daed380f85d278ee649a2f86bb9e.
- Initial local 6/6 tests, adversarial probe found malformed residual markers could pass. Fixed residual guard, 8/8 local and exact deployed tests including 1,000 seeded round trips and 4,000 mutation checks. First dispatch job_01M9548TS300AET4VE3XKAF7B1 rc255 reverse SSH connection reset; read-only probe job_01M954AAHD00EHQQX4K3Z9QKP3 rc255 banner timeout. No actual model result or remote deployment observed for failed dispatch. Rechecked recovered SSH/locks job_01M954F5W100193GSNAQXS9NCC, then re-dispatched only once.
- Actual job_01M954GN9000QXCPBQ3QK0TQPF rc0 for exact deployed tests, prepare, plan, GPU, analysis. Panel SHA256 8c94554c77e3d203c3c0f094f909f285fd4c59f773d0a907667af7d630e0a110; pairs af99adb756eaabe777c8f3f7342cc704601e5463d4a060e9038b2cb01f71bc54; eval-plan dbef6ab2629ee292df775e48e882e20cb411c53fbd7c3e8b45b0cb712e0216e0. 12 pairs, 6 per direction; four I49 exposed anchors, eight additional source-only selected TRAIN sources with no observed prior R32 free-generation ID; protected dev/native/I49 source exclusions and additional near-duplicate check, not independent evaluation. All raw and marked EOS, 24 unique forwards plus two determinism witnesses. 23 protected literal occurrences, 14 zh-my and 9 my-zh; 12/12 marker guard passed (6/6 per direction). No fallback activated in these actual examples; fallback tested synthetically.
- Result c32118d6d762c736cbb2ebdaa636cedf7dd6c20a088effe2d0ccc156c41cd5f8; raw eval 8343f1c8467d28614ec80ef5b42b80485f92a607acda3e1150ab08bab8330030; completion 6b9bfa7934538346a07e378739fe94fdf9e7ee57261bc7ebc28f382973f26712; journal 83a98a797af407213d4a8feb0ffdce99b0dd44a5e43baad44b739d6623cc7fc7. Actual output readback job_01M954KZCB00M4BDA803BCYM10; separate full raw rehash/metrics job_01M954N9TD00WHHR8RZ7CEA4G8 rc0, 78/78 files. Peak 11293MiB, aggregate mixed-arm decode 114.25897 tok/s, 22.39046s evaluator wall; not production end-to-end overhead. GPU released 07:38:17Z 0MiB, all locks free, disk free 105658519552 bytes. No deletion.

## Source-grounded preliminary pair review

| Source ID | Observation on restored candidate versus raw |
|---|---|
| zh-my-000459 | Batch ID retained; eighteen-month shelf life still wrong. |
| zh-my-001655 | 2632 → 2026; source three-year duration still rendered two years. Partial recovery only. |
| my-zh-001751 | 7 retained; baggage conveyor/retrieval still mistranslated. |
| my-zh-000933 | 6:30–10 retained; buffet still omitted. |
| zh-my-000883 | Address number 77 retained; existing place-name issues not resolved. |
| zh-my-000460 | 9/6 retained; attached flight identifier MU2031 is outside regex. Unprotected spoken 13:40 degraded to 1130; reject default policy. |
| zh-my-000681 | Wrong year/month 2076/10 → 2027/11; correct contract ID and day retained. |
| zh-my-000587 | PO-88321 and 99 retained; existing place-name errors remain. |
| my-zh-000139 | 240,000 → 48,500, fee 3,000 retained; currency term still wrong. |
| my-zh-000653 | 2,000 → 2,400; deposit terminology still wrong. |
| my-zh-000739 | 0.5% retained, output identical. |
| my-zh-000970 | 8 min 2 sec → 8 min 20 sec. |

Five pairs with explicit value recovery (2 zh-my, 3 my-zh), including four of eight additional rows; one observed substantive unprotected time regression. Other protected literal values retained, not a claim of all sentence meanings correct. Whole-corpus chrF++ on the exploratory 6+6 panel raw→restored zh-my 48.928116→44.447599, my-zh 28.281470→29.745150. Digit-script and formatting differences can affect chrF++; do not dismiss the independent semantic retention failure or compare this panel to native200 thresholds. Preliminary source-grounded review, no independent human assessment.

## Methodology and decision
1. Deterministic input/output wrappers can recover explicit literal copying independently of neural functional recovery, but cannot guarantee attachment, unit, relation or remaining content. Require actual free outputs and retention, not just round-trip tests or marker survival.
2. A coverage gap and a collateral error are separate; do not silently fill unprotected spans with oracle values or tune on the same panel. Measure original/marked/restored separately and include already-correct controls. Target-script representation confounds string metrics.
3. Fail-closed transport and marker handling are separate gates from factual and overall quality. Reuse tested code and raw evidence; no sweep of alternative marker spellings/coefficients. Preserve incumbent, I07 blocked, K48 paused; no training, release or mutation. A distinct source-only extension for common attached IDs / written temporal quantities requires safe coverage and additional source-distinct retention before any deployment; otherwise stop marker route. Return to neural fact/term recovery for uncovered errors.
