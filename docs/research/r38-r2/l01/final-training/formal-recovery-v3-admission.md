# L01 Recovery V3 — read-only transport failure at request boundary

Status: implementation candidate; no execution authority until independent exact-SHA acceptance and new controller admission.

## Actual terminal and preserved evidence
- Recovery V2 failed 2026-12-10T15:08:24Z in controller `admit`, before logical request 20 or physical slot 21 creation, on GET of the integration branch: unexpected EOF.
- V1 11 EOS + V2 8 EOS, total 19/192; 21 sealed segments, 288 decisions, 20 request/lease reservations (including the one previously authorized pre-model refusal); remaining 173 requests and 364 lease slots.
- V2 terminal SHA256 0c3c76be6f7c601b16e83f89b0725d1d4dff747466bb26ad27afb9859136b196. All 98 files in V2 controller and request roots have canonical SHA256 map digest 6b7109be1cf55396f2d6051af84d1345a0ac9b47591d4a877941cacfcce9eee5. External chain head #97/7590485331. Old V1 closure remains independently bound.
- Original active elapsed 2162.754s + V2 systemd wall 4687.412s; charge conservatively 6851s. Original deadline 1797510014.8991466, no deadline reset.

## Restricted successor
- New canonical code path reference-grouped-recovery-v3; new control/request roots reference-formal-recovery-v3. Keep V1/V2 source and results unchanged. Read and reconcile all 19 prior requests and unique actual release receipts, external comment hashes, and historical terminal/prefix bytes.
- First new logical request 20, first new physical slot 21. No generated request replay, no second replacement, no changed samples, training, diagnostics or numerical/quality threshold changes. All original budget and host guard constraints preserved.
- Only read-only GitHub GET transport errors may retry, max three attempts, 30s each, delays 2/5s, charged to unchanged elapsed/deadline. Authentication/authorization/not-found/malformed JSON/branch drift are not retried. POST is not retried; ambiguous POST remains HOLD. No model or lease retry.
- Keep prior V2 admission and its review/pins live, exact new V3 branch/head/tree and independent receipt must bind a new admission. Existing lease guard remains authoritative; service Restart=no and RuntimeMaxSec bounded by original absolute deadline and remaining active wall. No source dispatch until actual currentness and admission pass.
- Final reconciliation spans all three authorities and roots; L01 may not close until complete actual semantic/quality review. L02 not released.

## Validation
Actual read-only CPU source job job_01M9G8YXG000K2ZFGJ3H3TNWGE rc0: GET EOF retry, non-transient refusal, exhaustion and 19 actual release/seal chain reconstruction passed. Candidate script SHA256 151db47328517b4f24d7e278070f872b6eb4dd37860aff1ec261cc560bebcefb. No model/GPU execution during this verification.

## Independent review scope
Review only V3 delta; inherit V2 and prior accepted evidence. Verify historical closure, no request20/slot21 in V2, retry semantics and bounds, exact admission, immutable paths, original total elapsed/deadline, remaining request/lease accounting, three-authority final reconciliation, and failure-stop behavior. Require exact H/T and P0/P1/P2. Retain negative results. Record ACCEPT_SCOPED or HOLD in #97 and #30; approval is not model quality acceptance.
