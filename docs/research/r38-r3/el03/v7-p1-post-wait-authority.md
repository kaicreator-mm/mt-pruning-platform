# EL03 V7 P1 — post-wait fresh authority before side effects

Independent acceptance #127/7655102351 found the single blocking P1-01
(`P1_SCOPE=POST_WAIT_FRESH_AUTHORITY_BEFORE_SIDE_EFFECT`): exact authority was
checked before the potentially long bounded resource wait, but never refreshed
after recovery and before the first real side effect. In `source_local_agent.run`
the reserved phase chained `exact_authority → unique_source → resource_gate →
post_event(DISPATCH_REQUEST/CLAIM)`, so a head change, revoked review or
conflicting dispatch during the wait could reach a real POST under stale
authority; `live_entry.controller` likewise authenticated and verified the stage
before its wait and then created the output and invoked the shared GPU lease
wrapper without any authority refresh, letting stale authority consume
wrapper/lease budget.

## Remediation (focused, no scheduling framework growth)

`admission_wait.py` gains two small helpers; nothing else in the admission
shape changed:

- `quick_blockers(l, deadline, record, *, clock, probe)` — one non-waiting
  admission probe, deadline-checked before the read, same fail-closed posture
  for transient and malformed reads (the bounded gate keeps owning retries).
  It records the full `RESOURCE_SNAPSHOT` event with the blockers list.
- `settle(deadline, record, *, reauth, gate, quick, clock)` — the single
  focused post-wait helper. After EVERY return from the bounded `gate`, `reauth`
  re-verifies exact authority, ledger and uniqueness while resources are still
  free; `quick` then runs the single non-waiting probe. If the resources were
  re-occupied during the authority reads, an `ADMISSION_REOCCUPIED` event keeps
  the blocking fields, snapshot and reason, and the loop returns to the gate
  under the SAME original deadline; an expired deadline fails closed before any
  dispatch. Nothing here POSTs, retries a write, holds a lock, or recomputes
  the 900s budget.

Call sites:

- `source_local_agent.run` — both gates (pre-reservation and pre-request) now
  route through `settle` with `reauth = exact_authority + unique_source`; the
  binding review body used by the ticket comes from the post-wait refresh, and
  an explicit `admission deadline before dispatch` check guards the Request.
  The V7 pre-wait authority checks are kept as fail-fast before long waits.
- `live_entry.controller` — gains `quick_check`, `deadline`, `record` keyword
  parameters; after its bounded wait it re-runs `authenticate + verify_stage`
  (actual Claim, execution eligibility and file integrity) before the wrapper,
  rewaits bounded on re-occupation, and enforces `admission deadline before
  wrapper`. The wrapper command, shared lease identity and worker entry are
  untouched.
- `exact_authority` additionally requires the literal line
  `P1_POST_WAIT_AUTHORITY=CLOSED` from the future independent acceptance.

## Identity

- Same unspent generation5 one-shot: batch/unit `r38-r3-el03-v7-7654926551-once`,
  dispatch `R38-R3-EL03-5`, agent unit `el03-admission-v7-7654926551`.
- New independent successor stage (original V7 stage and evidence preserved):
  `SOURCE_STAGE=/home/cc/.cache/mt-pruning/r38-r3-el03-executable-v7-p1`,
  `BUNDLE_SHA256=5773bf0f0da6b7f22a151c1f24765024664eac9aa1c9c94e04fac6788f1365a7`,
  `STAGE_MANIFEST_SHA256=89e62c069fea94e8b2f463754ba45e848bcf685921b96beeec762b564e7fa63a`,
  `SHA256SUMS=cb1b4227e2b4734786eab62d1c17445c201825550f8d2ca677dc8e580cd50788`
  (56/56 staged Python pins verified on host).
- Scientific contract unchanged: 2 rows 253/249 tokens, 4 arms / 8 row-arm
  pairs, zero optimizer updates / free generation, 15000 MiB, lease 120 min,
  worker 6600 s; shared lease wrapper and worker entry unmodified.

## CPU evidence (V100 host cc@192.168.100.200, /usr/bin/python3 3.14.4, no GPU use)

- Focused authoritative modules (`admission_wait`, `recovery_policy`,
  `fresh_authority`, `source_local_agent`, `live_entry`, `refusal`,
  `refusal_collect`, `post_wait_authority`): **76/76 OK in 0.171s** on the
  successor stage (the V7 stage runs 63/63 on the same modules minus the new
  file; its only extra line is the absent new module).
- Full `unittest discover`: 111 tests, 83 pass, 15 errors — the error set is
  byte-identical to the untouched V7 stage baseline; all 15 are pre-existing
  flat-stage loader failures of EL02/R38-R2 modules that need the repo package
  layout, unrelated to the EL03 admission path.
- New regressions (`test_post_wait_authority.py`, 13 tests) cover exactly the
  bounded scope: drift during wait blocks Request/Claim; drift during the
  prewrapper wait blocks the wrapper; recovered valid wait proceeds exactly
  once with post-wait authority; re-occupation after the authority refresh
  rewates within the original deadline (event keeps blockers/snapshot/reason);
  exhausted deadline forbids dispatch/wrapper (also at settle entry);
  completed output blocks re-execution, including completion discovered during
  the wait. Affected existing fixtures were updated for the new controller
  signature and the extra post-wait authenticate call; unchanged tests were
  not repeated.
