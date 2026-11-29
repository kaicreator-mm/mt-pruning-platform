# R25 independent read-only batch review

## Scope and verdict

- Reviewed HEAD: `e0cbb6053127eeae7ad3c6c377fc61381b3e56a0`
- Reviewed TREE: `41c0c01ec4cf332aba4991f3d13862afc2848be1`
- Reviewer: separate non-writer read-only review agent; no model execution and no merge approval.
- Verdict: **no P0/P1 findings**. This is not independent acceptance or permission to merge.

The reviewer cross-checked all four Fit reports and receipt manifests, independent replay reports, selection and native admissions, pilot score files, cleanup receipt, delivery/runbook claims and execution-commit ancestry. It confirmed 91 masks / 910 candidate trajectories with zero primary-Fit passes, 40 teacher and 40 Original96 control trajectories, no Holdout/Fresh exposure, 16 exploratory native requests, retained r25p2 identity, bounded G1 closeout and K80/K64 non-authorization.

The identical my-zh delta in both pilots was checked against the raw journals: both candidates emitted the same token sequence on that sample. Different raw response hashes on repeat requests are caused by embedded timing fields; token sequences are identical.

## Findings and disposition

1. **P2 — cleanup did not enforce the raw archive before deleting r25p1 GGUF bytes.** No evidence loss occurred: the actual process created and hashed the archive before cleanup, and the artifact is reproducible from pinned source/mask/slicer/publisher identities. The implementation now requires the archive, validates every member for integrity and safe links, requires all eight request/response/server-log triples plus journal/completion, and byte-binds the archived receipt, score and journal to current evidence. The new check was run against the actual r25p1 archive and returned `R25P1_CLEANUP_ARCHIVE_VERIFIED`.
2. **P3 — r25p1 archive omitted byte count.** Added `bytes: 275548` to its evidence manifest.
3. **P3 — repetition flags were not summarized with the smoke scores.** Added baseline/candidate `degenerate_repetition` flags and context notes to r25p1, r25p2 and the delivery manifest. The +4.200 zh-my smoke delta must not be quoted without that output context.

## Residual limitations

- Receipt replay is a same-host, separate stdlib process, not non-author review or independent model inference. The read-only batch review above is also not merge approval.
- Native comparisons use the historical R21 128-pilot baseline, not a newly interleaved same-session baseline.
- Pilot scope is one smoke sample per direction per candidate plus two deterministic repeats. It cannot support a production-quality or deployment PASS.
- The review could not independently verify V100-side bytes from the repository alone. A subsequent live check recomputed the retained r25p2 SHA256 as `62ef14434a1c7f73d0dba0b278e9d9993cc76b9b8cefc7f5c7a07f5c21bc6762`, confirmed 45,953,803,936 bytes, free locks and no remaining model process.
- No merge, secondary Fit, Holdout/Fresh, K80/K64 or formal A4/A5 is authorized by this review.
