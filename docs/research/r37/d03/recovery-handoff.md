# R37.1 D03 power-outage recovery handoff

Exact implementation checkpoint: `a5ededbb71ba3b6ec629591c8b68d3d1916dd5f2`, tree `343f3d54566a32f915a2ea8e79143ce066ae4bff`. D02 and native D03 admission are complete; the D03 pack and local builder claim remain valid at base `33ee7a3bb23a974f067816af8306f97f69543d8b`.

## Actual state

- V100 power outage/shutdown was confirmed by the user. Earlier bootstrap `r37-d03-bootstrap` returned rc1 in lease unit `lease-20261207T204308Z-2382680`; subsequent SSH/journal reads failed with timeout/no-route. The exact bootstrap failure point is **not yet read**.
- The remote workdir exists from initial deployment. Its partial state must be reconciled before resume; do not assume it is clean or delete it.
- `D03_PREFLIGHT`, direct training, donor training, physical export, native verification and D04 are all `NOT_RUN`. Observed GPU minutes are zero; peak VRAM is `NOT_RUN`.
- Nine local unit tests pass. Six static-review defect classes were fixed: optimizer device comparison, expert geometry, isolated imports, authenticated 6+5 resume, complete resource accounting and terminal evidence linking.
- The deployment archive is generated from exact Git blobs (LF), avoiding Windows CRLF worktree drift. `run_phase.sh` provides staged logs and exit codes.

## Recovery sequence

1. Read `journalctl --user -u lease-20261207T204308Z-2382680 --no-pager` and the remote workdir. Reconcile partial files before running anything else.
2. Deploy exact LF sources; rerun only incomplete bootstrap stages and verify donor bridge `a587a7fe…` and fit-plan identities.
3. Run fit-only preflight under a bounded GPU lease. No optimizer training unless every phase passes.
4. Run direct and donor arms in 6+5 update segments, authenticating each partial result/checkpoint/steps/events hash chain on resume.
5. Run CPU physical exports and native `/props` load checks with zero generation, then `verify_terminal.py` for cross-artifact and resource validation.
6. D04 remains blocked until normal D03 independent acceptance, integration and native positive dependency readback.

This is a resumable implementation checkpoint, not a task terminal, training result, export receipt or quality claim.
