# Project Overrides — R38-R1 research branch

- Repository: kaicreator-mm/mt-pruning-platform
- Repository profile: monorepo
- Product: Hy-MT3-Loop-Engram Adaptive MoE, A-only Chinese/Burmese K64 research (#1, #30)
- Main modules: mtpruning/, scripts/, tests/, docs/research/
- Integration mode: version-branch (research, not release)
- Integration target: research/r38-design; R37.1 and older branches untouched.
- Issue-based execution DAG: enabled for R38-R1; native blocked_by forward/reverse exact readback before dispatch.
- Task Issue template/profile: pinned canonical templates/task-issue.md.
- Stacked PR policy: actual unmerged baseline dependency only; JIT branches after gate/authority.
- v4.adoption_level: A1_MANUAL_PROTOCOL
- v4.compatibility_mode: native-v4
- v4.assurance.default: manual-minimum; exact subject and real concern checks mandatory
- v4.model_diversity.default_basis: none; independent reviewer where required
- v4.interchange: disabled
- v4.reducer: disabled
- v4.controllers: manual authorized single-writer per task; no automated controller qualification
- v4.fast_path: canonical with frozen research safeguards
- execution_foundation.profile: materiality-driven
- standard_update_preference: PINNED/MANUAL

Owner continued following #30/7520386967 ACCEPT_SCOPED 0/0/0; design 93f475bcf4aee0313bdc1f70c0d8c45f88fdb72b. Pinned ADS 4.19.0 933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c; release authority ai-development-standard#1378/7048354001. Frozen design and historical ledger unchanged. A01 only first CPU entry after actual native readback and exact JIT/claim; subsequent tasks need actual positive or terminal-only gates as frozen, not merely closed issue. No model or GPU authorization by planning. K128 frozen, no K80/K96, <=64 per physical bank, K48/K32/B paused. #13 private formal qualification, #27 shared lease and extra teacher compute separately authorized. Q02 PASS is qualification only, not release.

Delivery-First, WEB_BUILDER or lawful LOCAL_BUILDER; LOCAL_VALIDATION validates only. Actual pre-PR affected tests and applicable provider checks; no configured Woodpecker workflow at reviewed tree, no fabricated CI. Preserve historical artifacts and exact reuse. Learning append only at Z01. No protected content, credentials, weights, broad cleanup, system modification.
