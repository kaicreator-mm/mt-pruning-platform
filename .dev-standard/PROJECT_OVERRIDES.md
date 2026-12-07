# Project Overrides — prospective R37 research branch

- Repository: kaicreator-mm/mt-pruning-platform
- Repository profile: monorepo
- Product: Hy-MT3-CM-R, A-only Chinese/Burmese K64 capability migration and conditional memory/physical reuse (#1, #30)
- Main modules: mtpruning/, scripts/, tests/, docs/research/
- Integration mode: version-branch (research, not release)
- Integration target: research/r37-a-design; R36 and older branches untouched.
- Issue-based execution DAG: enabled for R37; native blocked_by write and exact readback. A00 inherited, no rematerialization.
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

Owner continuation following #30/7485613218, exact accepted design 989569478bfb51ff4dccba3f941ebe3cca9cf27a. Pinned ADS 4.19 source/qualified receipt ai-development-standard#1378/7048354001. Reviewed JSON/MD/preflight remain immutable. Per-task exact JIT, explicit authority and serialized claim; first D01/N01/L01 CPU only, disjoint writes, no competing claim. Later native positive and terminal-only gates distinct; resumable block not terminal. No new K80/K96, K128 frozen, K48 conditional. Training extra donor scope, #27 shared GPU/CPU source-host lease, #13 private independent formal qualification require separate applicable authorization. Q02 PASS is qualification eligibility, never automatic release. B paused.

Use existing Python/CLI profiles for actual changes, focused tests and exact evidence. No configured provider workflow at reviewed tree; do not assert CI PASS, add workflow solely for adoption, or waive any actual required check. No protected contents, credentials, weights, broad cleanup or system modifications. Preserve historical evidence, use exact reuse guard, append learning at Z01 only. Do not claim static fixtures or archived evidence as new translation results.
