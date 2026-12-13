# R38-R4 W1 — implementation and experience (2026-12-13)

Status: scoped research implementation, M02 actual GPU execution active, L01 controller waiting. No formal qualification, no scientific outcome inferred from the launch. Source and preflight receipts: ../m02/w1-memory-preflight.json and ../l01/w1-loop-preflight.json (paths relative to docs/research/r38-r4/experience/).

## Reused R3 experience

- Compare actual translation under the same inputs, capacity, seed and training budget. Unigram is the strong memory control: R3 lower NLL than N-gram, while neither established independent quality gains. Retain nonrecurrent matched control for Loop, not just the original model.
- Separate a resource deferral from a scientific failure. Keep the shared lease guard and bounded idempotent read retry; do not modify shared resource state or replay an ambiguous run. Persist operation receipts and release GPU promptly.
- Train the full response, including EOS; checkpoint and actually reload; use causal prefix during generation. Do not promote solely on teacher-forced NLL.
- Separate fit-only development, POI candidate processing and independently qualified protected evaluation. No new rights/roles inferred from model research.

## New evidence and method

1. M01 actual CPU module implements fixed-capacity (3,147,776 trainable parameters) 1/1/2/3-gram memory, exact observed-key tag checks, collision abstention, high-order minimum support 2, unigram fallback and zero-initialized residual. CPU checks demonstrate causal prefix, unseen abstention, initial/off equivalence, finite effective gradient and equal parameter count. Train-only index; no probe-derived entries. The proposed tag/count inventory is additional persistent overhead, not a deployed size measurement.
2. New exact CORE_LIMITED panel availability 16 groups/direction after excluding registered historical R3 panels, 12 balanced training rows, 4 fit-only probe rows, 2 generation rows. Coverage diagnostic uses minimum support 1 for all heads; do not confuse that with actual deployed research mask (higher-order support 2). On the new probe, collision-safe any-head hits are 8/30 my-zh and 282/283 zh-my at support 1. Direction-specific low coverage remains; token-weighted averages can conceal it. Higher-order support matters; coverage does not establish quality.
3. Q00 minimal scorer uses the existing local SacreBLEU 2.6.0, chrF++ char6 word2 beta2. Identity fixture returns 100. Reports EOS, cap and digit multiset difference, with source-grounded semantic review explicitly pending. The digit flag is a diagnostic, not a semantic judgment. Sentence-level chrF++ is a research screen, not final corpus-level qualification.
4. M02 actual worker admission recovered after four malformed read-only status responses; last valid resource snapshot at 06:25:03Z, unchanged shared guard. Four arms BASE/UNIGRAM/NGRAM/HIERARCHICAL, at most 36 updates and 8 generation requests; 12 updates per trainable arm, common panel, frozen K64. Raw texts/checkpoints remain local. At 06:27:20Z, one BASE generation text persisted, no scored generation result or optimizer update yet. Do not infer a winner.
5. L01 uses 15–18 physical layers and a trainable 18,433-parameter state adapter; CPU fixture verifies exact zero-gate identity and finite gate gradient for both parallel nonrecurrent and sequential recurrent branches. Native, shared repeat and the two matched state arms; 24 total updates/8 generation requests. Train panel deliberately reused from M02, but its probe/generation groups are different from M02 and previous registered R3 panels; this is a fit-only research split, not independent family/near-duplicate qualification. Actual GPU equivalence, training and generation still pending. L01 controller waits for M02 service termination, not for positive M02 science; it holds no lease while waiting.
6. Finite lawful fit availability requires a shared training panel and fresh probe allocations rather than blindly demanding entirely new training samples for every architecture. Register exact panel IDs; never promote reused data to independent evaluation. New batches need deliberate scope and coverage checks. No expansion of A02, protected, teacher or POI use.

## Next

Read actual M02/L01 terminal evidence, review translation source-grounded errors and per-direction metrics; retain both positive and negative outcomes. T01 teacher-dependent training, R01 numeric repair, P01 POI qualification and formal native migration are not executed by this wave. Keep final product quality and resource gates unchanged.
