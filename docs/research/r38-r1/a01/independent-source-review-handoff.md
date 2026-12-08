# A01 — bounded independent data-source qualification handoff

Authority: R38-R1 reviewed design 93f475bc, adoption 006548cb, A01 #69 claim
#69/7520627237. No new architecture review or protected controls. This is an
actual data-source review entry, not final A01 acceptance or dispatch authority.
Existing 110 TRAIN-only rows have inherited prior research acceptance and
current exact reconstruction; do not re-review all 110 translations absent
a new conflict. Verify reuse purpose and existing receipt. New public
evaluation candidates are not admitted.

## Exact public inputs and reproducible review

Retrieve pinned public bytes into an independent CPU environment:
- OmniL2L-Myanmar-Chinese revision e8b3e4f5ff71c1152769baf33784d3ba62ec7df2:
  README.md and burmese-chinese.csv at
  https://huggingface.co/datasets/kalixlouiis/OmniL2L-Myanmar-Chinese/resolve/e8b3e4f5ff71c1152769baf33784d3ba62ec7df2/
- TICO19 revision 55d70dc0b1d1d0b2151c5e22815d823fedac3f2f:
  README.md, dev/dev.en-my.tsv, dev/dev.en-zh.tsv, test/test.en-my.tsv,
  test/test.en-zh.tsv at
  https://huggingface.co/datasets/gmnlp/tico19/resolve/55d70dc0b1d1d0b2151c5e22815d823fedac3f2f/
  Save under source_dir/tico, preserving split paths.
Exact hashes in public-candidate-pool.json and retention-supplement-candidate.json.

From checked-out exact A01 branch run:
  python3 -B scripts/r38_r1/a01/reconstruct_review_candidates.py SOURCE_DIR
Then inspect actual bounded public rows using --show-batch N --batch-size 12,
N=0..14 (last 6). Reconstruct all 174 source/reference hashes; compare
review-identity-reconstruction.json. No private data, no new model/teacher
outputs, no GPU. Do not publish raw text or bilingual reference in receipts.

## Single scoped independent review

1. Inspect actual 144 core Omni candidates; TICO 16 proposed supplement
   and only required TICO reserve candidates, with remaining 14 kept isolated.
   For each considered row record exact group, source/reference SHA, direction,
   proposed role, disposition (ACCEPT_RESEARCH_REFERENCE / HOLD / REJECT),
   source-grounded explanation for holds/rejects, fact/number/negation/relation,
   named entity/terminology, naturalness and coverage tags. TICO English pivot
   is supplementary evidence, not translation gold for the direct pair.
   Do not accept all rows from publisher claims. Explicitly inspect number
   and unit preservation, including possible spelled-out numbers rather than
   equating digit presence with correctness.
2. Determine bounded research-use rights/provenance, not formal legal or human
   gold. Omni declared CC BY4.0 with creator attribution but no per-row original
   provenance; assess whether that supports the proposed research use, or HOLD.
   TICO translations CC0, original license per row retained; exclude unclear
   public entries, preserve original attribution/SA obligations as applicable.
   All new sources are evaluation-only, never train/table targets.
3. Freeze actual source-role proposal before any output: pilot8, fresh32,
   retention16, calibration8, selection8 PER direction, unique group and source
   identity across all roles. Retention may replace at most 8 Omni rows per
   direction with independently accepted TICO document groups (8 proposed + 7
   reserve per direction), without changing final quota or exposing/using
   rejected rows in training. Do not silently replace. Log each attempted/
   rejected/replacement identity, source hash and reason, including Omni reserve
   if needed. Existing 144+384 allocations are reservations, not admission.
   Optional D02/P01/X02/J01 eval reservations remain separate; exact task-specific
   panel freeze and optional fit/cal/screen data are later JIT work.
4. Check adequacy against the inherited error families, not just number counts.
   Evidence of representation for facts/quantity/unit/semantic relations,
   lexical/negation and ordinary usage, both directions; TICO medical domain
   not sufficient by itself. If data is insufficient, report specific role
   shortfall and HOLD, do not waive gate or invent reference translations.
5. Inherit actual prior ALT train overlap for Omni and current Wave01
   4000-source check for both pools. Additional TICO vs ALT near-check and
   applicable bounded nonprivate history/exact variant exclusions remain
   necessary before final binding; controller may execute those separately.
   No #13 protected contents; obtain authorized nonoverlap attestation through
   custodian if required, otherwise state the unresolved hold explicitly.
   No "unseen to pretraining" or all-history claims.
6. Return exact machine-readable row dispositions, final role proposal
   and exposure ledger, with real execution/reading evidence, source rights
   disposition and coverage. Use actual ACCEPT_SCOPED only for the precise
   independently reviewed data-source tier if justified. Do not claim A01
   terminal/merge or successor readiness. Controller binds final data/request
   hashes, resolves remaining collision/custody evidence, runs required tests
   and completes scoped implementation acceptance.

Record result on #69 with output label
MT_PRUNING_R38_R1_A01_INDEPENDENT_SOURCE_DATA_QUALIFICATION.
