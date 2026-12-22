# R39-R2 placement results and next cross-check

## Completed

The two 800-step, seed1, my→zh-only sentence-mean runs completed. Both
passed screen64 and failed full dev192. They used the same 6,400 draws and
130,224 supervised tokens. No adapter was promoted.

| Candidate | my→zh sentence / corpus Δ | zh→my sentence / corpus Δ |
|---|---:|---:|
| MLP rank 9 | +0.3390 / −2.1784 | +2.1228 / +2.2243 |
| Attention + MLP rank 6 | +0.4312 / −2.1990 | +2.3403 / +2.6558 |
| Attention rank 16 seed1 | +0.9953 / +1.5583 | +1.6306 / +1.7484 |
| Bidirectional sentence mean | +0.0618 / +1.2718 | +2.6495 / +3.0228 |

All deltas are against the same frozen base on historical dev192. Placement
and rank changed together. The runs do not isolate a placement effect.
The placement candidates have approximately 7.08M and 7.27M parameters,
against 6.82M for the attention control.

The CPU paired audit records score and character-count changes by reference
length, and leave-one-out sensitivity. For my→zh the most negative single-row
influence is −2.51 for both placement candidates. Excluding the five most
negative influences changes their corpus deltas to +1.24 and +1.23. This
post-hoc sensitivity does not alter the gate. Review actual meanings before
attributing the change to mistranslation or harmless phrasing.

## Data separation

The reviewed v2 delivery shares substantial material with the previous
training pool. The audit compared all original fit rows and the selected
scale10k pool, including both languages. Of 1,151 ACCEPT rows, 720 source
strings and 711 source/target pairs matched exactly after normalization.
The newly frozen panel uses 24 fully screened families, 8 ACCEPT rows each,
with 96 rows per direction. Whole families are reserved in the adjacent
fresh-dev-manifest and must be excluded from subsequent training. The
original historical development references and source hashes were screened
as well. The panel hash is c96954ddcd54585be8745571c5e4f3b6a72aae33a7975c6988e6c13453ef1430.

The screen uses normalized exact matches and bounded trigram search. It
cannot exclude all semantic overlap. The panel shares synthetic lineage with
the training data and its review is not independent bilingual certification.
No protected evaluation data were read.

## Next tasks

1. Run the frozen base, attention seed1 and bidirectional adapters on this
   panel under the shared V100 lease. Record paired scores and resource use.
2. Review semantic changes on the most informative paired outputs. Keep the
   original dev192 gate and the existing semantic requirements unchanged.
3. Continue D02 review of remaining delivery shards. Exclude every reserved
   family before freezing any future training pool. Resolve revisions and
   quarantine before using the remaining data.
4. Use the cross-check and semantic evidence to choose a single next training
   hypothesis. If the result remains inconclusive, obtain genuinely new source
   families before further tuning. No automatic release or replacement.

The registration and raw outputs are kept in the V100 cache. The run is
exploratory and does not establish formal quality qualification.
