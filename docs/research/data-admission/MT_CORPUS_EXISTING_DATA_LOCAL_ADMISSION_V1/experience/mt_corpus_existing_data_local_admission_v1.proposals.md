# Skill Revision Proposals — mt-multilingual-corpus (from mt_corpus_existing_data_local_admission_v1)

## 1. Independent re-verification is mandatory
A producer's `READY_FOR_LOCAL_VERIFICATION` counts are not evidence. The receiving side re-derives hashes, set algebra, family consistency and upstream text identity, and records every disagreement.

## 2. Near-duplicate check must run inside datasets
Cross-dataset zero does not mean zero. Prefix/suffix splice variants inside one dataset sit at Jaccard 0.75-0.95 and inflate volume; dedup on unique normalized texts with bottom-k sketches, keep the shortest base sentence.

## 3. Exposure registry by receipt-bound pools
Label candidates NEW / SEEN / NEAR_SEEN / UNKNOWN against fit pools that are bound to COMPLETE run receipts by token-file hash. Token-only pools must be decoded with the real tokenizer before matching. "Present in a prepared dataset" is UNKNOWN, not SEEN.

## 4. Isolation is family-level and text-free
Fingerprint sealed sets inside the comparison process only; emit ids, never text. Any hit excludes the whole family. Check what a hit file actually is: screening batches and review queues are not evaluation sets.

## 5. Bilingual admission and per-direction limits
Admit bilingual zh/my records for two directions without waiting for English backfill; never export them as trilingual. Measure both tokenizers and drop over-limit directions per model rather than whole records.

## 6. Repair ledger discipline
Keep old/new text and hashes; prefer an upstream revised expression over new writing; accept rows that were only flagged, without inventing changes.

Applicable to all zh-en-X corpora. False-positive boundaries: spelled-out numbers, bracket conventions and standard Unicode Burmese sequences are not errors.
