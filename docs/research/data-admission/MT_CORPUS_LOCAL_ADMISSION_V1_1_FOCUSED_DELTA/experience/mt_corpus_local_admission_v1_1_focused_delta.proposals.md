# Skill Revision Proposals — mt-multilingual-corpus (from mt_corpus_local_admission_v1_1_focused_delta)

## 1. One matrix, derived reports
Admission status lives in one matrix per record; manifests, inventories and receipts are computed from it. Publish raw hits, overlapping hits and final status separately (duplicates vs isolation vs text-less upstream rows).

## 2. The consumer's loader is part of the contract
Validate exported pools with the real consumer code on CPU. Pool layout: plain fit.jsonl + review.md + admission.json (six flags, sha256, review_sha256). Include the consumer's per-row rules (response token cap, accepted directions). Publish a consumer-shaped pool when the consumer accepts a subset; never widen the consumer silently.

## 3. Negative tests are mandatory
Wrong hashes, a false flag, a missing key, an unadmitted row, an illegal direction, a dev-panel family and a dev text must each be refused by the real code before a pool is called loadable.

## 4. Row-level review records
A review counts only if every row has a verdict record (verdict, issue type, language, note, quote, proposed fix, reviewer). Read every planned stratum. Model-assisted review is labelled as such.

## 5. Cluster extension
A severe sampled row triggers a search for its exact offending span across the corpus; the whole cluster is adjudicated. Minor omissions are recorded with a proposed fix and left to a native pass.

## 6. Minimal repair
Repair only objectively determined defects, anchored on the pair's declared source language; keep NFC normalization as the fix for canonical-order faults; leave unresolvable conflicts pending with the reason.

Applicable to all zh-en-X corpora.
