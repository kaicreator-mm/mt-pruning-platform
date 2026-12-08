# A01 focused replacement-only review and authority boundaries

Inherit exact independent review #69/7521937492, row receipts #69/7521934659
and #69/7521936217; 107 proposed accepted rows unchanged, 108 individually
acceptable, one accepted unselected, all other exposed rows held/excluded.
The author reconstructed all174 receipt identities and exact dispositions.
Do not repeat review of these rows or the architecture.

## One bounded replacement review

Read exact quota-replacement-candidate.json, quota-source-host-result.json
and quota-review-reconstruction.json. Fetch pinned public input files as
in independent-source-review-handoff.md, plus exact comment bodies for
7521934659, 7521936217, 7521937492 saved as review-ID.md in SOURCE_DIR
(the hashes of all three are frozen in quota-replacement-candidate.json).
Use exact GitHub API comment body with trailing newline (gh --jq .body).
Run:
  python3 -B scripts/r38_r1/a01/reconstruct_quota_queue.py SOURCE_DIR
Then actual public text only from each queue, in order, with:
  python3 -B scripts/r38_r1/a01/reconstruct_quota_queue.py SOURCE_DIR --queue Q --start S --count 4
Q is 0..8, S zero-based. Inspect small bounded slices, count all exposed
rows in each slice. Stop as soon as required quota and reviewed coverage
are met; if a slice contains excess accepted rows, preserve as reviewed
unselected, not selected. The queue limit is 2*vacancies+1, aggregate83.
Do not silently promote, relabel, reuse optional reserved groups, or
train from these candidates. Review source/reference meaning, fact,
quantity/unit, role/relation/negation, lexical semantics and register;
surface number-word cues are not semantic proof. Each selected replacement
must have actual independent ACCEPT_RESEARCH_REFERENCE and exact hashes.
Keep 107 inherited selected groups unchanged. Fill exactly the 37 gaps
according to actual queue/role and source-group separation; no surplus
selection, no role swap, no replacement of previously accepted rows.
Record every text-exposed group, including accepted-but-unselected,
HOLD, REJECT, and explicit unread queue remainder. If quotas or coverage
cannot be met within bounded queue, report specific deficit and HOLD.
No new generation, GPU, private controls, human gold or formal release.
Return per-row machine-readable receipts and one final proposed role
manifest (group/direction/role/source/ref hashes/review receipts) with
coverage and distinct rights/custody dispositions. Existing 144/384 Omni
assignments are unchanged; future optional panels still JIT.

## Rights and custody

Independent prior review supports conditional bounded internal research
use under declared CC BY4.0, no raw-row redistribution, attribution,
but missing original per-row rights chain. This author cannot certify
formal legal clearance or private custody. TICO CC0 translations vs
original BY/SA licenses retained. Explicit owner policy acceptance of
bounded evaluation-only use is needed where provenance remains incomplete,
without waiving actual licensing obligations or using protected data.

Original #13 is open, private custody unverified. R37.1 Owner receipt
#30/7490948577 deferred private product controls to Q02 only in that
bounded stage; it is not blanket R38 authority. R38 A01 requires custody
isolation as applicable. Either obtain actual independent custody/nonoverlap
attestation with no private contents, or obtain explicit R38 research-only
scope authority followed by focused ADS delta acceptance to defer actual
#13 private custody/formal human qualification to Q02, preserving every
original formal release gate and protected exclusions. Do not self-waive.
This is not a proposal to remove #13, access protected data, or lower
translation gates. No change of accepted design or active task pack in this
checkpoint.

Controller already executed TICO vs ALT/fit near check for 30 representatives
(zero measured collisions) and exact tokenizer request reconstruction 113/113
(83 replacements +30 TICO, context holds0); previous Omni overlap included
all reserve members, Wave01 source-only overlap included both pools.
These are bounded empirical checks, not global historical/pretraining or
private custody proof. Final exact data/role/request binding only after
quota/coverage, provenance scope and custody gate resolved. A01 remains
implementing; no downstream claim or merge.
