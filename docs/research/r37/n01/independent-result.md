## R37.1 N01 actual independent source-only coverage result

```ini
OUTPUT_LABEL=MT_PRUNING_R37_1_FOCUSED_DELTA_AND_RESEARCH_DATA_QUALIFICATION
TASK=N01
DELTA_HEAD=165b52d3e8b35d153f225f2b6abee9cb5d2b107b
PRE_GATE_SOURCE_FREEZE=7491319055
ORDINARY_ZH_MY=32
ORDINARY_MY_ZH=32
SURFACE_HIT_ZH_MY=5
SURFACE_HIT_MY_ZH=5
USABLE_CONFIRMED_ZH_MY=3
USABLE_CONFIRMED_MY_ZH=2
UNRELATED_CHALLENGE_REJECT_ZH_MY=8/8
UNRELATED_CHALLENGE_REJECT_MY_ZH=8/8
CONTEXTUAL_LEARNED_GATE=NOT_RUN
RESEARCH_DISPOSITION=NO_GO_COVERAGE
FORMAL_PRODUCT_QUALIFICATION=false
N02_ADMISSION=NO
```

Actual independent source-author lookup reproduced frozen 12 seed map and NFC/case-insensitive source-only substring rule from scripts/r37/memory_coverage.py at 027fa8e897067aa4b4e8af7e35a67a80f8a2c2e2, using exact frozen source job receipts from #46/7491319055. No target or future reference used. All 64 ordinary sources evaluated (remaining27/dir no surface hit). All10 hit groups context-reviewed:

|Group|Dir|Hit|Source-grounded adjudication|
|---|---|---|---|
|SNT.22819.5557|zh-my|government|ACCEPT: governing body formed by parties|
|SNT.6041.2169|zh-my|united_nations|ACCEPT: full UN entity in ambassador's role|
|SNT.15789.173|zh-my|committee|HOLD: generic committee hit is part of named US House International Relations Committee; no full entity substitution evidenced|
|SNT.20897.16807|zh-my|government|HOLD: state/federal government distinct roles; generic hit alone not full compound|
|SNT.37974.9080|zh-my|government|ACCEPT: governmental actor providing assistance|
|SNT.52646.17818|my-zh|school_or_monastery|ACCEPT: girls' education context clearly school|
|SNT.1871.371|my-zh|minister,president|ACCEPT president as head of state; REJECT generic minister for prime-minister/cabinet compounds|
|SNT.36062.7799|my-zh|minister|REJECT: prime minister compound, not generic minister|
|SNT.50624.7445|my-zh|minister|REJECT: prime minister compound, not generic minister|
|SNT.84497.831|my-zh|school_or_monastery|HOLD: religious-school/monastic sense unclear for fixed generic unit|

Surface upper bound 5/32=15.625% each, already below >=8/32 (25%). Strict independently source-adjudicated usable 3/32 zh-my and2/32 my-zh. Even granting both compound holds, neither direction reaches minimum. Do not expand seeds, normalize away spaces anew, select ordinary samples by hits or retry typed grammar. Actual predeclared unrelated-seed challenge results: all16 proposed wrong seeds absent from source-only returned hit list (8/8 per direction); SNT.54194.1438 returns election not bank, SNT.254692.14999 returns government not bank; other14 no hits. This is narrow unrelated-candidate screening, not a learned contextual-disambiguation model, not independent model output evaluation or proof of zero serious errors in translation. Ordinary compound misfires explicitly recorded; no claimed learned gate accuracy. Final N01 negative disposition for fixed 12 seeds on exact 64 source groups under unchanged threshold, controller to consume after task acceptance/currentness. No N02; not a general N-gram/conditional memory refutation. No data generation, GPU/model inference, #13/native200, or design/branch edits. Preserve exact source exposure identities; no reuse for fit or common evaluation.
