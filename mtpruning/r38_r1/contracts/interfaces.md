# R38-R1 shared dataflow and evidence boundary — A01 candidate

The accepted R38-R1 architecture and task-specific gates remain authoritative.
These are common interface invariants; N01/N02/L01/D01/M01/X01 choose concrete
implementation only after A01 positive acceptance.

| Interface | Required inputs | Required outputs and invariants |
|---|---|---|
| Source binding | exact phase, role, direction, group, original source ID, source/reference/target hashes, normalized hashes, provenance, independent qualification, exposure and custody receipts | unique source group across roles and directions; no protected input or unreviewed evaluation; only fit can train; optional phases have separately frozen exact requirements |
| Engram lookup | exact tokenizer identity, sequence ID, causal prefix ending at current token, position, hash namespace/table identity, hidden-state query | indices and support, context gate/rejection, residual; no future tokens or target-reference retrieval; inference disabled = no lookup and no residual; train-enabled zero-output path still computes candidate residual and obtains actual gradient |
| Loop visit | sequence ID, physical block group, logical visit index, token position and prior state, allowed memory | updated state, isolated logical KV identity, actual visit count; no extra visit on disabled path; same physical parameters, distinguish prefill/decode, reset/rewind and cache validity; dynamic exit only after exact validation |
| Router | original expert IDs, layer, current logical visit, frozen baseline top8, allowed bank map and actual current routing weights | activated original expert IDs, k, routing normalization/scales, measured dispatch/compute; actual distinct count and no hidden calls; physical stored bank size separate from k; no arbitrary dynamic k before D02 |
| Quantized layout | exact original weight provenance, physical bank identity, precision/layout and runtime kernel mapping | per-bank bytes, padding/index/metadata, actual kernel and supported types; no higher-precision claim by dequantizing lower-precision source |
| Migration witness | current student hidden state, original slot identity, frozen teacher/student route, exact removal and memory increment | D/R separation, actual removal contrast, no hidden retained expert or donor in deployment; P01 applies frozen full attribution contract |
| Measurement | candidate/anchor exact artifact identities, run/request IDs, same native runtime protocol, role/direction and actual termination | paired per-group output, actual PP/TG/peak memory, EOS/truncation/fact/repetition review, full deployment asset inventory, failures counted; physical copies are counted even if byte-identical, shared references counted once; no model output consumed for fitting or threshold tuning |

Common quality: corpus chrF++ by role/direction, sacrebleu 2.6.0,
CHRF char_order=6, word_order=2, beta=2, lowercase=false,
whitespace=false, eps_smoothing=false; paired source group resamples using same
indices for candidate/control. Inherit R37.1 default 2000 resamples seed 127
where the R38-R1 task does not specify another frozen protocol. P01 explicitly
uses 10000 resamples seed 380101 as the accepted focused delta. Actual evaluator,
version, request identities, truncation/EOS/Unicode repetition and fact review
contract must be bound before generation. Do not use sentence mean as corpus score.
Severe facts: wrong quantity/unit/entity/time/role/relation, omission or inversion
of material source facts, and other source-grounded severe meaning change;
blinded review on same source and all arms, adjudication HOLD unresolved.
Myanmar combining marks/spacing preserved in generation/metric input; normalized
duplicate screen is separate, not translation scoring. Unicode repetition flags
are diagnostic until independently confirmed as degenerate; never assert causal
failure solely from detector. E01/J01/P01 gates are frozen in the reviewed design,
not relaxed by this document.

Public candidate source preparation is not final data/runner admission. A01 will
remain nonterminal until actual availability, cross-history/custody/semantic and
runtime witnesses are present and independently accepted.

## Active R38-R1 limited research qualification

Authority #30/7522881876; independent #30/7523391400; activation
#30/7523601987 at e211989310640d7b5e99c5d6de4cec1065e25e27.
Actual #13 private custody and formal human product qualification remain
DEFERRED_TO_Q02_NOT_ESTABLISHED. A known nonprivate public research source
classification is not a proof of private nonoverlap. Known or suspected
protected conflicts HOLD; no protected access, no native200 optimization.
Actual public fit/eval isolation, lawful use, role and history controls
remain mandatory. OmniL2L evaluation-only: no training/distillation, lookup
table, learned gate or other parameter fitting, raw redistribution. Keep
attribution and license obligations; unknown original per-row lineage is
disclosed, not legal certification. The pending role validator performs
only structural checks without admission. A01 independent exact result
acceptance and integration required before downstream consumption.
