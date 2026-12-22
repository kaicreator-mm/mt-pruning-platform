# R39-R2 bidirectional adapter cross-check and fixed shrink

## Completed cross-check

The three-arm run at f4249549 completed with exit 0. All three 192-row
record hashes match their receipts. The V100 lease was released. The
reserved development panel SHA256 is
c96954ddcd54585be8745571c5e4f3b6a72aae33a7975c6988e6c13453ef1430.
This panel has 12 families per direction, 8 rows per family. It shares
synthetic lineage with training and is now exposed for development.

| Candidate vs base | my→zh sentence / corpus Δ | zh→my sentence / corpus Δ |
|---|---:|---:|
| attention seed1 | +3.8388 / +3.7943 | −2.5510 / −2.4473 |
| bidirectional | +4.5641 / +5.0067 | −0.8467 / −0.7978 |

The 1,000-resample paired family-bootstrap corpus intervals for bidirectional
are [3.247, 6.589] and [−2.322, 0.575]. For seed1 they are [2.320, 5.409]
and [−4.184, −0.901]. No budget hits or empty outputs. Digit flags for
zh→my were 16 base, 18 seed1, 15 bidirectional. Flags need semantic
interpretation. The original historical dev192 shows a different zh→my
result. The cross-check does not establish release eligibility.

## Next experiment

Register one fixed 0.5 interpolation of the bidirectional LoRA delta.
The original rank-16 A/B tensors remain unchanged. Standard LoRA alpha
changes from 32 to 16, taking alpha/r from 2 to 1. Check the actual tensor
shapes, finiteness, sampled delta scaling and exact source hashes on CPU.

Evaluate the single candidate on the reserved development panel and
historical dev192, using the original decoding and budgets. Reuse the
already generated base and bidirectional controls. Report paired sentence
and corpus scores, family-bootstrap intervals, and output flags. Retain
the historical mechanical gate and generate its blind sheet only on pass.

This is an exploratory test of whether a smaller update reduces the
directional regression. The coefficient was chosen after seeing the
cross-check, so both panels are development evidence. No coefficient
sweep, automatic promotion or protected evaluation access. Further
training needs a new hypothesis or genuinely new source families.
