# Semantic marks on SCREEN-64

Authored classes of the generated arms on the 64 screening rows of the A03 panels. Each line
of a marks file is `KEY ARM CLASS FACTS [FLUENCY] : NOTE`, where KEY is the first twelve signs
of the token-record hash, CLASS is `correct`, `minor` or `major`, FACTS is `kept` or `lost`,
FLUENCY (`natural`, `awkward`, `broken`) appears on zh-my rows only, and NOTE is an English
description without the text of the sentence. The texts, token ids and outputs stay on the V100.

The marks are the input of the bound review (`scripts/r38_r7/a03/review_panel.py bind`), which
checks every `same_as` against the output hashes and applies the frozen rules. Until the bound
review exists, the counts below are authored classes, not a result of the analysis script.

## S0, T0 and T1, authored 2026-12-17 and 2026-12-18

`screen-s0-marks.txt`: S0 (un-tuned K64 Fusion, full-prefix batch `r38-r7-a03-torch-s0-screen-v3`).
`screen-t0-marks.txt`: T0 (original K128, native batch `r38-r7-a03-native-t0-v3`).
`screen-t1-marks.txt`: T1 (existing K96 swap8, native batch `r38-r7-a03-native-t1-v3`),
authored 2026-12-18 beside the S0 and T0 marks; twelve T1 outputs are the text of T0 and keep
its mark without a line.

| direction | arm | correct | minor | major | Burmese fluency natural / awkward / broken |
|---|---|---:|---:|---:|---|
| my-zh | S0 | 25 | 4 | 3 | — |
| my-zh | T0 | 32 | 0 | 0 | — |
| my-zh | T1 | 29 | 3 | 0 | — |
| zh-my | S0 | 21 | 10 | 1 | 27 / 5 / 0 |
| zh-my | T0 | 26 | 6 | 0 | 28 / 4 / 0 |
| zh-my | T1 | 20 | 12 | 0 | 26 / 6 / 0 |

Most minor rows of T1 in zh-my are verbose sentences stopped by the length cap near their end;
its two rows with a lost fact are a tomato in place of the onion and colourful flowers in place
of yellow ones.

Class transitions T0 against S0: my-zh 7 rows better, 25 same, 0 worse; zh-my 6 better, 25
same, 1 worse (one row where S0 is complete and T0 is stopped by the length cap).

Paired chrF++ of the two batches on the same rows, computed from the batch records before the
official analysis (which waits for S1):

| direction | S0 mean | T0 mean | paired delta S0 minus T0 | S0 better / worse / same | family bootstrap 95 % |
|---|---:|---:|---:|---:|---|
| my-zh | 22.1845 | 20.9492 | +1.2353 | 12 / 19 / 1 | −3.06 .. +6.41 |
| zh-my | 31.6608 | 33.8795 | −2.2187 | 9 / 22 / 1 | −4.67 .. +0.20 |

Capped outputs: S0 4 (all zh-my), T0 5 (all zh-my). The length cap is 1.5 times the reference
length; every capped output of both arms is a verbose Burmese sentence cut near its end.

**Boundary.** One author, 32 rows per direction, development panel; not an independent
evaluation. The two measures disagree in direction on my-zh: chrF++ does not separate the two
models there while the authored classes do (S0 has three major errors on my-zh, all wrong
nouns or a stated outcome the source leaves open). Neither measure substitutes for the other.

Recurring errors of S0 on these rows: a wrong noun in place of the right one (mustard and
onion, lipstick, shoelaces), a lost number (three times), a stated outcome where the source
asks a question, and verbose Burmese that reaches the length cap.
