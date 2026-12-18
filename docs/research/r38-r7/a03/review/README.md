# Semantic marks and the bound review on SCREEN-64

Authored classes of the generated arms on the 64 screening rows of the A03 panels. Each line
of a marks file is `KEY ARM CLASS FACTS [FLUENCY] : NOTE`, where KEY is the first twelve signs
of the token-record hash, CLASS is `correct`, `minor` or `major`, FACTS is `kept` or `lost`,
FLUENCY (`natural`, `awkward`, `broken`) appears on zh-my rows only, and NOTE is an English
description without the text of the sentence. The texts, token ids and outputs stay on the V100.

The marks are the input of the bound review (`scripts/r38_r7/a03/review_panel.py bind`), which
checks every `same_as` against the output hashes and applies the frozen rules. On the V100 the
marks are kept by row key and text hash (`marks_db.py`), so an output that repeats the text of
an earlier marked output carries that mark without a new line.

## The four arms, authored 2026-12-17 and 2026-12-18

`screen-s0-marks.txt`: S0 (un-tuned K64 Fusion, full-prefix batch `r38-r7-a03-torch-s0-screen-v3`).
`screen-t0-marks.txt`: T0 (original K128, native batch `r38-r7-a03-native-t0-v3`).
`screen-t1-marks.txt`: T1 (existing K96 swap8, native batch `r38-r7-a03-native-t1-v3`); twelve
T1 outputs are the text of T0.
`screen-s1-marks.txt`: S1 (K64 with the R5 attention adapter B01@128, full-prefix batch
`r38-r7-a03-torch-s1-screen-v3`); twenty S1 outputs repeat an earlier marked text without a
line: twelve the text of S0, one the text of T1, seven the text of F2@64 only (F2@64 is the
attention-adapter control of B02; its output equals the S1 output on twenty rows in all).

| direction | arm | correct | minor | major | Burmese fluency natural / awkward / broken |
|---|---|---:|---:|---:|---|
| my-zh | S0 | 25 | 4 | 3 | — |
| my-zh | S1 | 25 | 4 | 3 | — |
| my-zh | T0 | 32 | 0 | 0 | — |
| my-zh | T1 | 29 | 3 | 0 | — |
| zh-my | S0 | 21 | 10 | 1 | 27 / 5 / 0 |
| zh-my | S1 | 18 | 10 | 4 | 26 / 5 / 1 |
| zh-my | T0 | 26 | 6 | 0 | 28 / 4 / 0 |
| zh-my | T1 | 20 | 12 | 0 | 26 / 6 / 0 |

Most minor rows of T1 in zh-my are verbose sentences stopped by the length cap near their end;
its two rows with a lost fact are a tomato in place of the onion and colourful flowers in place
of yellow ones.

## Bound result of 2026-12-18

`a03/baselines-v3-20261218.json`: the mechanical analysis (`analyze_baselines.py` at `06436af5`;
the four batches at `455f9627`) and the bound semantic review, 64 rows. The analysis step of the
base stage had stopped before any result existed (`experience/a03-analysis-argument-order-20261218.yaml`);
the result was produced afterwards by hand from the same four batches. The bound classes equal
the authored classes above. Capped outputs on these rows: S0 4, S1 5, T0 5, T1 5, all in zh-my.

Paired chrF++ on the same rows (32 per direction), first arm minus second:

| pair | my-zh delta | family bootstrap 95 % | better / worse / same | zh-my delta | family bootstrap 95 % | better / worse / same |
|---|---:|---|---:|---:|---|---:|
| S1 - S0 | +0.0197 | -0.98 .. +1.14 | 12 / 9 / 11 | -0.2167 | -2.43 .. +1.91 | 15 / 14 / 3 |
| S0 - T0 | +1.2353 | -3.24 .. +6.22 | 12 / 19 / 1 | -2.2187 | -4.61 .. +0.13 | 9 / 22 / 1 |
| S1 - T0 | +1.2550 | -2.85 .. +6.34 | 11 / 19 / 2 | -2.4354 | -4.63 .. -0.01 | 7 / 25 / 0 |
| S0 - T1 | +3.0812 | -0.60 .. +7.60 | 14 / 18 / 0 | -0.0852 | -2.22 .. +1.89 | 12 / 19 / 1 |
| S1 - T1 | +3.1009 | -0.52 .. +7.76 | 12 / 18 / 2 | -0.3019 | -2.96 .. +2.19 | 14 / 18 / 0 |
| T1 - T0 | -1.8459 | -3.80 .. -0.09 | 6 / 15 / 11 | -2.1335 | -4.04 .. -0.03 | 9 / 21 / 2 |

Class transitions of the first arm against the second (rows with a better class, rows with a
worse class, new errors, new major errors, recovered errors):

| pair | my-zh | zh-my |
|---|---|---|
| S1 against S0 | 0 / 0; new 0, major 0, recovered 0 | 0 / 5; new 3, major 3, recovered 0 |
| S0 against T0 | 0 / 7; new 7, major 3, recovered 0 | 1 / 6; new 6, major 1, recovered 1 |
| S1 against T0 | 0 / 7; new 7, major 3, recovered 0 | 0 / 8; new 8, major 4, recovered 0 |
| S0 against T1 | 1 / 6; new 5, major 3, recovered 1 | 6 / 5; new 5, major 1, recovered 6 |
| S1 against T1 | 1 / 6; new 5, major 3, recovered 1 | 4 / 8; new 6, major 4, recovered 4 |
| T1 against T0 | 0 / 3; new 3, major 0, recovered 0 | 1 / 7; new 7, major 0, recovered 1 |

Semantic accuracy and severe error rate: S0 0.781 / 0.094 (my-zh) and 0.656 / 0.031 (zh-my);
S1 0.781 / 0.094 and 0.563 / 0.125; T0 1.000 / 0.000 and 0.813 / 0.000; T1 0.906 / 0.000 and
0.625 / 0.000.

**Reading.**

- K128 against the un-tuned K64, the objective of R7: in zh-my K128 is ahead by both measures
  (S0 minus T0 -2.2187 in chrF++, 26 against 21 correct rows). In my-zh chrF++ does not
  separate the models (the interval of +1.2353 covers zero) while the authored classes do: 32
  against 25 correct, three major errors of S0 against none of T0.
- B01@128, the frozen R5 candidate, against the un-tuned K64: no advantage on these rows. chrF++
  is tie-level in both directions. In my-zh the classes are the same on all 32 rows (12 outputs
  are the same text). In zh-my no row improves and five rows have a worse class: three new
  errors (two minor, the deck of the ship becomes a pastry tray and the heiress becomes a
  princess; one major, a phrase repeats until the length cap so that the clause about the word
  processor is lost) and two rows that fall from minor to major (a white hoodie becomes a
  yellow garment; sweaters become footwear). Three new major errors in all, none recovered.
- K96 lies between the two in my-zh by classes (29 correct) and beside S0 in zh-my (20 against
  21 correct; chrF++ -0.0852 for S0 minus T1).

**Boundary.** One author, 32 rows per direction, development panel; not an independent
evaluation. In my-zh chrF++ and the authored classes disagree in sign between K64 and both
larger models: K64 has the higher chrF++ and the lower class. chrF++ on these short my-zh rows
is not read alone.

**Scope of the statement.** A baseline carries no screen of its own and nothing is adopted or
demoted here. The adoption of B01@128 in R5 was decided on the R5 rows under the R5 rule and is
not re-decided on these rows. What these rows state is that on the R7 screening rows the
un-tuned K64 is at least as good as B01@128, so every R7 candidate keeps its comparison with
both.
