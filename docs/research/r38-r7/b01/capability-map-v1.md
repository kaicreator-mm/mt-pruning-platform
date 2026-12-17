# B01 — Expert Capability Map v1

Measured on the real K64 Fusion model (`a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170`),
batch `r38-r7-b02-profile-v3`, source commit `b1a342750a704660e6962b878258219809d2e515`,
lease wall 503,803 ms, 256 planned training rows of dataset v1
(`50144c07c7bb0253f6e624a2c913c45fab4634b7a3824afbcab846a67cf4c878`), 483 s, peak 12,531 MiB
allocated. Receipt: `../b02/profile-v3.worker_receipt.json`. Nothing here is a quality result.

## Measure

For every expert of the four selected layers (3, 8, 15, 31) the summed routing weight over all
tokens (prompt and response) of the planned rows. Shares are fractions of a group's mass in that
layer: `pool share` is the expert's part of the routing mass that one capability pool receives,
`direction share` its part of one translation direction's mass. Pools: entity_poi,
general_retention, long_sentence, negation_roles, number_time_unit, rare_word_loanword.

Selected for F4, the two experts of each layer by mass (the registered rule):

| layer | selected | leading expert mass |
|---|---|---|
| 3 | 40, 31 | 6.63 %, 6.56 % |
| 8 | 19, 63 | 10.05 %, 5.96 % |
| 15 | 48, 10 | 10.90 %, 7.82 % |
| 31 | 24, 17 | 6.68 %, 5.65 % |

## What the map shows

**Heavy experts are flat across capability pools.** Among experts with more than 5 % of a
layer's mass, the pool share spreads by at most 1.5 points (layer 15, expert 48: 11.5 % on
negation_roles and rare_word_loanword, 10.0 % on entity_poi). No heavy expert of a selected
layer is a pool specialist by this measure.

| layer | expert | mass | my-zh share | zh-my share | pool share, min to max |
|---|---|---|---|---|---|
| 3 | 40 | 6.63 % | 6.6 % | 6.7 % | 6.1 % – 6.9 % |
| 3 | 31 | 6.56 % | 6.5 % | 6.6 % | 5.8 % – 6.9 % |
| 8 | 19 | 10.05 % | 9.8 % | 10.3 % | 9.6 % – 10.4 % |
| 8 | 63 | 5.96 % | 5.7 % | 6.2 % | 5.5 % – 6.2 % |
| 15 | 48 | 10.90 % | 9.9 % | 11.9 % | 10.0 % – 11.5 % |
| 15 | 10 | 7.82 % | 7.0 % | 8.7 % | 7.3 % – 8.4 % |
| 31 | 24 | 6.68 % | 4.1 % | 9.2 % | 6.0 % – 7.0 % |
| 31 | 17 | 5.65 % | 2.8 % | 8.5 % | 5.1 % – 6.1 % |

**Direction is the visible axis, and only in the lower layers.** Layers 3 and 8 are flat in both
directions (ratio at most 1.09). At layer 15 the two heavy experts lean to zh-my (1.20 and
1.24). At layer 31 experts 24, 17, 22 and 37 carry 2.2 to 3.0 times more zh-my than my-zh
mass, while expert 3 leans to my-zh (6.8 % against 1.5 %).

**Smaller experts carry the pool structure.** Below 5 % mass, pool shares vary more: layer 15
expert 23 (3.67 %) takes 5.2 % of negation_roles against 2.5 % of number_time_unit; expert 16
(3.97 %) 4.8 % of entity_poi against 3.4 % of negation_roles; layer 8 expert 55 (3.35 %) 3.9 %
of number_time_unit against 3.1 % of the two smallest pools.

## Boundary

This is a routing-mass description on the training rows. It follows R34 B03
(`../r00/history-index.yaml`, `R34-B01-B03`): routing overlap and hidden distance are not
quality, and an association with a pool or a direction is not ownership of that capability. The
map does not say what an expert computes, and it does not predict that adapting an expert
improves translation.

## Use in R7

- F4 adapts exactly the eight selected experts; the map fixes which ones, before any result.
- A "pool-specific expert substitution" (B03) has no support among heavy experts of the selected
  layers by this measure; a B03 hypothesis must name the mechanism that this map cannot see.
- The zh-my-heavy experts of layer 31 are the first place where a router calibration (B04) for
  zh-my would act; whether that helps is a measurement, not a consequence of the map.
