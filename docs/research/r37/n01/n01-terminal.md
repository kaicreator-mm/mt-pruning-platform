# R37.1 N01 terminal — scoped NO_GO_COVERAGE

The generation-2 pack is `PACK_CURRENT` at integration `165b52d3e8b35d153f225f2b6abee9cb5d2b107b` (#46/7493379742). This task consumes the independent pre-gate freeze #46/7491319055 and actual independent source-only result #46/7491357476 without another coverage experiment or semantic review.

- Ordinary sources: 32 per direction. Surface hits: 5 per direction.
- Independently usable coverage: zh→my 3/32; my→zh 2/32. Frozen threshold: at least 8/32 per direction. Even granting both compound HOLDs, neither direction reaches threshold.
- Unrelated challenge rejection: 8/8 per direction. This is narrow wrong-candidate screening, not a learned contextual gate; that gate and model inference are `NOT_RUN`.
- Disposition: `NO_GO_COVERAGE`; N02 is not admitted. Do not expand the 12 seeds, rerun the experiment, lower the threshold or move exposed source groups into another role.
- Exact archived evidence: `independent-pre-gate-freeze.md`, `independent-result.md`, and machine-readable `n01-terminal.json`.
- Local focused validation: 3/3 unit tests passed with exit 0 in isolated Python mode. No GPU, new model inference, training or protected-content access occurred.
- This is a bounded research negative, not a general refutation of conditional memory and not formal product qualification. Q02 is unchanged.
