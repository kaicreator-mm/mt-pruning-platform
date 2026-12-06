# I33 / EXP-178 actual source-distinct speech-act contrast receipt

- Implementation: 15167a731ecdf35c1ad9abd5c69975cf143342ce, blob 53e1eacab229f5477daf6601f9049aa2a7334fba.
- Source census job_01M94BW9XD00G967V1Z56R2XNP: 47 journal pins, 76 base TRAIN IDs excluded (including variant suffixes) and matching hashes. Six source-only selected ordinary sentences; no native200.
- Preparation job_01M94BZ9SR006XWJMW17FTNF4B exit 0; panel 0fbaff0d19d4e8bec1633d2899e5121491153e71cf8e57a51a797f8eb3055c65; contract 3932aae310a87a5be2d883c2cc73292b5a5be697e26fc53ece5e9ef3a0f554ab; plan 4addd3bdfa05320f0761be0bfe8681b39f29d243d5b9353997becb27e16298c5.
- Execution job_01M94BZXFM00YMJKTDZPH9K8ED: GPU and CPU analysis both rc0; 26 actual requests, 24 unique model-prompt outputs EOS, two repeat controls exact; 78 raw files checked; result 6923a5349440e26d9a204c2bfebacdfba786b27e6d163a38cf34157510a2ca54; independent raw hash re-read job_01M94C2B3C006XECMHXREZJHA3 exit 0. Eval result d161981a1be24a439d1bd594d25a03ab7a175a6e1d49dec5b3c46342f5cad71f.
- K128 CPU-MoE14, Fusion full offload; matched requests, different placement. Local builder judgments, not independent gold.

| TRAIN suffix ID | original→contrast expected | K128 | Fusion | non-role fact note |
|---|---|---|---|---|
| 001326 | request→future | pass/pass | fail/pass | Fusion identical text: future arrival rather than request to send; retains material price list/deadline |
| 000249 | request→completed | pass/pass | pass/pass | QR, screen, payment retained |
| 000162 | request→completed | pass/pass | pass/pass | bank account, refund retained |
| 000400 | request→completed | pass/pass | pass/pass | full phone storage, unnecessary video deletion retained |
| 000733 | future→request | pass/pass | pass/fail | Fusion identical text; evening weakened to afternoon |
| 000116 | future→request | pass/pass | pass/fail | Fusion identical text, parcel rendered as 帕赛; teacher 外卖 is narrower than parcel; altered request's agency is not independently certified |

Speech-act class only: teacher 12/12, Fusion 9/12; pair correctness teacher 6/6, Fusion 3/6; request teacher 6/6 vs Fusion 3/6; completed and future categories each 3/3 for both. Request versus future pairs teacher 3/3 vs Fusion 0/3; request versus completed pairs both 3/3. Three Fusion pairs have identical full text despite changed semantic suffix (text equality only). Do not infer full-fact accuracy, population prevalence, isolated expert causal attribution or independent release qualification from this selected historically trained panel. I32/I33 combined evidence supports a narrower prospective request/commitment confusion, not a universal request deficit.

Decision: I33 COMPLETE_SCOPED_SOURCE_DISTINCT_PROSPECTIVE_ROLE_GAP. Next use existing frozen TRAIN teacher records to locate source-distinct ordinary prospective request/commitment examples and compatible teacher-positive supervision, then compare matched CE vs a single role-contrast recovery mechanism only if sufficient unambiguous training/retention examples are grounded. Prior negative first-divergent training results constrain admission; do not repeat generic coefficient sweeps, train on exposed evaluation pairs, or assume suffix is first divergent target token. No new training admitted now, no model change/promotion, I07 blocked, K48 paused.

Method: base-source ID normalization + source hashes prevent variant leakage; contrasting semantic markers with matched natural translation separates modal/temporal state from lexical fidelity. Report subgroup transfer, positive controls and collateral facts separately; qualify teacher placement ahead of dispatch. Do not use a changed source's original reference or teacher as universal gold.

Resource: GPU released 0 MiB, shared locks free, disk free 124909899776 bytes. No redundant build output generated or removed.
