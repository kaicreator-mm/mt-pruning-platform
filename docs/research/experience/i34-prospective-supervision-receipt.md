# I34 / EXP-179 prospective speech-act supervision census

Actual code 9f812b774dcd2cbea9a981170ee9dc2c1cdfa253; job_01M94CBQVG009R1S20WRGX370T exit 0; result SHA256 574a7d72ed900946664a8769d18beeec2745323d7eb7afea615602f2696742ec. Frozen TRAIN 81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018; DEV d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0. 82 prior base TRAIN IDs excluded by ID/source hash; exact DEV hash excluded. Narrow ending rules only, not complete speech-act coverage or representative rate.

| role | marker | eligible after exclusion | exact teacher prompt/EOS |
|---|---:|---:|---:|
| request | 34 | 27 | 27 |
| completed | 7 | 4 | 4 |
| future | 9 | 6 | 6 |

All 37 historical K128 records joined by identity and exact token prompt; 111 request/response/server log files verified; exact raw tokens/text. No new GPU calls for I34. Local review: all 37 appear role-consistent, but not all fully faithful. For example 001310 bus stop rendered as milestone, 000002 food/drink transliterations, 000528 freight vs fee, 001203 small fork vs shovel, 000262 afternoon time and send vs deliver, 001941 repair vs rectification, 000466 customer/recipient shift. Place names 000551/000555 not certified. 000319 receipt/invoice lexical distinction held. These are exclusions/holds for supervision rather than teacher failure at speech-act class. No teacher-as-gold.

Decision I34 COMPLETE_SCOPED_SUPERVISION_CENSUS_IMBALANCED. Six available natural future examples do not justify balanced and held generalization training by themselves. I35 selects 12 fit and 4 internal hold source bases from this census without new Fusion outputs; generate only changed-source K128 target for each, retain verified originals. Request/future suffix interventions are intentional semantic contrasts, not source equivalence. Require naturalness, actor, timing and facts in both target variants before training. Holdouts never used as targets. Do not treat source-distinct relative to historical evaluation as independent of pretraining/earlier fine-tuning. No new weight change, no K48.

Method: count eligible supervision separately from diagnostic failure prevalence. Join by exact token prompt plus source hash, verify raw files, explicitly account for label imbalance and non-role teacher mistakes. Freeze paired data splits by source identity rather than treating two variants as independent samples.
