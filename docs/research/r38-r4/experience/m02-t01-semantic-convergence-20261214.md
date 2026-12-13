# R38-R4 semantic convergence: actual memory diagnostics and long-context error analysis

Scope: development-only, independently authored examples, frozen K64 target and existing trained adapters. No new fit execution, data-role assignment or promotion.

## Actual results
- Gateway job_01M9R74VVX008412ZS99P1PK3R: error-family 8/8 EOS, release rc0/tree terminated, 11040 MiB peak; result fe8d90afd46a10be50445b9150caa954f9bc38caefabeb9911ffc7e2de64ca2f. All four arms retain negation and door number in zh-my. Hierarchical changes my-zh quantity correction phrasing, all retain correct fact (two not three). No established quality gain.
- Contrast/EOS 24 pairs/48 forwards complete, release rc0/tree terminated, peak11064 MiB; result d7c1df957fad4851bbf79e911635b97a00d3e1dcf53a97aaadf66886d4283ada. job_01M9R75MJT00VRJPVK9PZE146D directional mean normalized correct-minus-wrong logp margins (two cases per direction, higher better):
| arm | zh-my | my-zh | macro |
|---|---:|---:|---:|
| BASE | .471041 | .642700 | .556870 |
| UNIGRAM / T01_CE | .482057 | .606108 | .544082 |
| NGRAM | .473890 | .650997 | .562444 |
| HIERARCHICAL | .462176 | .690635 | .576406 |
| T01_ERROR_CE | .484191 | .626905 | .555548 |
All 24 correct alternative EOS ranks=1; all four cases per arm prefer correct by both total and mean logp. This is a small teacher-forced screen, not long free-generation termination qualification. Correct/wrong token lengths differ in zh-my, do not interpret mean margin as calibrated probability. Hierarchical's macro gain is driven by my-zh time, not zh-my.
- job_01M9R77PP900Z8TSJAP0A5AWXX: actual CPU weights_only tensor comparison confirms M02 UNIGRAM/12.pt and T01 CE/12.pt all four learned tensors exactly equal (table, key, value, query_scale), despite different checkpoint archive SHA. Count as one model identity for matched evaluation only; no duplicate training or statistical independence.

## Long-context live queue and source-grounded defects
job_01M9R75ZF10035MSVCNSG4JD76: existing six-batch/36-request queue, b01/b02 complete, b03 running; no competing dispatch. job_01M9R76DEM005QBMVAHCHC3XG5: first 12/12 EOS, b01 result 3b685c0bf9b732d2639ee105786d42efe6bd7cd70543d3320f5c40d07d6c8f7d, b02 result 8c8f58c58f33412f5968ba0e4e60d401bf56d479e0d1452f89875dcd3249adac.
- b01 zh-my both memory arms alter text but all use signboard (ဆိုင်းဘုတ်) instead of shelf (စင်); my-zh all confuse packaging materials with packed goods. No confirmed correction.
- b02 zh-my all three translate 24/42 as Burmese digits ၂၂၄/၄၁၂ (224/412); retain 12+12 delivery schedule. my-zh all translate 42 as 40. These are source-grounded quantity errors, not merely reference similarity.
- b02 reference defect: Burmese GROUPS[1] lacks second Chinese sentence regarding first delivery12 and remaining12 next week. Thus zh-my reference incomplete; reverse source lacks those facts while Chinese reference adds them. Do NOT treat absence of delivery schedule in reverse output as error or source-complete reference. Exclude b02 both directions from paired reference-based ranking, preserve original frozen evidence and use only source-grounded facts. A proposed correction for a future separately versioned evaluation reference is “ပထမအသုတ်မှာ ဆယ့်နှစ်ခုသာ ပို့ပေးဖို့ လိုပြီး ကျန်တဲ့ ဆယ့်နှစ်ခုကို နောက်အပတ်မှ ပို့ပေးပါ။” (requires bilingual verification; not applied to running queue or fit). Other remaining group references require source completeness checks before scores are interpreted.

## Research decisions
Prioritize zh-my quantity/terminology preservation and complete generation; the existing adapter changes surface text without repairing observed errors. Do not expand memory capacity based on this screen. Use disjoint, source-verified examples and matched CE vs one targeted semantic-span objective when training eligibility and execution conditions are met, avoiding reuse of the diagnostic panel for training. Preserve direction-balanced evaluation and distinguish EOS from semantic completeness. L02 full-prefix engineering independent of R01 cache qualification; do not replay refused fit operation. Existing queue remains active; no additional GPU reservation, no new training steps, no new Task DAG nodes. X01 combined Loop/Engram candidate remains conditional on distinct positive evidence, not proxy-margin improvement alone.