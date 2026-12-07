# R34 D03 dev02 actual screening — Gate admitted to native200 research only

Actual GPU job job_01M97VPDRT00M86GKBD0FRNCAV rc0, all54 requests (16 unique +2 repeated per arm), sampled peak within V100, lease released. Actual result SHA256 e10361cde073fe5b40b66075db520772adcef137e6f3d0e006628d6cc8183bff; readback job_01M97VT7F800T71EK6W8NXJW2V and job_01M97VWB4T00XKMHMZ040EPF8N, latter verifies exact six repeat text/tokens and journal hashes. [Actual outputs and metrics](wave06-dev02-actual.json) commit ed6a1c36ca2dcd541a94c9071d510da907cca560.

| arm | zh-my chrF++ | my-zh chrF++ | decode tok/s | prefill ms/token | peak MiB | length |
|---|---:|---:|---:|---:|---:|---:|
| Fusion | 45.555854 | 31.234710 | 114.746905 | .684641 | 11293 | 0 |
| Down | 44.368727 | 34.303797 | 119.496065 | .738859 | 11089 | 0 |
| Gate | 46.277207 | 32.903693 | 114.956432 | .745756 | 11089 | 0 |

Down delta -1.187127/+3.069087 fails directional nondecrease; decode104.139%, prefill107.919% relative baseline. Gate +.721353/+1.668983, decode100.1826%, prefill108.9266%, -204MiB, equal bytes and zero extra truncation pass all numerical/resource gates. All zh-my arms have eight heuristic repetition flags; source review below sees no corresponding novel severe repetition (flag not semantic verdict). Gate digit flag absent vs one Fusion and Down. No result about precision transfer beyond this small panel.

## Source-grounded builder comparison (all16)
This is scoped comparison of actual outputs to source/fact, not independent bilingual gold. P=preserved named meaning, partial=loss/addition, F=material error, shared=unchanged pre-existing limitation. The important decision is severe *new* regression versus Fusion, not a claim of zero errors. No uncertain severe case on Gate identified in this limited builder review.

| row | Fusion | Down | Gate | source-grounded notes |
|---|---|---|---|---|
| 01 | P | P | partial | Gate preserves deadline before month-end, but "instead of next month" drops precision "beginning of next month"; minor contrast specificity loss, not opposite deadline. |
| 02 | F | F | partial recovery | Fusion wrong twenty vs twelve, odd bottle noun; Down one per box/ten boxes vs 12/5. Gate restores twelve per box and five boxes; adds "medicine bottle", unjustified product specificity; purchase rather than order also shared. Named quantity restored, not fully faithful. |
| 03 | P | P | P | Identical network disconnect/save first/do not close. |
| 04 | P | P | P | Three business days and refund preserved, account destination less explicit in all; Down refund wording differs. Gate identical Fusion. |
| 05 | shared | shared | shared | Morning cover colleague and return later; identical text uses evening/late day for afternoon, no new regression. |
| 06 | shared | shared | shared | Wet clothes hung, do not place in drawer; imperfect balcony word and drawer vs cabinet already present. Gate only location case wording differs; no restored full fact. |
| 07 | P | P | P | Export tables, old files not yet importable; Gate minor orthographic issue. |
| 08 | P | P | P | Identical train gone, switch bus. |
| 09 | P | P | P | Identical 9:30 and one hour. |
| 10 | P | P | P | Identical tax included/no additional pay. |
| 11 | P | P | P | Identical no water/do not switch motor on. |
| 12 | P | P | P | Identical wages/bonus separate. |
| 13 | P | P | P | Identical call mother before leaving. |
| 14 | P | P | P | Identical yesterday vegetables/fridge. |
| 15 | P | P | P | Reopen/restart device, stored data not lost, all meaning consistent. |
| 16 | P | P | P | Identical finished exam/students wait outside room/classroom. |

Gate has two explicit non-severe lexical/specificity caveats (01/02) and shared imperfect facts (04/05/06); no severe new regression identified vs Fusion. Do not label it fully correct or use small panel to establish language generalization. Actual first pass: Down closes research route on directional gate, no native200. Gate only passes prospective research continuation, exact model SHA e2fe80c3a07f9bbc6d94d833cd920d60ec99b2cd5377951f9ec8d635b31ad641. Native200 remains exposed development and requires >=39.069/21.135 individually plus source semantic and actual cost comparison; #13 independent remains conditional, no product qualification. No tuning, third candidate, new training, or revised thresholds. Native200 historical exact Fusion baseline result SHA 4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74, 37.110449/19.432519, historical runtime profile same, reuse with raw request parity and pinned scorer verification rather than rerunning baseline. 
