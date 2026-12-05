# P0 native task gap and next restoration evidence (2026-12-05)

Actual inventory: p0-native-task-gap-v1/result.json SHA256 1ef2522aeb3ed023abd08bcc702801cebfa5bfedfcec7660599f27f5ff3fb10a, job_01M930R8TS00B7PAX8HSYRN1P4 exit0. 400 outputs, 1200 raw artifact SHA checks, identical teacher/Fusion request bodies, exact panel input IDs and declared model identities. Teacher Q4 partial offload vs Fusion MP deployment: the gap is not pure pruning causality. No new inference for this inventory.

| direction | teacher / fusion corpus chrF++ | paired teacher-fusion mean and descriptive 95% CI | teacher leads >5 / within 5 / fusion leads >5 | teacher/fusion length |
|---|---|---|---|---|
| zh-my | 40.069283 / 37.110449 | 2.815360 [1.777275,3.886398] | 32/61/7 | 0/0 |
| my-zh | 22.135310 / 19.432519 | 3.339203 [1.500151,5.294282] | 33/55/12 | 0/0 |

## Bounded builder source review

12 post-hoc diagnostic outputs selected by fixed script (four teacher-ahead, one both-low, one fusion-ahead control each direction, excluding 20 earlier component risk IDs). Some cases appeared in other prior studies; not twelve new independent cases or a representative error-rate estimate. Review is provisional, not an independent bilingual adjudication.

| ID | source-grounded observation | decision |
|---|---|---|
| zh-my:856 | Keep luggage in sight especially at border; Fusion weakens the specific visual-supervision instruction to not lose hold; teacher closer. | context/relationship fidelity |
| zh-my:82 | Raptor/Velociraptor and clawed feet more specific in teacher; Fusion loses specificity and uses dubious transliteration. | term/entity and anatomical relation |
| zh-my:55 | Nuclear power conditional broadly preserved, Fusion nuclear term is malformed and name transliteration differs. | terminology, not whole sentence failure |
| zh-my:418 | 340–500 million speakers, up to800 million comprehenders; Fusion approximately4.4/5/8 million and malformed double scale. | clear quantity/range/role failure, already known |
| zh-my:78 | Teacher conveys six-point lead, Fusion emits malformed "ခ alt" at the numeral; both-low reference score does not mean both factually bad. | corrupted numeric expression |
| zh-my:763 | Both convey flood of offers of free accommodation after emails; Fusion closer to reference style. | acceptable wording control |
| my-zh:82 | Raptor reduced to birds; clawed two legs changed to two toes; teacher preserves meaning with transliteration. | term/role |
| my-zh:358 | Both translate photon action; Fusion loses explicit light in "small particle". Gap of39.34 chrF++ greatly overstates actual semantic difference. | minor specificity, not severe whole-output failure |
| my-zh:418 | 340–500 million /800 million becomes400万/6000000万/60000000; teacher preserves magnitude. | clear quantity/range failure, already known |
| my-zh:457 | Zoom lens becomes retractable microscope; teacher correct zoom lens, "maximum light entrance" less idiomatic than aperture. | term/entity/concept |
| my-zh:21 | Burmese source itself appears malformed and inconsistent with Chinese reference, neither output reliably matches intended political quote. | uncertain source/reference, HOLD, not teacher target |
| my-zh:331 | Partizan club transliterations differ; both convey1995 best player; reference uses 游击队, not grounds to enforce name style. | acceptable wording control |

Do not treat the two language directions for line82 or418 as independent factual phenomena. Broad priorities: term/context discrimination and quantitative relationships, including ordinary source semantics; formatting/style secondary; no training on these native200 references or outputs.

## Existing train assets and negative training evidence

Frozen train2000 (1000 each direction) target token counts 163512 zh-my vs22089 my-zh (ratio7.40); dev400 32807/4328. Counts include target/EOS as stored, not actual optimizer denominators. Teacher selected per direction: zh-my Gemini605 DeepSeek130 ChatGPT116 K12891 Qwen4Max58; my-zh Gemini790 DeepSeek195 ChatGPT5 K1281 Qwen4Max9. Only92 of2000 selected K128 labels; original teacher outputs for4000 source records exist separately. Risk flags overlap: term_entity_domain98/120, quantity_identifier217/112, logic397/401, long3/159; technical domain36/40, entity domain74/80. These are historical risk tags and screened mixed-teacher labels, not gold and not independent frequencies.

Matched CE vs CE+KD12-step actual native200: zh-my32.817904 vs31.629962, length9 vs11; my-zh17.841233 vs17.677835, length0 both. Fixed-prefix NLL/KD improved but task did not. Result SHA77c867c85d4f33f8741e0eb1e14d1c68fd4c51c97524f4da5146b3b6055e08bb; matched training terminal38d24658a84ce53772a022e5404b45a6497121360c213fab21106cd905894e9f. Boundary weighted CE vs CE native200 zh-my31.930816 vs31.896266, my-zh17.100492 vs17.364871, intervals cross0 and no stable semantic repair; result8d6db827b2f041dacde68fb01e620f06c39493cb58881697691ee69532ea8f94. No repeat of either pilot. Neither used current Fusion start, so not a general negative conclusion. Training new recovery arm needs explicit reproducible initialization bridge from incumbent (GGUF deployment is not an NF4 optimizer checkpoint), clean optimizer, per-direction normalization, matched budgets, source-grounded teacher target and free-generation evaluation. Do not arbitrarily reuse old broken gradient accumulation or assume a bigger dataset alone solves the gap.

## Next actual P0 diagnostic wave

Prepare script 6a35f7be1d1683b22b4380cc3a868d1fb8c92723, job_01M930YYJP00PN6V6DTX7GDF1B exit0. 24 train split distinct groups, 12/direction, three per frozen historical risk stratum term/entity, quantity/identifier, logic, no risk; length stratified, exclude prior237 groups and normalized dev/native texts. Reused all4000 historical K128 journal inventory, pinned 10 journals; selected24 exact prompt/response/log SHA checks (72 artifacts). Panel SHA ed17889ee94aa1738fcbdd208aa460957ff4cc7ab11d9ffda7c8b344f6788441. This is train diagnostic not an independent holdout, and frozen prior risk flags not new Fusion-error selection. Actual Fusion-only native 24+2 determinism witnesses dispatched, eval plan3e92e774afe531f2d44e4d056f4f734e060fceca7fa9ff4137964bc3ae1b4524, controller job_01M9311W8X003PNCF8G9QQ6YMG running. Compare both actual outputs with admitted target and source before approving any additional training labels. Select one new matched recovery hypothesis only after results; no GPU training submitted yet. Preserve incumbent, quality gates and P2 pause.

## Actual P0 diagnostic terminal (EXP-091)

job_01M9311W8X003PNCF8G9QQ6YMG exit0 (36.753s), 26/26 Fusion requests, 24 distinct sources, two token-exact repeats. Native result SHA890f1c314049082cb87a72cd1e931cb95888f6006694f39301b262c06a9baf08. CPU paired reaggregation job_01M931AQV500QB0QXXF5MYMBQX exit0, 78 new raw artifact hashes, all24 request SHA match historical K128; paired-result SHA b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51. Corpus chrF++ relative to screened mixed-teacher targets K128/Fusion zh-my51.688862/43.173033, my-zh40.569882/41.008263; both directions no length for either model. Train diagnostics, not independent qualification.

Source review examples: zh-my train000159 loses D8714 and 8→6 minutes;000787 damages420/1360 yuan;000272 one quarter→half;001546 past→current inability;001370 returns→resale;001215 dog identity/prohibition weakened;000807 knitted gloves wrong;001453 10→11 AM;000989 deer→tiger. my-zh000552 11/28→2/27 plus deadline insertion;001161 wrong border place;000202 tamarind→sour peach;000252 after ironing→after power on;000462 first50 customers→first customer gets50 gifts. Reference score gains in my-zh don't imply semantic recovery. K128 has imperfect Chiang Mai/Lashio transliterations and rice variety specificity; it is not automatically a correct target. Controls include ordinary serious errors. Preserve risk stratification but do not rely on flags alone. Next matched restoration hypothesis must prioritize lexical/context/quantity-role fidelity over larger generic training, use source-confirmed targets, actual initialization bridge and direction normalization; no new training launched. P1 and P2 remain bounded/paused per priority.
