# R38-R4 numeric contrast token geometry, score interpretation, and early diagnostic raw backfill (2026-12-14)

## Actual live status
Initial Gateway job_01M9RQES7Q0010WMXFKMYS2ASQ 2026-12-13T22:13:03Z: b01–b05 complete, 30/36 long-context outputs, GPU11411 MiB/39%, unified queue active invocation45af924fac8749e198f99351c21de25c WAITING_CURRENT_LONG_CONTEXT. Last successful status job_01M9RQH52F00SD4VR6XA9YHJVK at22:14:22Z: 30/36 unchanged, same last queue event, GPU11411 MiB/39%. No new worker dispatch or actual successor result observed, no preemption or queue change. Sampled utilization not averaged utilization.

## Actual CPU tokenizer geometry audit
Gateway job_01M9RQFM9P00JMK9EA7RTP53HW, existing CPU-visible Python and pinned target tokenizer SHA256 ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7, exact live successor source SHA256 1b0473289ea9e6bb24f1cd28bcdeb6ce29bd65552d9a91582230f7c2f345847b. Read only static authored CASES from numeric v3 via AST, no fit loader, no protected evaluation or target model inference. Six cases, three target alternative families with word/digit source variants. Source bafe65f1d9130ee7e5c99a9eb832d93512a96798, complete result 69e764314e49a02d34989439e80008f2619743bf.
- zh-my 36 vs336: correct35, wrong37 content tokens, common prefix16 and suffix19. First differing IDs214/211. Wrong inserted IDs211,50379.
- zh-my 57 vs517: correct32, wrong34, common prefix12 and suffix20. First differing IDs215/209. Wrong inserted IDs209,50379.
- my-zh 36 vs336: both6 content tokens, prefix2, suffix3, first differing IDs2357/25113 (standalone decoded 36/336).
- Each family repeated for word/digit source representation; six rows, not six independent target geometries. EOS excluded from content lengths, appended identically to each candidate by actual worker. In Burmese examples entire correct target is common prefix+suffix; independent decoding of inserted partial-byte span returns replacement characters. This is a token boundary effect, not evidence of corrupt target string, and not a semantic span decoder. First differing token isolates a local decision under shared history; identical suffix token IDs do not imply equal conditional probabilities after divergent prefixes.

## Independent chat CPU scoring counterexamples
Source scripts/r38_r4/m02/numeric_margin_counterexamples.js commit19fc0eda718e92dd03c956ed93f4d8f7864d941e. 24 deterministic authored log-probability arrays (six geometries x four regimes); not probabilities from Hy-MT3, no optimizer or inference. Identical common prefix scores, six margins first/content sum/content mean/total sum/total mean/EOS. Full per-token arrays and margins committed d2f9db1f9c2cda87ae29d5fa84e673c67619ad41 and read back 24 rows. Callable pure JS function uses pinned geometry result. 
| Authored scenario | n | first vs total sum sign disagreements | first vs content mean | sum vs mean |
|---|---:|---:|---:|---:|
|Equal per-token likelihood|6|4|0|4|
|First divergence vs suffix|6|6|6|0|
|EOS override|6|6|0|0|
|Length normalization conflict|6|4|0|4|
Example case0: equal likelihood first0, total sum+4, total mean0; local divergence +1 but later suffix favors wrong total -33; EOS case content sum+5 and first+1 yet total sum-9.9; length-normalization conflict first-.08/content mean-.04343 but total sum+2.48. These are constructed counterexamples, not observed failure rates or accuracy. No score alone serves as actual numeric correctness; report total/content/mean/EOS separately. Existing numeric v3 saves paired mean/sum/content/EOS fields, but no first-divergence logits. Existing Engram position v2 provides first-divergence margins for BASE/FULL/PROMPT_ONLY/CONTINUATION_ONLY/MASKED_OFF, not NGRAM; route observer adds BASE-only local geometry. Do not imply all numeric arms have first-divergence logits or reconstruct them from aggregate scores. Compare local and global measurements only for actually matched arms. No duplicate GPU dispatch justified; wait for actual existing results before deciding whether a further targeted measurement is necessary. Do not use these authored development cases as fit labels.

## Historical raw archive backfill
Gateway directory inventory job_01M9RQHJCE00RY2GMAFBVNN1S3 and archive job_01M9RQJ5DP00F94Q69GYKWJV2X. Three early existing development diagnostic batches, no rerun, no training input/weight export. Exact files:
- m02-r38r4-error-family-20261213-v1:8 results,8 attempts,3 controller/terminal/aggregate.
- m02-r38r4-gen-ablation-20261213-v1:6 results,6 attempts,3 controller/terminal/aggregate.
- r38r4-contrast-eos-20261213-v1:24 results,0 per-case attempt files observed,3 controller/terminal/aggregate. No invented missing attempt files.
61 original JSON files + manifest =62 entries, each original SHA256 and ZIP integrity verified before upload. GitHub commit38afca2ab1e2df2bf311241c2a798d1f054df08e, file docs/research/r38-r4/experience/artifacts/early_diagnostics_raw_backfill_20261214.zip, bytes34306 SHA2564c21d896960cf118912e36ebab7de9b975d58e751235652dced264abb23e9d97, Git blob d4453c8b158b9843e939d0c0d2558d9f5ae5a665, byte-identical readback and companion checksum. Prior W1 and 30-output ZIP unchanged. This closes scoped raw output/receipt gap for these three batches, not entire older GPU history. This turn all reported operations succeeded; all counterexamples, non-discriminating sign outcomes and scope caveats preserved. 
Cumulative17 synthetic model studies/1489 configurations/48850 toy updates/1980 calibration trials/53 previous authored semantic diagnostics unchanged; new6 tokenizer geometry records and24 authored scoring counterexamples tracked separately. No new actual parameter training or model inference, no fit retry, no DAG closure, no quality promotion.
