# R38-R4 W1 long-context actual result — interim convergence

Scope: existing authored development prompts; K64 frozen model and trained M02 memory adapters. No new optimizer steps, no fit binding or promotion.

## Actual evidence
- Gateway job_01M9RDP6S000PQFJP3FYPT368Q: 18/36 long-context requests completed (b01–b03 terminal), b04 running under shared lease acquired 2026-12-13 19:03:39Z; 11411 MiB, sampled 40% utilization. All eight subsequent controllers observed waiting; at most 166 planned requests outstanding (50 free generation and 116 forwards, conditional). No duplicate launch.
- Job_01M9RDPJFV007R6EGMJFEY4AG5: b03 result SHA256 03bac5e13de88bc5f595ef7de95ec2d62b50cd920b10c26ee07d4c5e1e9112ee, release rc0/tree terminated, 6507680ms lease wall. zh-my BASE/NGRAM/HIERARCHICAL all 448 generated tokens, capped/no EOS, 1917.223/1919.810/1932.753s. Reference 353 incl EOS. my-zh all EOS at 55/54/55 tokens, 239.717/236.303/241.014s. The zh-my actual outputs retain several source facts but all end incomplete by protocol; two have replacement character at end. Not a proven loop or general EOS defect; natural alternative length and tokenization remain confounds.
- Source-grounded b03 my-zh: BASE misrenders configuration files as installation files and restore settings as retain original installation files; NGRAM improves latter wording to retain original settings, still not restore; HIERARCHICAL also distorts database backup. All three preserve several constraints including no deletion of old version. None fixes both target facts. Do not infer all technical terms fail.
- Actual CPU sacrebleu 2.6.0 job_01M9RDQ9DC00XZ0T1DGGP69JJJ exit0. First 18 rows: 15 EOS/3 caps; per arm zh-my 2/3 EOS, my-zh 3/3 EOS. b02 both directions excluded from reference scoring because asymmetric/incomplete reference; b03 zh-my capped excluded from complete-only score, not hidden from denominator.
| arm | zh-my EOS (3) | zh-my chrF++ complete valid n=1 | my-zh EOS (3) | my-zh chrF++ complete valid n=2 |
|---|---:|---:|---:|---:|
| BASE |2|43.729586|3|28.193766|
| NGRAM |2|45.329683|3|28.459931|
| HIERARCHICAL |2|45.261405|3|27.419041|
Metric nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0. Scores descriptive only; n=1/2 and observed errors prevent promotion. No independent-quality pass.

## Decisions and experience
1. No additional memory capacity search: actual technical long text shows surface changes and no termination gain. Keep NGRAM/HIERARCHICAL as research candidates pending other preregistered tests.
2. Actual future training should compare matched ordinary response CE against one source-verified semantic boundary contrast loss (13fa4b3) for numeral/technical term preservation; do not conflate EOS with semantic completion. EOS-specific changes require the queued long-eos and native baseline evidence, including incomplete vs complete sentence-boundary probabilities. No training on these diagnostic examples. No unsupported teacher labels or actual fit binding retry. Keep L02 attention-adapter evaluation separate from M02, X01 requires two independently positive mechanisms. 
3. Full-prefix generation cost is substantial (three b03 zh-my requests ~96 min); favor actual queued matched native baselines and bounded reference-prefix diagnostics for mechanism localization, then actual free-generation acceptance. Do not enlarge queue pending outcomes or spend V100 on redundant diagnostics.
4. Prior short resource wait risks remain; no worker failure assumed. Inspect terminal/lease evidence before any new decision. Conditional tasks may skip; do not count planned requests as completed.
