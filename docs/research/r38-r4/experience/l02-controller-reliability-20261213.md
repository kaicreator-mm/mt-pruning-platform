# L02 controller reliability focused delta (2026-12-13)

Source integration 674610cf806c1d1ad5d299cd73a9b81c2b23cca7; merge current design base 8a0ad8dd6c57640dd1f240f47aba2bfcd7a8ab0a into e1310095eec86abba570d01afd9440932ca8efb0 (disjoint files; prior pins unchanged). PR149 only.

- Reserve run claim and receipt before lease launch. Retain claim on interruption, write final receipt atomically; prevent stale receipt collision, custom receipt inside run, and previously recorded batch reuse. Unknown GPU state refuses by default.
- Terminal needs rc=0 plus new paired acquire/release records matching batch, holder, project, kind, unit, successful tree termination; reject truncated/rotated ledger; worker and driver terminal totals must match 24/24 updates, 8/8 attempts scored, 6 checkpoints; no promotion.
- Guard lease before expensive model binding and again after binding. No modification of model/training logic or data gates.
- CPU mocked focused regression on aliyun-sg, temporary directory only: 10/10, exit 0, Gateway job job_01M9QVJ1X700JC42K0V3TQ1J78. Historical 83/83 and prior GPU chain are inherited evidence, not rerun. No live lease, V100, fit data or real tokenizer touched. Test uses observed R38-R2 lease record shape; live queue compatibility and deployment remain unverified. No formal DAG closure.

worker_sha256=2df3f71802cfd57d3475cc378f8684422678c503c34ec1729d3be85b0feb03a1
test_sha256=56333f2239bcabc0ad31afcf8af06592cae87c90b052f626c22484e616e2bb12
