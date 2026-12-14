# Queue live resource reconciliation

At 12:57:14Z job_01M9TA1K0W008JYX4DEYFC2S6Z verified NGRAM and HIER transfer 40/40 each, both released rc0/tree terminated, current generation lease acquired12:51:29Z, deadline15:21:29Z, all four locks, 14181MiB/38%. Initial transfer coordinator lookup used incomplete unit name; job_01M9TA29MG00PE6N88WJYZYX99 verified actual unit el03-r38-r4-k96-engram-transfer-queue-v1.service active, generation worker PID39510 active, expanded coordinator active, 14183MiB/40%. No queue restart or new dispatch: existing active worker and queued expanded work are sufficient and should not be preempted. Latest exact readback job job_01M9TA30ZC0012VCXD9EHGWBKF:

```json
{
  "utc": "2026-12-14T12:57:56.730661+00:00",
  "selection": {
    "winner": null,
    "eligible": [],
    "criterion": "both unit margins +0.5, six controls positive and delta>=-1",
    "scope": "DEVELOPMENT_ONLY"
  },
  "progress": {
    "00-BASE.progress.ndjson": [
      "{\"tokens\": 56, \"seconds\": 307.1406760479995}",
      "{\"tokens\": 64, \"seconds\": 352.3700790389994}"
    ]
  },
  "completed": [],
  "expanded_next": {
    "utc": "2026-12-14T12:45:53.671761+00:00",
    "event": "NEXT",
    "key": "engram0",
    "batch": "r38r4-k96-expanded-engram0-20261214-v1"
  },
  "expanded_preflight": {
    "planned_contrast_forwards": 240,
    "base_generation_requests": 8,
    "conditional_candidate_generation_requests": 8
  },
  "gpu": "14183 MiB, 38 %"
}
```

No new parameter updates or quality acceptance. Earlier raw archival gaps remain.