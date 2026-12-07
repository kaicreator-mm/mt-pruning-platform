# R35 wave02 / EXP-293 — L02/W02 actual local training terminal

Contract 91e575e5511932006d6df26971b819b5a9ce15b9 SHA256 a8d85a98704dab918f9606db58e1822436c23a097d2788266b5f3e23aac42ce9, code 767470bbe0573f1ab5c3ba4488b9b16314ee9e99 SHA256 65e2e352615421b6be043881fc350c379e024610e019cae3992ef6481c4d2dda. Actual CPU lease job_01M982F7MJ00EDWVH3HT5DBWQD rc0, 28.388s wall, 776.2M peak. Exact source receipt and full Fusion model hash, 64 historical source captures and relevant weight hashes verified. 64 fit/64 held states; 64 steps per arm, Adam .003, zero-output initialization, equal direction/phase/source weighting, no held gradient. Exact deployed selftest job_01M982EQDQ00Q40DQFY03CQ9X8. Two initial SSH banner timeouts (jobs job_01M98295ZE000MGZN1KEPJFFPP/job_01M982A6YP00N0KCX9313DVDJW) recovered without duplicate dispatch. One concurrent-job-limit readback rejected, later actual readback succeeded. No GPU inference.

Machine [result](wave02-local-training-result.json) 98d7fe3bbb4752b441ed240809849a40bf3d4e0b; actual source receipt SHA256 6e89ed2b943013c03371af2357d43ac66d110e20443ab650bec98c477d113a71. Four FP32 NPZ artifacts verified by job_01M982GJZ800QP2X7AC4FTWVA3, retained on source host. Full channel indices in source receipt; GitHub summary carries manifest digest.

| arm | held zh-my | held my-zh | fit loss initial→final |
|---|---:|---:|---|
| L15→16 direct |1.204347|1.238766|—|
| donor rank32 |.688252|.704126|1.571812→.130019|
| zero base rank32 |.528026|.515321|1→.071699|
| W activation untrained |.250907|.301863|—|
| W activation rank8 |.224542|.276124|.025837→.000587|
| W magnitude rank8 |.318281|.318392|.277370→.003128|

L02 relative improvement 42.85%/43.16% over raw donor, but worse than matched zero-base control by30.34%/36.64%; held prefill .298170/.292356, decode1.078333/1.115895, worst .815114/.950238. Both directions fail absolute, phase, worst-source, matched-control criteria. L03 not admitted. Not a full recurrent block or physical layer sharing test.

W02 activation mask + trained expert rank8 improves untrained10.51%/8.53%, versus trained magnitude29.45%/13.28%. Fit source error .018667/.018433, held prefill .055747/.051909, held decode .393337/.500340 (my-zh slightly worse than untrained .499571), worst .290547/.311555. Fails absolute, worst, my-zh gain and phase gates. Theoretical gross L15 bank saving56,623,104B; F16 factors2,621,440B, hypothetical net54,001,664B before metadata/alignment; not actual physical savings. W03 not admitted. Real gradients and matched controls, not actual free-generation quality or semantic pass. No further rank or width sweep.

N01/M01 remain independent READY; previous statistical grapheme and mask-swap negative results inform distinct probes, no new result yet. Original formal quality/capacity gates unchanged.