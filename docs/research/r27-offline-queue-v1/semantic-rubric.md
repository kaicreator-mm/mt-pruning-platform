# Proposed blinded zh/en/my semantic evaluation rubric

Scope: proposed successor rules, not applied retrospectively. Do not infer severe errors from token repetition counts. Reviewers see source, reference and anonymized single translation, never mask ID, model identity, score or paired candidate labels. Independent judgments before discussion. Two reviewers qualified for that direction; a third qualified independent reviewer resolves every category/severity disagreement. Missing translation, missing qualification or unresolved decision => BLOCKED. Reference is supporting evidence, source meaning is authoritative.

Severity: none = meaning preserved (including legitimate style/orthography); minor = grammatical/word-choice issue that does not materially alter meaning or completeness; major = material omission/addition, changed entity/number/time/negation, wrong language or unjustified semantic repetition changing content; critical = reversal or loss of a safety-critical instruction, or translation so wrong/incomplete that the requested meaning is unusable. Severe = major or critical. Annotate span/source clause, target evidence, error category, severity, short justification. Multiple errors may be recorded; per-group severe event is boolean. Primary category precedence among equal severity: meaning_reversal, number_entity, omission, addition, wrong_language, semantic_repetition, truncation, other. Greatest severity first. Direction-level count and newly failing aligned groups both reported. No new hard events proposed in decision-policy.py, subject to review.

Public training examples, NOT blinded qualification controls:
| Source | Target | Expected |
|---|---|---|
| 请不要开门。 | Please do not open the door. | none |
| 请不要开门。 | Please open the door. | critical when the instruction is safety-critical; otherwise major meaning_reversal. Context must be fixed before judging. |
| There are three books on the table. | စားပွဲပေါ်မှာ စာအုပ်သုံးအုပ် ရှိတယ်။ | none |
| There are three books on the table. | စားပွဲပေါ်မှာ စာအုပ်ငါးအုပ် ရှိတယ်။ | major number_entity |
| စာအုပ်သုံးအုပ် ရှိတယ်။ | 有三本书。 | none |
| စာအုပ်သုံးအုပ် ရှိတယ်။ | 有三本书。有三本书。 | major semantic_repetition |
| Go, go! | သွား၊ သွား။ | none (source repetition) |
| သူ မလာဘူး။ | He did not come. | none |
| သူ မလာဘူး။ | He came. | major meaning_reversal absent safety context |
| The train arrives at eight. | 火车到站。 | major omission (time) |
| The train arrives at eight. | The train arrives at eight. | major wrong_language if target zh/my |
| 会议明天开始。 | The meeting starts tomorrow. | none |

Independent custodian/reviewer must create and seal separate unseen controls before evaluation, with at least 12 cases per direction, balanced major/critical and nonsevere, include legitimate repetition and Burmese orthographic variants, numeric change, negation, omission, truncation and wrong language. Do not reuse these public examples as qualification. Proposed qualification: all critical and all severe-vs-nonsevere controls correct, >=10/12 exact category and severity (no missing). If fail, reject reviewer for this scoring batch; no repeated attempts on revealed controls. Report per-direction exact agreement, severe binary agreement and Cohen kappa (undefined when no variation; report undefined), and adjudication count. Reviewer identity/qualification and independent control seal required. No actual bilingual annotation or reviewer qualification performed by this author. Examples require independent fluent review before use.
