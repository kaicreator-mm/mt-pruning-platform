# E1 cross-track text census (PREP-V1)
Actual ChatGPT CPU container run, quarantine metadata/text analysis only. Source 500 E1/300 E2/200 E3 unique lineage rows, all ten JSONL source SHA256 checked against original manifests/previous pinned intake. No raw text exported. Local full report SHA c1aeaaf09a90b323cf96b156a70d9b4170241a217573d5d55177019b3e70fe6c; script SHA ff3027cac8b2e9ae1a064873f4bec9233d84c348de3b0f56190ce32e58163ce8. Prior review exact 5a345258. No new data role or N01 execution.
Method: NFC exact substring membership in 500 E1 documents; each hit set unique doc IDs, also count distinct domains. For E1 annotation exclude own document. E2 my-zh family use source_lexeme, zh-my any target_equivalents; example use Burmese-side annotated span. E3 my-zh use surface_form. Repeat with whitespace removal solely as diagnostic; may create false joins, not a production key.
Counts in order units, >=1 doc, >=2 docs, >=2 domains:
E1 annotation other-doc NFC 1700,135,58,40; whitespace diagnostic 1700,135,59,41.
E2 my-zh family NFC 150,109,89,78; whitespace 150,110,90,80.
E2 my-zh example NFC 450,324,264,231; whitespace 450,328,267,237.
E2 zh-my family NFC 150,81,58,50; whitespace 150,83,59,51.
E2 zh-my example NFC 450,205,143,120; whitespace 450,209,143,120.
E3 my-zh surface NFC and whitespace 100,98,97,96.
Nonmodel Unicode proxy: split NFC documents at non-Myanmar-letter/mark characters, including whitespace, punctuation and digits. Within each contiguous run enumerate all order2/3 windows separately by Unicode codepoint or extended grapheme cluster (regex module 2026.5.9, pattern Myanmar script intersect letters/marks and \X). For every key count distinct docs; sum occurrences whose key occurs in >=2 docs. No cross-run/doc windows. Counts in order positions, distinct, distinct multi-doc, cross-doc positions, fraction:
codepoint 2: 109901,999,871,109769,0.998799
codepoint 3: 101930,5478,3829,100236,0.983381
grapheme 2: 60474,5325,3109,58207,0.962513
grapheme 3: 52506,13784,5796,44389,0.845408
Interpretation: long annotations seldom recur verbatim; prefer shorter shared substructure plus contextual sense evidence, not one key per annotation. E2 families with no E1 substring support 41 my-zh,69 zh-my; not evidence of missing semantic coverage. High E3 surface support is not sense coverage. Very short codepoint windows recur more but can be meaningless subword fragments; grapheme proxy trades recurring coverage for specificity. No inferred choice of production index, no syllable equivalence or actual tokenizer measurement. No arbitrary whitespace deletion in memory lookup. Future compare real tokenizer and reviewed syllable/lexical/mixed candidates only after approved role admission, preserve independent held tests. Synthetic corpus internally measured, not generalization. No new model inference/optimizer/GPU use. Gemini review-v2 independent of this analysis.
