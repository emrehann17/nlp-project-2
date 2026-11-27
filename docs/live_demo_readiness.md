# Live demonstration readiness

This is an operator guide, not a script to memorize. The student must interpret
the actual output in their own words. No new inference was run during release
preparation; earlier rehearsal results do not replace the final video.

| Requirement | Existing implementation | Prerequisite |
|---|---|---|
| Same five sources at two temperatures | `comparison_plan` selects the first five frozen test rows at 0.1 and 1.2, seed 42 | Reconstructed selected CSVs |
| Live metrics | `execute_plan` scores returned hypotheses; `group_scores` uses direct corpus BLEU/chrF and macro METEOR | Local Ollama and exact model |
| Recorded metric disagreement | `recorded_disagreement` reads test_011 at 0.1/0.7 and prints word/character overlap | Private canonical main artifacts |
| Three new sentences | `check_unseen` checks selected CSVs and cached validation/test Arrow splits | Reconstructed CSVs and both cached splits |
| Challenging sentence | The third user-authored source contains the idiom “bite the bullet” | Actual output must be interpreted, not predicted |
| Live versus recorded | Explicit terminal labels; `--live` creates fresh outputs separately | Do not present stored translations as live |

The check does not establish absence from all training records or model pretraining.
The unseen sources have no reference metrics. A difficult idiom need not be mistranslated.

## Show a genuine student-confirmed example

test_011 demonstrates BLEU–chrF ranking disagreement. It is **not itself a
student-confirmed human–metric disagreement**. The current CLI has no mode that
loads test_075/test_107 human reviews, and this release does not pretend otherwise.

Use the full private research archive for this part of the video. Open the canonical
main run's `analysis/human_review_summary.md`, alongside `analysis/human_review.csv`.
These files are deliberately absent from this publication package. Show either
test_075 at T=0.7 or test_107 at T=0.7, both student-confirmed cases.
Read their human ratings from the private record. Read the original source,
reference, model output, three
stored metrics and student explanation directly from those files; do not recreate
or correct their texts. Clearly label this segment **recorded experiment and
student evaluation**, not live inference. The student should explain why the
meaning/formatting evidence and lexical metrics lead to different assessments.

Then run the genuine live comparison and unseen sections from the local archive.
Any current human interpretation is commentary, not an alteration of the seven
stored ratings. Do not claim the final video or upload is already complete.

## Public copy differences

Three print-only lines in `src/live_demo.py` that quoted short fragments of the
held test_011 reference/output were replaced with generic explanations in this
publication copy. Algorithms, metric calculations, request plans and the original
archive source are unchanged. Exact source/output hashes and changed line numbers
are recorded in `redaction_manifest.json`. The recorded mode still requires the
held private artifacts; these edits do not supply replacement evidence.
