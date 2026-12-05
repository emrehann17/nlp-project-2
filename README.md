# Temperature and English-to-Turkish Translation

## Project Overview

This project evaluates the effect of sampling temperature on a local LLM's
English-to-Turkish translations. It uses Python and local Ollama, with no cloud
inference API. This repository contains the source code, inspected aggregate
results, original numerical figures, and the [four-page technical report](report.pdf)
for **NLP Project II — Natural Language Processing**.
The report preserves the recorded experiments and five human–metric disagreement
explanations, with dataset excerpts replaced by analytical summaries. Full raw
evidence remains in the separate research archive.

The student must verify the code, interpretations, and final report before
submission; this preparation does not claim that verification is complete.

## Research Questions

- How does temperature affect automatic translation quality scores?
- How does it affect observed output diversity?
- When do automatic metrics disagree with human judgments?

This is a controlled metric evaluation, not an attempt to establish the best model.

## Repository Structure

```text
README.md, report.pdf, requirements.txt, .gitignore
src/                    Experiment, scoring and analysis code
tests/                  Reviewed synthetic and artifact-dependent test modules
data/dataset_metadata.json  Pinned non-text dataset provenance; no selected CSVs
results/main/           Aggregate main metrics, bootstrap and correlations
results/pilot/          Aggregate pilot metrics
results/seed/           Aggregate seed summary
results/ablation/       Aggregate ablation scores
results/human/          Counts and means only; no comments or individual records
results/figures/        Seven original PNG/PDF figure pairs
docs/                   Provenance, bibliography, redactions and readiness notes
tools/                  Offline test selection and package hash verification
```

See [publication manifest](docs/public_release_manifest.json) for the exact
inventory and [redaction manifest](docs/redaction_manifest.json) for projections
and public-report adaptations. A projection has its own SHA-256; it is not
byte-identical to the original. Historical experiment hashes are not current-source
hashes. Release revision `submission-report-v1` records the preceding manifest hash
and preserves superseded file entries as provenance and records the current PDF/README hashes.

## Installation

Recorded environment: Python 3.12.3, Ollama 0.40.2, Ubuntu/WSL2. The student reported
an RTX 3050 Ti with 4 GB VRAM and 16 GB RAM. No hardware benchmark is implied.
For a new local checkout, after reviewing the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python tools/verify_package.py
python tools/run_offline_tests.py
```

These installation commands are instructions, not actions performed by release
preparation. Direct requirements are pinned; they are not a full transitive lockfile.
The offline selector runs **48 tests**: 25 metric/integrity synthetic tests,
15 analysis-function tests and 8 CLI tests. It does not run missing-archive tests.
See [test availability](docs/test_availability.md) for every artifact-dependent
test. Running unrestricted discovery on this checkout is not expected to pass.

## Local Ollama Model Setup

Use the existing local installation at `http://localhost:11434` with
`qwen3:4b-instruct-2507-q4_K_M`, quantization Q4_K_M, observed digest
`0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`.
The scripts do not download models. On another machine, obtain and verify the
exact model separately before reproducing requests; a mutable tag alone is insufficient.

```bash
ollama --version
ollama list
ollama show qwen3:4b-instruct-2507-q4_K_M
```

## Dataset Reconstruction

Dataset: Helsinki-NLP/opus-100, en-tr; revision
`805090dc28bf78897da9641cdf08b61287580df9`. Development uses 20 validation pairs,
pilot uses their first 10, and independent test uses 150 pairs. Selection seed is
42. Sources have 5–25 whitespace-delimited words, references 3–30. Empty and
duplicate sources are removed, and selected development sources are excluded
from test candidates. No test-based prompt optimization was performed.

The original CSVs are held from publication. To reconstruct them **locally**, after
reviewing dataset access/usage terms and accepting that this fetches data:

```bash
python -m src.prepare_dataset --revision 805090dc28bf78897da9641cdf08b61287580df9
python -m src.prepare_dataset --validate-only
```

Preparation fetches only validation/test data, not all training records. It creates
selected CSVs and cache files locally; never add these automatically to the public
package. Expected hashes are in [dataset metadata](data/dataset_metadata.json):

- dev_20.csv: `e21715efd596da0667068f253e76c0474621a62e5decce0544416474cca2c0e7`
- test_150.csv: `8b6da3b0f95d795eb97456215c74922d1d38c8f86f3e052ffaf6ed426d077725`

Successful reconstruction is not permission to redistribute the corpus. The
reconstruction command was not executed during this release phase.

## Experimental Configuration

Temperatures **0.1, 0.7, 1.2**; seed 42; execution-order seed 43; num_ctx 1024;
num_predict 128; top_k 20; top_p 0.8; repeat_penalty 1.1; think=false;
stream=false; keep_alive=10m. See [saved main configuration](results/main/run_config.json).

System instruction:

> You are a professional English-to-Turkish translator. Preserve the meaning of the source text. Output only the Turkish translation.

Every source receives an independent request; references are never sent. Only
temperature varies in the main experiment. All six temperature permutations occur
25 times. Warm-up is separate from measured requests. Fixed seeds do not guarantee
determinism across runtime/hardware environments. Unspecified runner defaults remain unverified.

## Metric Methodology

SacreBLEU 2.6.0 computes direct corpus BLEU and character-only chrF2. BLEU combines
clipped word n-gram precisions geometrically with a brevity penalty; chrF combines
character precision and recall. Corpus BLEU is not the mean sentence BLEU.

```text
BLEU: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrF: nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
```

Turkish-adapted METEOR uses NLTK 3.10.4, snowballstemmer 3.1.1, Turkish lowercase,
exact/stem matching, no WordNet synonym matching, alpha=0.9, beta=3.0, gamma=0.5.
Precision/recall alignment receives a fragmentation penalty. Sentence scores are
macro-averaged and displayed ×100. Failed/empty/truncated outputs use empty scoring
hypotheses without dropping sources. Full settings: [metric settings](results/main/metric_settings.json).

## Reproducing the Experiments

Safe inspection commands, which do not start an experiment:

```bash
python -m src.pilot_test --help
python -m src.run_experiment --help
```

Phase 6.2 added argparse guards before HTTP, dataset loading or directory creation.
Unknown arguments exit with code 2. Parameterless behavior is preserved. The
[CLI revision record](docs/cli_revision_manifest.json) identifies changed source
hashes; historical hash assertions have not been rewritten to pretend equivalence.

Only after local dataset reconstruction and model setup, these commands perform
**new inference** and create new run directories:

```bash
python -m src.pilot_test
python -m src.run_experiment
python -m src.seed_experiment
python -m src.ablation_experiment
```

No such requests were made during release preparation. Outputs from a reproduction
are not replacements for the frozen historical results. Keep new raw records local.

The scoring module can evaluate a complete locally produced run. Analysis and
figure generation additionally expect complete provenance and run-bound candidate
notes. `src/error_candidate_notes.json` is deliberately withheld because it contains
example-derived annotations. `analyze_results` defaults to that absent file and
cannot complete on this package alone; a future run needs valid notes for its exact
translation hash via its documented `--candidate-notes` option. Do not fabricate
historical notes or treat aggregate files as complete run directories.

## Main Results

The historical main experiment made **450 measured requests** on 150 test sources;
all succeeded, with no invalid hypotheses or token-limit outputs.

| Temperature | BLEU | METEOR ×100 | chrF |
|---|---:|---:|---:|
| 0.1 | 6.8781 | 35.1956 | 32.2224 |
| 0.7 | 6.8642 | 35.9329 | 32.3075 |
| 1.2 | 7.5023 | 34.9654 | 32.4337 |

![Original temperature–metric graph](results/figures/temperature_metrics.png)

Mean measured wall time was approximately 0.676 s; the 318.09 s run interval includes
warm-up and overhead. Pilot BLEU ranked 0.7 > 0.1 > 1.2; main ranked 1.2 > 0.1 > 0.7.
The sets differ, so sample size alone is not an established explanation.

## Statistical Analysis

There were 1,000 paired source-level bootstrap repetitions, seed 2026, using 95%
percentile intervals. All nine metric-difference intervals include zero; neither
temperature superiority nor equivalence is established. BLEU(1.2) − BLEU(0.1)
was +0.6241, interval [-0.1963, 1.5119]. See
[bootstrap results](results/main/bootstrap_results.csv) and
[settings](results/main/bootstrap_settings.json).

Outputs were identical across temperatures for 20 sources, had two variants for
57 and three for 73: 86.67% varied. Diversity does not establish creativity or
quality. [Diversity](results/main/output_diversity.csv) and
[correlations](results/main/metric_correlations.csv) are aggregates.

## Human Evaluation Summary

**7 reviewed examples, 5 confirmed metric–human disagreements, 2 not confirmed, 16 pending candidates.**

One student evaluated the seven examples; scores were visible. Selection was
purposive, non-blind and small. Mean adequacy and fluency describe only those
reviews, not corpus accuracy. [Aggregate summary](results/human/summary.json)
omits individual judgments, source/reference/output text and original comments.
The [technical report, Section 5](report.pdf#page=3), retains all five confirmed
case IDs, temperatures, automatic scores, human ratings and analytical explanations.
All seven original judgments and complete text-bearing records remain unchanged
in the research archive; no additional human judgments were generated.

## Additional Defense Experiments

The separate five-source development seed experiment had 40 measured requests.
Same-seed exact match was 100% at both 0.1 and 1.2; cross-seed match was 86.67%
and 40%, respectively. See [seed aggregates](results/seed/summary.json).

The ten-request ablation removed the explicit system-message line while holding
T=0.7 and seed=42 fixed. Original BLEU/METEOR/chrF were 8.6026/37.6386/32.3411,
versus 0.3691/3.1241/7.4959 without the system message. Technical successes were
5/5 and 3/5; two token-limited records used empty scoring hypotheses. All five
ablated responses failed the translation task. These are small supplementary
results, not main-corpus scores. [Ablation aggregates](results/ablation/summary.json)
omit the text-bearing per-source pairs.

## Live Demo

Read [demo readiness and human-example guidance](docs/live_demo_readiness.md).
After restoring each mode's local prerequisites:

```bash
python -m src.live_demo --help
python -m src.live_demo --mode comparison
python -m src.live_demo --mode disagreement
python -m src.live_demo --mode disagreement --live
python -m src.live_demo --mode unseen
```

Comparison needs reconstructed CSVs and the local model. Unseen additionally
requires cached validation/test Arrow files. Disagreement reads held canonical
test_011 artifacts; **it cannot run from the public aggregate files**, even with
`--live`. test_011 is metric–metric disagreement, not a confirmed human case.
Show a genuine test_075/test_107 student review from the private archive as a
clearly recorded segment. The student must interpret the actual outputs.

The public live-demo copy removes three print-only quotations of held fragments;
the computation is unchanged and the difference is recorded explicitly.

## Limitations

One model/quantization, one translation direction, one main generation seed,
small development experiments, imperfect references, Turkish morphology and
lexical metrics limit interpretation. Adapted METEOR has no synonym matching.
Bootstrap is exploratory without multiplicity correction and does not measure
generation variability. Human evaluation uses one evaluator. Training overlap is
unknown. Low BLEU must be interpreted alongside actual errors and reference/metric
limitations; their separate effects were not quantified. Publication scanning is
not a guarantee that every possible sensitive item has been found.

## Data Licensing and Redistribution

OPUS-100 combines upstream sources; uniform redistribution rights have not been
established; the [dataset card](https://huggingface.co/datasets/Helsinki-NLP/opus-100)
still labels the license unknown. Selected CSVs, raw translations, text-bearing
sentence evidence, original student comments, and the original report/manuscript
remain withheld. The [public technical report](report.pdf) omits dataset quotations
and verbatim output/comment text, while retaining scientific findings and all five
confirmed human–metric disagreement explanations with their original numeric evidence.
These summaries are editorial descriptions, not substitute translations or new ratings.
The original archive and historical hashes are unchanged.

The report publishes the author name with explicit approval. Student ID is omitted;
course code and instructor placeholders are removed as requested. The PDF contains
no unfinished identity fields or draft labels. Full-text evidence redistribution
remains unresolved; this release does not grant permission to distribute it.

The model's Apache License 2.0, dataset terms and code licensing are distinct.
No new software license has been selected for the student. Review licensing and
the final staged-file list before publication. This revision prepares the existing
repository for submission and makes no commit or push.

## AI Assistance

AI assisted planning, Python development, test design, analysis, report drafting
and repository preparation. The student ran the real experiments locally through
WSL and supplied seven human judgments. AI organized the judgments and translated
comments; it did not generate human ratings. Student verification remains necessary.

## References

Full verified entries: [bibliographic records](docs/references.json).

- [Papineni et al., 2002 — BLEU](https://aclanthology.org/P02-1040/).
- [Banerjee and Lavie, 2005 — METEOR](https://aclanthology.org/W05-0909/).
- [Popović, 2015 — chrF](https://aclanthology.org/W15-3049/).
- [Post, 2018 — SacreBLEU reproducibility](https://aclanthology.org/W18-6319/).
- [Zhang et al., 2020 — OPUS-100](https://aclanthology.org/2020.acl-main.148/).
- [Official Qwen3-4B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
- [Official OPUS-100 description](https://opus.nlpl.eu/opus-100.php) and
  [dataset card](https://huggingface.co/datasets/Helsinki-NLP/opus-100).
