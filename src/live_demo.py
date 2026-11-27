"""Readable terminal demonstrations with explicit live versus recorded provenance."""

import argparse
import contextlib
import sys
import unicodedata
from collections import Counter

from sacrebleu.metrics import BLEU

from src import config
from src.analyze_results import load_run
from src.defense_common import (MAIN_RUN, execute_plan, first_five, group_scores,
                                new_run, show_scores)
from src.metrics import BLEU_OPTIONS
from src.pilot_test import write_json
from src.prepare_dataset import sha256_file

UNSEEN_SOURCES = (
    "After the firmware update, the sensor stopped sending data to the controller.",
    "The librarian returned the blue notebook to its owner before the storm began.",
    "When the prototype failed again, Leyla decided to bite the bullet and redesign the circuit.",
)


def comparison_plan(samples):
    return [{**sample, "temperature": t, "seed": 42,
             "measurement_id": f"{sample['sample_id']}_t{t}"}
            for sample in samples[:5] for t in (0.1, 1.2)]


def unseen_plan():
    return [{"sample_id": f"unseen_{i:03d}", "source": source, "temperature": 0.7, "seed": 42,
             "measurement_id": f"unseen_{i:03d}_t0.7"} for i, source in enumerate(UNSEEN_SOURCES, 1)]


def normalized_source(text):
    """Use NFC, whitespace collapse and casefold only for conservative overlap checks."""
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def overlap_matches(sources):
    targets = {normalized_source(s): i for i, s in enumerate(UNSEEN_SOURCES, 1)}
    return [{"unseen_id": f"unseen_{targets[normalized_source(s)]:03d}", "row_index": i, "source": s}
            for i, s in enumerate(sources) if normalized_source(s) in targets]


def check_unseen():
    """Read selected CSVs and local Arrow files directly; never contact a dataset hub."""
    import csv
    from datasets import Dataset

    first_five("test")  # Verify both complete selected CSVs against pinned hashes.
    checks = []
    for filename in ("dev_20.csv", "test_150.csv"):
        path = config.DATA_DIR / filename
        with path.open(encoding="utf-8", newline="") as handle:
            sources = [r["source"] for r in csv.DictReader(handle)]
        checks.append({"path": str(path.relative_to(config.ROOT_DIR)), "kind": "selected",
                       "row_count": len(sources), "sha256": sha256_file(path),
                       "matches": overlap_matches(sources)})
    cache = config.CACHE_DIR / "datasets/Helsinki-NLP___opus-100"
    errors = []
    for split in ("validation", "test"):
        files = sorted(cache.glob(f"en-tr*/**/*-{split}*.arrow"))
        if not files:
            errors.append(f"No accessible cached {split} Arrow files")
        for path in files:
            try:
                dataset = Dataset.from_file(str(path))
                sources = [r["translation"]["en"] for r in dataset]
                checks.append({"path": str(path.relative_to(config.ROOT_DIR)), "kind": "cached",
                               "split": split, "row_count": len(sources), "sha256": sha256_file(path),
                               "matches": overlap_matches(sources)})
            except Exception as exc:
                errors.append(f"{path}: {type(exc).__name__}: {exc}")
    return {"sources": list(UNSEEN_SOURCES), "normalization": "NFC + whitespace collapse + casefold",
            "checks": checks, "errors": errors,
            "selected_overlap": any(c["matches"] for c in checks if c["kind"] == "selected"),
            "cached_overlap": any(c["matches"] for c in checks if c["kind"] == "cached"),
            "scope": "Only selected development/test and locally accessible validation/test records. "
                     "No claim about all OPUS-100 training records or model pretraining data."}


def display_translation(row):
    print(f"\nSample ID: {row['sample_id']} | LIVE Ollama | Temperature: {row['temperature']}")
    print(f"Source: {row['source']}")
    if "reference" in row:
        print(f"Reference: {row['reference']}")
    print("Translation (original text):")
    if row["translation"] is not None:
        print(row["translation"])
    else:
        print("[No translation returned]")
    print(f"Inference time: {row['wall_time_seconds']:.3f} seconds | Success: {row['success']}")
    if row["error"]:
        print(f"Error: {row['error']}")
    if row["scores"] is not None:
        show_scores("Sentence metrics", row["scores"])
        if row["scoring_errors"]:
            print("Failed attempt: metrics use an empty hypothesis; raw text above is preserved.")
    sys.stdout.flush()


def ngram_details(translation, reference):
    """Explain existing metrics with clipped 13a words and whitespace-free characters."""
    bleu = BLEU(**BLEU_OPTIONS, effective_order=True)
    h, r = bleu.tokenizer(translation).split(), bleu.tokenizer(reference).split()
    def grams(tokens, n):
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    words = []
    for n in range(1, 5):
        hg, rg = grams(h, n), grams(r, n)
        shared = hg & rg
        words.append({"order": n, "matches": sum(shared.values()), "hypothesis_total": sum(hg.values()),
                      "shared": [{"ngram": " ".join(g), "count": c} for g, c in sorted(shared.items())]})
    hc, rc = "".join(translation.split()), "".join(reference.split())
    characters = []
    for n in range(1, 7):
        hg, rg = grams(hc, n), grams(rc, n)
        shared = hg & rg
        characters.append({"order": n, "matches": sum(shared.values()),
                           "hypothesis_total": sum(hg.values()), "reference_total": sum(rg.values()),
                           "shared_examples": ["".join(g) for g in sorted(shared)[:15]]})
    score = bleu.sentence_score(translation, [reference])
    return {"reference_tokens_13a": r, "hypothesis_tokens_13a": h,
            "word_ngrams": words, "character_ngrams": characters,
            "bleu_brevity_penalty": score.bp, "bleu_smoothed_precisions": score.precisions}


def recorded_disagreement():
    """Validate original provenance and return stored values without performing inference."""
    data = load_run(MAIN_RUN)
    rows = [r for r in data["sentences"] if r["sample_id"] == "test_011" and r["temperature"] in (0.1, 0.7)]
    return {"origin": "recorded_main_experiment", "source_run": str(MAIN_RUN),
            "source_hashes": data["hashes"],
            "rows": [{**r, "ngram_evidence": ngram_details(r["translation"], r["reference"])} for r in rows]}


def display_disagreement(evidence):
    print("\nRECORDED MAIN EXPERIMENT — no live inference in this section.")
    for row in evidence["rows"]:
        print(f"\nSample ID: {row['sample_id']} | Temperature: {row['temperature']}")
        print(f"Source: {row['source']}\nReference: {row['reference']}\nRecorded translation:")
        print(row["translation"])
        show_scores("Recorded sentence", row)
        detail = row["ngram_evidence"]
        print("13a reference tokens: " + " | ".join(detail["reference_tokens_13a"]))
        print("13a output tokens:    " + " | ".join(detail["hypothesis_tokens_13a"]))
        print("Word n-grams: order  clipped matches / output total")
        for item in detail["word_ngrams"]:
            print(f"  {item['order']}                     {item['matches']} / {item['hypothesis_total']}")
            print("    Shared: " + (", ".join(repr(g["ngram"]) for g in item["shared"]) or "none"))
        print("Character n-grams: order  matches / output / reference")
        for item in detail["character_ngrams"]:
            print(f"  {item['order']}                         {item['matches']} / {item['hypothesis_total']} / {item['reference_total']}")
            if item["order"] == 4:
                print("    Shared 4-gram examples: " + ", ".join(repr(g) for g in item["shared_examples"]))
        print(f"BLEU brevity penalty: {detail['bleu_brevity_penalty']:.4f}")
    print("\nBoth recorded outputs have limited complete-word overlap.")
    print("T=0.1 has fewer output words, so its smoothed word precision and BLEU are higher.")
    print("Compare the character fragments printed from the locally restored evidence above.")
    print("chrF uses character orders 1-6 and recall as well as precision; it ranks T=0.7 higher.")
    print("Case differences can prevent exact word matches.")
    print("Neither ranking is a human adequacy judgment.")


class Transcript:
    """Write the same readable terminal output to this run's transcript."""
    def __init__(self, terminal, handle):
        self.terminal, self.handle = terminal, handle

    def write(self, text):
        self.terminal.write(text)
        self.handle.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.handle.flush()


def run(mode, *, live=False, rehearsal=False, output_root=None):
    run_dir = new_run(output_root or config.ROOT_DIR / "results/demo")
    summary = {"mode": mode, "live_disagreement": live, "rehearsal": rehearsal,
               "status": "running", "sections": {}, "errors": []}
    write_json(run_dir / "demo_summary.json", summary)
    with (run_dir / "transcript.txt").open("x", encoding="utf-8") as handle, \
            contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
        print("VIDEO REHEARSAL" if rehearsal else "NLP TRANSLATION DEMONSTRATION")
        print(f"Model: {config.MODEL} | Seed: 42\nRecords: {run_dir}")
        try:
            for section in (("comparison", "disagreement", "unseen") if mode == "all" else (mode,)):
                folder = run_dir / section
                folder.mkdir()
                if section == "disagreement":
                    evidence = recorded_disagreement()
                    write_json(folder / "recorded_evidence.json", evidence)
                    display_disagreement(evidence)
                    summary["sections"][section] = {"status": "completed", "origin": "recorded_main_experiment"}
                    if not live:
                        continue
                    print("\nLIVE RE-RUN — fresh requests; recorded outputs above remain unchanged.")
                    sample = {k: evidence["rows"][0][k] for k in ("sample_id", "source", "reference")}
                    plan = [{**sample, "temperature": t, "seed": 42, "measurement_id": f"test_011_live_t{t}"}
                            for t in (0.1, 0.7)]
                    folder = folder / "live"
                    folder.mkdir()
                elif section == "comparison":
                    print("\nLIVE FIVE-SENTENCE COMPARISON — first five frozen test sources.")
                    plan = comparison_plan(first_five("test"))
                else:
                    print("\nLIVE UNSEEN SENTENCES — no reference translations or metric scores.")
                    checks = check_unseen()
                    write_json(folder / "overlap_check.json", checks)
                    for check in checks["checks"]:
                        print(f"Checked {check['path']}: {check['row_count']} rows; matches={len(check['matches'])}")
                    print(checks["scope"])
                    if checks["selected_overlap"] or checks["cached_overlap"] or checks["errors"]:
                        raise ValueError(f"Unseen verification failed or incomplete: {checks['errors']}")
                    print("The idiom 'bite the bullet' is a potential challenge, not a predicted failure.")
                    print("Inspect whether meaning, tense, names and the idiom survive in the actual outputs.")
                    plan = unseen_plan()
                rows, status = execute_plan(folder, plan, display=display_translation)
                key = section + "_live" if section == "disagreement" else section
                summary["sections"][key] = status
                if section == "comparison" and len(rows) == len(plan):
                    corpus = {str(t): group_scores([r for r in rows if r["temperature"] == t]) for t in (0.1, 1.2)}
                    write_json(folder / "corpus_metrics.json", corpus)
                    print("\nLIVE CORPUS METRICS — all five sources; METEOR is a macro-average.")
                    for t, scores in corpus.items():
                        show_scores(f"Corpus T={t}", scores)
                        print(f"Failed attempts (empty scoring hypotheses): {scores['failure_count']}")
                if section == "disagreement" and len(rows) == 2:
                    differences = [{"temperature": r["temperature"], "same_raw_output": r["translation"] == next(
                        old["translation"] for old in evidence["rows"] if old["temperature"] == r["temperature"])} for r in rows]
                    write_json(folder / "recorded_comparison.json", differences)
                    for diff in differences:
                        print(f"T={diff['temperature']}: same output as recorded run = {diff['same_raw_output']}")
                if status["status"] == "interrupted":
                    break
            summary["status"] = "completed" if all(s["status"] == "completed" for s in summary["sections"].values()) else "incomplete"
        except (Exception, KeyboardInterrupt) as exc:
            summary["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            summary["errors"].append(f"{type(exc).__name__}: {exc}")
            print(f"Demo stopped: {exc}")
        finally:
            write_json(run_dir / "demo_summary.json", summary)
            print(f"\nDemo status: {summary['status']} | Saved: {run_dir}")
    return run_dir, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Modes:\n  comparison    LIVE: first five test sentences at T=0.1 and T=1.2\n"
               "  disagreement  RECORDED: test_011 at T=0.1 and T=0.7; --live adds fresh requests\n"
               "  unseen        LIVE: three original sentences at T=0.7; no reference metrics\n"
               "  all           Run the three sections in the order above\n"
               "Every invocation creates a unique results/demo directory. No downloads or cloud APIs.")
    parser.add_argument("--mode", required=True, choices=("comparison", "disagreement", "unseen", "all"))
    parser.add_argument("--live", action="store_true", help="Add a live re-run to disagreement (or all)")
    parser.add_argument("--rehearsal", action="store_true", help="Label this run as a pre-video rehearsal")
    args = parser.parse_args()
    if args.live and args.mode not in ("disagreement", "all"):
        parser.error("--live applies only to disagreement or all")
    _, status = run(args.mode, live=args.live, rehearsal=args.rehearsal)
    return 0 if status["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
