"""Measure seed repeatability on five development sources (40 requests)."""

import argparse
import itertools

from src import config
from src.defense_common import execute_plan, first_five, group_scores, new_run, show_scores
from src.pilot_test import write_json

CONDITIONS = ((42, 1), (42, 2), (43, 1), (44, 1))


def build_plan(samples):
    return [{**sample, "temperature": temperature, "seed": seed, "repeat": repeat,
             "measurement_id": f"{sample['sample_id']}_t{temperature}_s{seed}_r{repeat}"}
            for sample in samples[:5] for temperature in (0.1, 1.2) for seed, repeat in CONDITIONS]


def pair_rate(pairs):
    eligible = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    equal = sum(a["translation"] == b["translation"] for a, b in eligible)
    return {"planned_pairs": len(pairs), "eligible_pairs": len(eligible), "matching_pairs": equal,
            "excluded_failed_pairs": len(pairs) - len(eligible),
            "exact_match_rate": equal / len(eligible) if eligible else None}


def summarize(rows):
    """Use repeat 1 for cross-seed comparisons so seed 42 has no extra weight."""
    result = {"temperatures": {}, "limitations": [
        "Exact matching uses original strings; failed outputs are excluded from equality and diversity.",
        "Cross-seed pairs use repeat 1 only: (42,43), (42,44), (43,44) per source.",
        "Each seed corpus has five sources; seed 42 repeat 2 is scored separately.",
        "Same seed does not guarantee determinism across hardware/software conditions.",
        "Five development sources do not establish general model quality.",
        "Fixed execution order is not a balanced latency benchmark."]}
    for temperature in (0.1, 1.2):
        group = [r for r in rows if r["temperature"] == temperature]
        same, different, diversity = [], [], []
        for sample_id in dict.fromkeys(r["sample_id"] for r in group):
            source_rows = [r for r in group if r["sample_id"] == sample_id]
            indexed = {(r["seed"], r["repeat"]): r for r in source_rows}
            same.append((indexed[42, 1], indexed[42, 2]))
            different.extend(itertools.combinations([indexed[s, 1] for s in (42, 43, 44)], 2))
            diversity.append({"sample_id": sample_id,
                              "successful_outputs": sum(r["success"] for r in source_rows),
                              "distinct_translations": len({r["translation"] for r in source_rows if r["success"]})})
        corpora = {f"seed_{s}_repeat_{rep}": group_scores([r for r in group if (r["seed"], r["repeat"]) == (s, rep)])
                   for s, rep in CONDITIONS}
        deltas = {f"{b}_minus_{a}": {m: corpora[f"seed_{b}_repeat_1"][m] - corpora[f"seed_{a}_repeat_1"][m]
                                    for m in ("bleu", "meteor", "chrf")}
                  for a, b in itertools.combinations((42, 43, 44), 2)}
        result["temperatures"][str(temperature)] = {
            "same_seed": pair_rate(same), "different_seeds": pair_rate(different),
            "source_diversity": diversity, "corpus_scores": corpora, "seed_score_differences": deltas,
            "same_seed_repeat_difference": {m: corpora["seed_42_repeat_2"][m] - corpora["seed_42_repeat_1"][m]
                                            for m in ("bleu", "meteor", "chrf")},
            "inference_failure_count": sum(not r["success"] for r in group)}
    return result


def run(output_root=None):
    plan = build_plan(first_five("development"))
    run_dir = new_run(output_root or config.ROOT_DIR / "results/defense/seed")
    rows, status = execute_plan(run_dir, plan)
    if len(rows) == len(plan):
        summary = summarize(rows)
        write_json(run_dir / "analysis.json", summary)
        for temperature, group in summary["temperatures"].items():
            print(f"\nTemperature {temperature}; same-seed exact match: {group['same_seed']['exact_match_rate']}; "
                  f"cross-seed exact match: {group['different_seeds']['exact_match_rate']}")
            for label, scores in group["corpus_scores"].items():
                show_scores(label, scores)
        for note in summary["limitations"]:
            print(note)
    return run_dir, status


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    _, status = run()
    return 0 if status["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
