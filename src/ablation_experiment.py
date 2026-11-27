"""Remove only the explicit system-message line for five development sources."""

import argparse
import difflib
import inspect
import math

from src import config
from src.defense_common import execute_plan, first_five, group_scores, new_run, show_scores
from src.ollama_client import request_payload
from src.pilot_test import write_json


# Keep this controlled copy identical to request_payload except for the removed line.
def ablated_payload(source, temperature, *, seed=config.SEED):
    """Build a fresh translation request; references are never accepted."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a nonempty string")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature must be numeric")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    return {
        "model": config.MODEL,
        "messages": [
            {"role": "user", "content": source},
        ],
        "options": {**config.GENERATION_OPTIONS, "temperature": temperature, "seed": seed},
        "think": config.THINK, "stream": config.STREAM, "keep_alive": config.KEEP_ALIVE,
    }


def ablation_evidence():
    """Verify the controlled function differs by exactly one executable line."""
    original, start = inspect.getsourcelines(request_payload)
    variant = inspect.getsource(ablated_payload).replace("def ablated_payload(", "def request_payload(", 1)
    target = '            {"role": "system", "content": config.SYSTEM_PROMPT},\n'
    if original.count(target) != 1 or "".join(original).replace(target, "", 1) != variant:
        raise ValueError("Ablation must remove exactly the documented system-message line")
    return {"file": "src/ollama_client.py", "line_number": start + original.index(target),
            "code_line": target.rstrip("\n"),
            "function": "request_payload", "variant": "src/ablation_experiment.py:ablated_payload",
            "purpose": "Include the English-to-Turkish translation instruction as an explicit system message.",
            "changed_behavior": "The API receives only the user source message; model template/default behavior still applies.",
            "diff": "".join(difflib.unified_diff(original, variant.splitlines(keepends=True),
                                                fromfile="baseline/request_payload", tofile="ablation/request_payload")),
            "note": "The function name is normalized only for this diff; the executable body loses exactly one line."}


def build_plan(samples):
    return [{**sample, "temperature": 0.7, "seed": 42, "condition": condition,
             "measurement_id": f"{sample['sample_id']}_{condition}"}
            for sample in samples[:5] for condition in ("original", "without_system")]


def payload_for(item):
    builder = request_payload if item["condition"] == "original" else ablated_payload
    return builder(item["source"], item["temperature"], seed=item["seed"])


def format_observations(text):
    """Describe surface features only; do not infer adequacy or fluency scores."""
    if text is None:
        return None
    return {"character_count": len(text), "whitespace_word_count": len(text.split()),
            "line_count": len(text.splitlines()), "has_code_fence": "```" in text,
            "has_leading_or_trailing_whitespace": text != text.strip()}


def summarize(rows):
    scores = {c: group_scores([r for r in rows if r["condition"] == c]) for c in ("original", "without_system")}
    pairs = []
    for sample_id in dict.fromkeys(r["sample_id"] for r in rows):
        original, ablated = [r for r in rows if r["sample_id"] == sample_id]
        pairs.append({"sample_id": sample_id, "source": original["source"], "reference": original["reference"],
                      "exact_match": original["translation"] == ablated["translation"]
                      if original["success"] and ablated["success"] else None,
                      "conditions": {r["condition"]: {"translation": r["translation"], "scores": r["scores"],
                                     "success": r["success"], "format": format_observations(r["translation"])}
                                     for r in (original, ablated)}})
    return {"corpus_scores": scores, "pairs": pairs,
            "ablation_minus_original": {m: scores["without_system"][m] - scores["original"][m]
                                        for m in ("bleu", "meteor", "chrf")},
            "interpretation": "Surface observations are descriptive. Inspect raw pairs for meaning and language changes. "
                              "Ablation can score worse, equally, or better; five development sources do not establish general quality."}


def run(output_root=None):
    evidence = ablation_evidence()
    plan = build_plan(first_five("development"))
    run_dir = new_run(output_root or config.ROOT_DIR / "results/defense/ablation")
    write_json(run_dir / "ablation_evidence.json", evidence)
    (run_dir / "ablation.diff").write_text(evidence["diff"], encoding="utf-8")
    rows, status = execute_plan(run_dir, plan, payload_builder=payload_for)
    if len(rows) == len(plan):
        summary = summarize(rows)
        write_json(run_dir / "analysis.json", summary)
        for pair in summary["pairs"]:
            print(f"\n{pair['sample_id']} | Source: {pair['source']}\nReference: {pair['reference']}")
            for label, value in pair["conditions"].items():
                print(f"{label}:\n{value['translation']}")
                show_scores(label, value["scores"])
        for label, scores in summary["corpus_scores"].items():
            show_scores(f"Corpus: {label}", scores)
        print(summary["interpretation"])
    return run_dir, status


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    _, status = run()
    return 0 if status["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
