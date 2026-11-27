"""Summarize student-owned reviews without generating or changing human judgments."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from src.prepare_dataset import sha256_file

LIMITATIONS = [
    "Purposive candidate selection",
    "Single human evaluator",
    "Non-blind evaluation: automatic metric scores were visible",
    "Small qualitative sample",
    "Human ratings and automatic metrics measure different properties",
    "Results cannot be generalized to the entire test corpus",
]


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def indexed(rows):
    result = {}
    for row in rows:
        key = (row["sample_id"], float(row["temperature"]))
        if key in result:
            raise ValueError(f"Duplicate review key: {key}")
        result[key] = row
    return result


def summarize_reviews(path):
    """Calculate counts and means from CSV; match evidence to saved sentence scores."""
    path = Path(path)
    rows = read_csv(path)
    indexed(rows)
    originals = indexed(read_csv(path.parent.parent / "evaluation/sentence_metrics.csv"))
    english_path = path.with_name("human_review_explanations_en.csv")
    english = indexed(read_csv(english_path)) if english_path.exists() else {}
    completed, pending = [], []
    for row in rows:
        key = row["sample_id"], float(row["temperature"])
        original = originals[key]
        for field in ("source", "reference", "translation"):
            if row[field] != original[field]:
                raise ValueError(f"Original text mismatch: {key}, {field}")
        for field in ("bleu", "meteor", "chrf"):
            if float(row[field]) != float(original[field]):
                raise ValueError(f"Original metric mismatch: {key}, {field}")
        if row["review_status"] == "pending":
            pending.append({"sample_id": key[0], "temperature": key[1]})
            continue
        if row["review_status"] not in ("completed", "reviewed"):
            raise ValueError(f"Unknown review status: {key}")
        adequacy, fluency = (int(row[f"human_{name}_score"]) for name in ("adequacy", "fluency"))
        if not (1 <= adequacy <= 5 and 1 <= fluency <= 5):
            raise ValueError(f"Human ratings must be in 1-5: {key}")
        decision = row["human_disagreement_confirmed"]
        if decision not in ("yes", "no", "uncertain"):
            raise ValueError(f"Expected yes/no/uncertain: {key}")
        if row["human_reference_quality"] not in ("good", "minor_issues", "major_issues", "uncertain"):
            raise ValueError(f"Invalid reference quality: {key}")
        if not row["human_explanation"].strip():
            raise ValueError(f"Missing human explanation: {key}")
        translation = english.get(key)
        if translation and translation["original_turkish"] != row["human_explanation"]:
            raise ValueError(f"English explanation has stale Turkish source: {key}")
        completed.append({"sample_id": key[0], "temperature": key[1],
                          **{f: row[f] for f in ("source", "reference", "translation")},
                          "metrics": {m: float(row[m]) for m in ("bleu", "meteor", "chrf")},
                          "adequacy": adequacy, "fluency": fluency,
                          "reference_quality": row["human_reference_quality"],
                          "disagreement_confirmed": {"yes": True, "no": False, "uncertain": None}[decision],
                          "review_status": row["review_status"], "explanation_tr": row["human_explanation"],
                          "explanation_en": translation["academic_english"] if translation else None})
    completed_keys = {(r["sample_id"], r["temperature"]) for r in completed}
    if not set(english).issubset(completed_keys):
        raise ValueError("English explanations must belong to completed human reviews")
    confirmed = [r for r in completed if r["disagreement_confirmed"] is True]
    return {"candidate_count": len(rows), "completed_human_reviews": len(completed),
            "confirmed_disagreements": len(confirmed),
            "non_confirmed_disagreements": sum(r["disagreement_confirmed"] is False for r in completed),
            "uncertain_disagreements": sum(r["disagreement_confirmed"] is None for r in completed),
            "pending_candidates": len(pending),
            "mean_adequacy": statistics.mean(r["adequacy"] for r in completed) if completed else None,
            "mean_fluency": statistics.mean(r["fluency"] for r in completed) if completed else None,
            "required_five_disagreements": "satisfied" if len(confirmed) >= 5 else "not_satisfied",
            "completed_reviews": completed, "confirmed_disagreement_evidence": confirmed,
            "pending_reviews": pending, "limitations": LIMITATIONS,
            "provenance": {"human_review_csv_sha256": sha256_file(path),
                           "sentence_metrics_csv_sha256": sha256_file(path.parent.parent / "evaluation/sentence_metrics.csv"),
                           "english_explanations_sha256": sha256_file(english_path) if english_path.exists() else None,
                           "ratings": "Student judgments supplied by the user; not generated by the assistant",
                           "english_explanations": "Editorial translations of student comments; not new human judgments",
                           "metric_scale": "Stored sentence BLEU, METEOR x100, chrF; no metric recomputation",
                           "decision_policy": "Explicit student yes/no decisions; no score threshold or agent override"}}


def overview(summary):
    lines = ["## Tamamlanan insan değerlendirmesi", "",
             "Öğrencinin ilettiği değerlendirmeler CSV'den hesaplanmıştır. Önceki bekleme durumu tarihsel kayıttır; "
             "bu bölüm güncel durumu gösterir. Kalan adaylar tamamlanmış sayılmaz.", "",
             "| Ölçüt | Değer |", "|---|---:|"]
    for label, key in (("Completed human reviews", "completed_human_reviews"),
                       ("Confirmed disagreements", "confirmed_disagreements"),
                       ("Non-confirmed disagreements", "non_confirmed_disagreements"),
                       ("Pending candidates", "pending_candidates"),
                       ("Mean adequacy", "mean_adequacy"), ("Mean fluency", "mean_fluency"),
                       ("Required five disagreements", "required_five_disagreements")):
        lines.append(f"| {label} | {summary[key]} |")
    lines += ["", "Ayrıntılar: `human_review_summary.md`, `human_review_summary.json`. "
              "Özgün Türkçe açıklamalar `human_review.csv`, akademik İngilizce çevirileri "
              "`human_review_explanations_en.csv` dosyasındadır. Agent ön incelemeleri öğrenci kararlarından ayrıdır.",
              "", "Metodolojik sınırlamalar:", ""]
    lines.extend(f"- {item}" for item in summary["limitations"])
    return "\n".join(lines) + "\n"


def render_summary(summary):
    lines = ["# İnsan değerlendirmesi özeti", "", overview(summary),
             "## Tamamlanan kayıtlar", "",
             "| Sample ID | T | Adequacy | Fluency | Reference quality | Confirmed disagreement |",
             "|---|---:|---:|---:|---|---|"]
    for r in summary["completed_reviews"]:
        lines.append(f"| {r['sample_id']} | {r['temperature']} | {r['adequacy']} | {r['fluency']} | "
                     f"{r['reference_quality']} | {str(r['disagreement_confirmed']).lower()} |")
    lines += ["", "## Öğrencinin doğruladığı uyuşmazlıklar", "",
              "Aşağıdaki İngilizce metinler yalnızca öğrenci yorumlarının editoryal çevirisidir; "
              "ek bir insan değerlendirmesi veya yeni gerekçe değildir. Metrikler özgün kayıtların cümle skorlarıdır."]
    for r in summary["confirmed_disagreement_evidence"]:
        lines += ["", f"### {r['sample_id']} — T={r['temperature']}", "",
                  "Source:", "", r["source"], "", "Reference:", "", r["reference"], "",
                  "Original model output:", "", r["translation"], "",
                  f"- Sentence BLEU: {r['metrics']['bleu']}",
                  f"- Sentence METEOR ×100: {r['metrics']['meteor']}",
                  f"- Sentence chrF: {r['metrics']['chrf']}",
                  f"- Human adequacy: {r['adequacy']}/5; fluency: {r['fluency']}/5; reference quality: {r['reference_quality']}.",
                  "- Confirmed disagreement: true; review status: completed.", "",
                  "Öğrencinin özgün Türkçe açıklaması:", "", r["explanation_tr"], "",
                  "Academic English translation of the student's explanation:", "", r["explanation_en"] or "Not supplied."]
    return "\n".join(lines) + "\n"


def save_summary(analysis_dir):
    """Write derived summaries only; never edit the student's review CSV."""
    folder = Path(analysis_dir)
    summary = summarize_reviews(folder / "human_review.csv")
    (folder / "human_review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (folder / "human_review_summary.md").write_text(render_summary(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_dir", type=Path)
    args = parser.parse_args()
    summary = save_summary(args.analysis_dir)
    print(f"Completed: {summary['completed_human_reviews']}; confirmed: {summary['confirmed_disagreements']}; "
          f"pending: {summary['pending_candidates']}")


if __name__ == "__main__":
    main()
