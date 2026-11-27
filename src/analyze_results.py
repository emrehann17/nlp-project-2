"""Offline paired uncertainty, diversity and preliminary error analysis."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
import unicodedata
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

from src import config
from src.evaluate_metrics import (check_csv_copy, check_raw_responses, evaluation_hypothesis,
                                  read_jsonl, validate_main_run, validate_records, write_csv)
from src.metrics import BLEU_OPTIONS, CHRF_OPTIONS, corpus_scores, metric_settings, sentence_scores
from src.prepare_dataset import sha256_file, validate_saved_dataset
from src.run_experiment import load_main_samples
from src.human_evaluation import overview, save_summary as save_human_summary

METRICS = ("bleu", "meteor", "chrf")
HUMAN_FIELDS = ["human_adequacy_score", "human_fluency_score", "human_reference_quality",
                "human_disagreement_confirmed", "human_explanation", "review_status"]
DEFAULT_PILOT = config.PILOT_DIR / "20261126T112108_715958Z"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_run(run_dir, kind="main"):
    """Read and validate existing artifacts without calling the evaluator's writer."""
    run_dir = Path(run_dir).resolve()
    run = read_json(run_dir / "run_config.json")
    dev = validate_saved_dataset()
    samples = load_main_samples() if kind == "main" else dev[:10]
    n = 150 if kind == "main" else 10
    if kind not in ("main", "pilot") or run.get("experiment_type", "pilot") != kind:
        raise ValueError("Run type mismatch")
    if run["sample_ids"] != [r["sample_id"] for r in samples] or run["temperatures"] != list(config.TEMPERATURES):
        raise ValueError("Run sample IDs or temperatures mismatch")
    name = "translations" if kind == "main" else "results"
    records = read_jsonl(run_dir / f"{name}.jsonl")
    indexed = validate_records(records, samples, sample_count=n)
    if kind == "main":
        validate_main_run(run_dir, run, samples, records)
    check_csv_copy(run_dir / f"{name}.csv", records)
    check_raw_responses(read_jsonl(run_dir / "raw_responses.jsonl"), indexed, run)
    settings = read_json(run_dir / "evaluation/metric_settings.json")
    for filename, expected in settings["input_hashes"].items():
        if sha256_file(run_dir / filename) != expected:
            raise ValueError(f"Input provenance mismatch: {filename}")
    for filename, expected in settings["dataset_hashes"].items():
        if sha256_file(config.DATA_DIR / filename) != expected:
            raise ValueError(f"Dataset provenance mismatch: {filename}")
    if settings["evaluation_code_hashes"]["metrics.py"] != sha256_file(config.ROOT_DIR / "src/metrics.py"):
        raise ValueError("Metric calculation code has changed")
    current = metric_settings([r["reference"] for r in samples])
    for key in ("libraries", "signatures", "bleu", "chrf", "meteor"):
        if current[key] != settings[key]:
            raise ValueError(f"Metric methodology mismatch: {key}")
    sentences = read_csv(run_dir / "evaluation/sentence_metrics.csv")
    seen = set()
    for row in sentences:
        row["temperature"] = float(row["temperature"])
        key = (row["sample_id"], row["temperature"])
        if key in seen or key not in indexed:
            raise ValueError(f"Duplicate or unexpected sentence score: {key}")
        seen.add(key)
        original = indexed[key]
        for field in ("source", "reference", "translation"):
            if row[field] != (original[field] if original[field] is not None else ""):
                raise ValueError(f"Sentence score {field} mismatch: {key}")
        hypothesis, reasons = evaluation_hypothesis(original, run["options"]["num_predict"])
        if row["success"] != str(not reasons):
            raise ValueError(f"Scoring validity mismatch: {key}")
        row["success"] = not reasons
        expected_scores = sentence_scores(hypothesis, original["reference"])
        for metric in (*METRICS, "meteor_raw"):
            row[metric] = float(row[metric])
            if not math.isclose(row[metric], expected_scores[metric], abs_tol=1e-9, rel_tol=1e-10):
                raise ValueError(f"Stored sentence score mismatch: {key}, {metric}")
        row["eval_count"] = original["eval_count"]
        row["scoring_hypothesis"] = hypothesis
    if seen != set(indexed):
        raise ValueError("Missing sentence metric records")
    corpus = read_json(run_dir / "evaluation/corpus_metrics.json")["corpus_metrics"]
    check_csv_copy(run_dir / "evaluation/corpus_metrics.csv", corpus)
    if [r["temperature"] for r in corpus] != list(config.TEMPERATURES):
        raise ValueError("Corpus temperature mismatch")
    for row in corpus:
        group = [s for s in sentences if s["temperature"] == row["temperature"]]
        actual = corpus_scores([s["scoring_hypothesis"] for s in group], [s["reference"] for s in group])
        if row["sample_count"] != n or any(not math.isclose(row[m], actual[m], abs_tol=1e-9) for m in METRICS):
            raise ValueError("Stored corpus score/count mismatch")
    protected = [p for p in run_dir.iterdir() if p.is_file()] + list((run_dir / "evaluation").glob("*"))
    return {"run_dir": run_dir, "run": run, "samples": samples, "records": records,
            "sentences": sentences, "corpus": corpus, "settings": settings,
            "hashes": {str(p.relative_to(run_dir)): sha256_file(p) for p in protected if p.is_file()}}


def aligned_rows(sentences):
    """Build a source-by-temperature matrix; never depend on file row order."""
    ids = sorted({r["sample_id"] for r in sentences})
    indexed = {(r["sample_id"], r["temperature"]): r for r in sentences}
    if len(indexed) != len(sentences) or len(sentences) != len(ids) * len(config.TEMPERATURES):
        raise ValueError("Incomplete or duplicate source/temperature matrix")
    if set(indexed) != set(itertools.product(ids, config.TEMPERATURES)):
        raise ValueError("Unexpected or missing source/temperature pair")
    groups = [[indexed[(sid, t)] for sid in ids] for t in config.TEMPERATURES]
    for i in range(len(ids)):
        if len({(group[i]["source"], group[i]["reference"]) for group in groups}) != 1:
            raise ValueError(f"Source/reference mismatch across temperatures: {ids[i]}")
    return ids, groups


def comparison_normalize(text):
    """Normalize NFC and whitespace only; preserve case, spelling and punctuation."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def diversity_statistics(sentences):
    ids, groups = aligned_rows(sentences)
    output, lengths, competitions = [], [], []
    for policy, normalize in (("raw", lambda x: x), ("nfc_whitespace", comparison_normalize)):
        counts = Counter(len({normalize(group[i]["translation"]) for group in groups}) for i in range(len(ids)))
        for unique in (1, 2, 3):
            output.append({"normalization": policy, "statistic": "unique_translation_count",
                           "comparison": str(unique), "count": counts[unique], "source_count": len(ids),
                           "proportion": counts[unique] / len(ids)})
        for a, b in itertools.combinations(range(3), 2):
            count = sum(normalize(x["translation"]) == normalize(y["translation"]) for x, y in zip(groups[a], groups[b]))
            output.append({"normalization": policy, "statistic": "pairwise_exact_match",
                           "comparison": f"{config.TEMPERATURES[a]} vs {config.TEMPERATURES[b]}",
                           "count": count, "source_count": len(ids), "proportion": count / len(ids)})
    for t, group in zip(config.TEMPERATURES, groups):
        token_counts = [r["eval_count"] for r in group if type(r["eval_count"]) is int and r["eval_count"] >= 0]
        lengths.append({"temperature": t, "mean_words": float(np.mean([len(r["translation"].split()) for r in group])),
                        "mean_characters": float(np.mean([len(r["translation"]) for r in group])),
                        "mean_output_tokens": float(np.mean(token_counts)) if token_counts else None,
                        "token_observations": len(token_counts)})
    # Pairwise wins/losses/ties per temperature, including reverse comparisons.
    for metric in METRICS:
        for a, b in itertools.permutations(range(3), 2):
            delta = np.array([x[metric] - y[metric] for x, y in zip(groups[a], groups[b])])
            tied = np.isclose(delta, 0, rtol=0, atol=1e-9)
            competitions.append({"metric": metric, "temperature": config.TEMPERATURES[a],
                                 "opponent": config.TEMPERATURES[b], "wins": int(np.sum((delta > 0) & ~tied)),
                                 "losses": int(np.sum((delta < 0) & ~tied)), "ties": int(np.sum(tied))})
    return output, lengths, competitions


def metric_correlations(sentences):
    """Pearson on scores; Spearman is Pearson on average ranks, without SciPy."""
    _, groups = aligned_rows(sentences)
    results = []
    for temperature, group in zip(config.TEMPERATURES, groups):
        frame = pd.DataFrame([{m: r[m] for m in METRICS} for r in group])
        for method in ("pearson", "spearman"):
            values = frame if method == "pearson" else frame.rank(method="average")
            matrix = values.corr(method="pearson")
            for a, b in itertools.combinations(METRICS, 2):
                coefficient = matrix.loc[a, b]
                results.append({"temperature": temperature, "method": method, "metric_a": a, "metric_b": b,
                                "coefficient": float(coefficient) if np.isfinite(coefficient) else None,
                                "sample_count": len(group)})
    return results


def bootstrap_indices(sample_count, repetitions=1000, seed=2026):
    """Draw source indices once, then share each row across all temperatures."""
    return np.random.default_rng(seed).integers(0, sample_count, size=(repetitions, sample_count))


def paired_bootstrap(sentences, corpus, repetitions=1000, seed=2026, progress=False):
    ids, groups = aligned_rows(sentences)
    indices = bootstrap_indices(len(ids), repetitions, seed)
    draws = np.zeros((repetitions, 3, 3))
    bleu = BLEU(**BLEU_OPTIONS, effective_order=False)
    chrf = CHRF(**CHRF_OPTIONS)
    for repetition, selected in enumerate(indices):
        for t, group in enumerate(groups):
            chosen = [group[int(i)] for i in selected]
            hypotheses = [r["scoring_hypothesis"] for r in chosen]
            references = [r["reference"] for r in chosen]
            draws[repetition, t] = [bleu.corpus_score(hypotheses, [references]).score,
                                     float(np.mean([r["meteor"] for r in chosen])),
                                     chrf.corpus_score(hypotheses, [references]).score]
        if progress and (repetition + 1) % 100 == 0:
            print(f"Paired bootstrap: {repetition + 1}/{repetitions}", flush=True)
    point = {r["temperature"]: r for r in corpus}
    results = []
    for m, metric in enumerate(METRICS):
        for t, temperature in enumerate(config.TEMPERATURES):
            low, high = np.percentile(draws[:, t, m], [2.5, 97.5], method="linear")
            results.append({"metric": metric, "estimate_type": "score", "comparison": str(temperature),
                            "estimate": point[temperature][metric], "ci_lower": float(low), "ci_upper": float(high),
                            "contains_zero": bool(low <= 0 <= high)})
        for a, b in ((1, 0), (2, 0), (2, 1)):
            low, high = np.percentile(draws[:, a, m] - draws[:, b, m], [2.5, 97.5], method="linear")
            results.append({"metric": metric, "estimate_type": "paired_difference",
                            "comparison": f"{config.TEMPERATURES[a]} - {config.TEMPERATURES[b]}",
                            "estimate": point[config.TEMPERATURES[a]][metric] - point[config.TEMPERATURES[b]][metric],
                            "ci_lower": float(low), "ci_upper": float(high), "contains_zero": bool(low <= 0 <= high)})
    return results, hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()


def save_table(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    write_csv(path, list(rows[0]), rows)


def preserve_human_review(path, candidates):
    """Never overwrite a student's review; append only previously unseen candidates."""
    new = [{**r, **{field: "" for field in HUMAN_FIELDS}, "review_status": "pending"} for r in candidates]
    if not path.exists():
        save_table(path, new)
        return
    old = read_csv(path)
    if not old or not set(HUMAN_FIELDS).issubset(old[0]):
        raise ValueError("Incomplete human review schema; refusing to overwrite")
    indexed = {(r["sample_id"], float(r["temperature"])): r for r in old}
    if len(indexed) != len(old):
        raise ValueError("Duplicate human review rows; refusing to overwrite")
    additions = []
    for row in new:
        key = (row["sample_id"], row["temperature"])
        if key in indexed:
            for field in ("source", "reference", "translation"):
                if indexed[key][field] != row[field]:
                    raise ValueError("Human review content conflicts with current candidate; review file preserved")
        else:
            additions.append(row)
    if additions:
        save_table(path, old + additions)


def candidate_rows(data, notes_path):
    notes = read_json(notes_path)
    if notes["translations_jsonl_sha256"] != data["hashes"]["translations.jsonl"]:
        raise ValueError("Candidate annotations belong to another run")
    indexed = {(r["sample_id"], r["temperature"]): r for r in data["sentences"]}
    rows = []
    for note in notes["candidates"]:
        row = indexed[(note["sample_id"], note["temperature"])]
        rows.append({key: row[key] for key in ("sample_id", "temperature", "source", "reference", "translation", *METRICS)} |
                    {"candidate_category": "; ".join(note["categories"]),
                     "agent_assessment": note["assessment"], "reason_for_review": note["reason"],
                     "assessment_status": "agent_preliminary_not_human_validated"})
    if len({r["sample_id"] for r in rows}) < 15 or len({(r['sample_id'], r['temperature']) for r in rows}) != len(rows):
        raise ValueError("Need at least 15 distinct sources and unique candidate pairs")
    return rows


def candidates_markdown(candidates):
    lines = ["# İnsan değerlendirmesi adayları", "",
             "Bu dosya agent ön incelemesidir; öğrenci tarafından doğrulanmış insan değerlendirmesi değildir. "
             "Adaylar 450 çıktının kaynak/referansla incelenmesiyle amaçlı seçilmiştir; hata sıklığı tahmini için temsilî örneklem değildir.", "",
             "İnsan puanlarını human_review.csv dosyasına girin. İlk durumda tüm insan alanları boştur ve review_status=pending'dir.", "",
             "**Adequacy (1–5):** 1=ana anlam büyük ölçüde yanlış/eksik; 2=ciddi anlam kayıpları; "
             "3=ana anlam kısmen korunmuş, önemli hatalar var; 4=ana anlam korunmuş, küçük kusurlar; 5=anlam eksiksiz/doğru. "
             "Kaynağı esas alın; hatalı referansı doğru kabul etmeyin.", "",
             "**Fluency (1–5):** 1=anlaşılması çok güç; 2=çok sayıda dilbilgisi/doğallık sorunu; "
             "3=anlaşılır fakat belirgin sorunlu; 4=küçük dil kusurları; 5=doğal ve düzgün Türkçe.", "",
             "human_reference_quality: good / minor_issues / major_issues / uncertain. "
             "human_disagreement_confirmed: yes / no / uncertain. human_explanation alanında kaynak ve metriğe dayanarak gerekçe yazın. "
             "review_status alanını inceleme bitince reviewed yapın. En az beş metrik–insan uyuşmazlığı ancak öğrenci doğrulamasıyla tamamlanır."]
    for r in candidates:
        lines += ["", f"## {r['sample_id']} — temperature {r['temperature']}", "",
                  f"- Kaynak: {r['source']}", f"- Özgün referans: {r['reference']}", f"- Özgün çeviri: {r['translation']}",
                  f"- BLEU / METEOR ×100 / chrF: {r['bleu']:.4f} / {r['meteor']:.4f} / {r['chrf']:.4f}",
                  f"- Aday kategori: {r['candidate_category']}", f"- **Agent ön incelemesi:** {r['agent_assessment']}",
                  f"- İnceleme gerekçesi: {r['reason_for_review']}"]
    return "\n".join(lines) + "\n"


def ngram_evidence(row):
    """Show actual clipped word matches and shared character 4-grams, not judgments."""
    bleu = BLEU(**BLEU_OPTIONS, effective_order=True)
    score = bleu.sentence_score(row["translation"], [row["reference"]])
    def chargrams(text):
        text = "".join(text.split())
        return Counter(text[i:i+4] for i in range(max(0, len(text)-3)))
    shared = chargrams(row["translation"]) & chargrams(row["reference"])
    examples = [g for g in sorted(shared) if g.isalpha()][:15]
    return (f"13a referans tokenları: `{bleu.tokenizer(row['reference'])}`\n\n"
            f"13a hipotez tokenları: `{bleu.tokenizer(row['translation'])}`\n\n"
            f"1–4 gram eşleşme/toplam: {list(zip(score.counts, score.totals))}. "
            f"Ortak karakter 4-gram örnekleri: {examples}. "
            "Bu 4-gram listesi açıklama içindir; chrF 1–6 derecelerinin tamamını kullanır.\n")


def defense_markdown(data, bootstrap):
    indexed = {(r["sample_id"], r["temperature"]): r for r in data["sentences"]}
    selections = {
        "A.3 — Which results surprised you?": [("test_075", 0.7), ("test_107", 0.7), ("test_145", 0.1)],
        "A.4 — BLEU and chrF disagreement": [("test_011", 0.1), ("test_011", 0.7)],
        "B.1 — Turkish morphology and low BLEU": [("test_043", 0.1), ("test_147", 0.1)],
        "D.1 — Added or missing information": [("test_007", 0.1), ("test_059", 1.2)],
    }
    lines = ["# Savunma için aday kanıtlar", "", "Agent ön incelemesi; kesin savunma yanıtı veya tamamlanmış insan değerlendirmesi değildir."]
    for title, keys in selections.items():
        lines += ["", f"## {title}", ""]
        for key in keys:
            r = indexed[key]
            lines += [f"**{key[0]} / {key[1]}**", "", f"Kaynak: {r['source']}", "", f"Referans: {r['reference']}", "",
                      f"Çıktı: {r['translation']}", "", f"BLEU={r['bleu']:.4f}; METEOR={r['meteor']:.4f}; chrF={r['chrf']:.4f}.", ""]
            if title.startswith(("A.4", "B.1")):
                lines += [ngram_evidence(r), ""]
    means = {str(t): float(np.mean([r['bleu'] for r in data['sentences'] if r['temperature']==t])) for t in config.TEMPERATURES}
    lines += ["## B.2 — Corpus-level vs sentence-level BLEU", "",
              "Corpus BLEU tüm örneklerin eşleşme ve uzunluk istatistiklerini birleştirir; cümle skorlarının ortalaması değildir. "
              "Ek olarak burada corpus effective_order=False, cümle effective_order=True kullanılır.", ""]
    for row in data['corpus']:
        lines.append(f"- T={row['temperature']}: corpus BLEU={row['bleu']:.6f}; yalnızca karşılaştırma için sentence BLEU ortalaması={means[str(row['temperature'])]:.6f}.")
    lines += ["", "## C.1 — Temperature and metric changes", "",
              "Tek seed ve her temperature için tek üretim kullanıldı. Paired bootstrap sıfırı içeren aralıklar, "
              "bu analizde farkın yönünün belirsizliğine işaret eder; eşdeğerlik kanıtı değildir. Çoklu karşılaştırma düzeltmesi yapılmadı.", ""]
    for r in bootstrap:
        if r['estimate_type']=='paired_difference':
            lines.append(f"- {r['metric']} ({r['comparison']}): {r['estimate']:+.4f}; %95 GA [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]; sıfırı içerir={r['contains_zero']}.")
    return "\n".join(lines) + "\n"


def analyze(run_dir, notes_path=None):
    data = load_run(run_dir)
    output = data["run_dir"] / "analysis"
    output.mkdir(exist_ok=True)
    diversity, lengths, competitions = diversity_statistics(data["sentences"])
    correlations = metric_correlations(data["sentences"])
    bootstrap_spec = {"resampling_unit": "source sample_id", "sample_size": 150, "repetitions": 1000,
                      "bootstrap_seed": 2026, "rng": "numpy.default_rng / PCG64", "confidence_level": 0.95,
                      "interval": "percentile; numpy.percentile method=linear; 2.5 and 97.5 percentiles",
                      "paired": "One shared index draw for all three temperatures per repetition",
                      "metric_calculation": "Direct corpus BLEU/chrF; mean of existing sentence METEOR ×100",
                      "limitations": "Exploratory; no multiplicity correction; conditional on one generation seed and these references; not generation variability",
                      "python": platform.python_version(), "numpy": version("numpy"), "input_hashes": data["hashes"],
                      "metric_signatures": data["settings"]["signatures"],
                      "metrics_code_sha256": sha256_file(config.ROOT_DIR / "src/metrics.py")}
    cache = output / "bootstrap_settings.json"
    bootstrap_path = output / "bootstrap_results.csv"
    previous = read_json(cache) if cache.exists() else {}
    if (previous.get("specification") == bootstrap_spec and bootstrap_path.exists()
            and previous.get("results_sha256") == sha256_file(bootstrap_path)):
        bootstrap = read_csv(bootstrap_path)
        for row in bootstrap:
            for field in ("estimate", "ci_lower", "ci_upper"):
                row[field] = float(row[field])
            row["contains_zero"] = row["contains_zero"] == "True"
        print("Reusing verified paired-bootstrap cache.", flush=True)
    else:
        bootstrap, index_hash = paired_bootstrap(data["sentences"], data["corpus"], progress=True)
        save_table(bootstrap_path, bootstrap)
        write_json(cache, {"specification": bootstrap_spec, "resampling_indices_sha256": index_hash,
                           "results_sha256": sha256_file(bootstrap_path)})
    candidates = candidate_rows(data, notes_path or config.ROOT_DIR / "src/error_candidate_notes.json")
    save_table(output / "metric_correlations.csv", correlations)
    save_table(output / "output_diversity.csv", diversity)
    save_table(output / "error_candidates.csv", candidates)
    preserve_human_review(output / "human_review.csv", candidates)
    review_path = output / "human_review_candidates.md"
    if not review_path.exists():
        review_path.write_text(candidates_markdown(candidates), encoding="utf-8")
    defense_path = output / "defense_candidates.md"
    if not defense_path.exists():
        defense_path.write_text(defense_markdown(data, bootstrap), encoding="utf-8")
    summary = {"source_count": len(data["samples"]), "record_count": len(data["sentences"]),
               "corpus_metrics": data["corpus"], "diversity": diversity, "output_lengths": lengths,
               "pairwise_sentence_competitions": competitions, "tie_tolerance": 1e-9,
               "correlations": correlations, "bootstrap": bootstrap,
               "normalization": "Comparison only: NFC plus whitespace collapse; case and punctuation preserved",
               "length_policy": "Words=str.split(); characters=Python len including spaces/punctuation; output tokens=Ollama eval_count",
               "correlation_policy": "Per-temperature N=150 only; no pooled 450-source independence claim; not evidence of semantic accuracy",
               "review": {"candidate_count": len(candidates), "distinct_sources": len({r['sample_id'] for r in candidates}),
                          "agent_status": "preliminary", "human_status": "See student-owned human_review.csv; no human judgments generated"},
               "input_hashes": data["hashes"], "libraries": {n: version(n) for n in ("numpy", "pandas", "matplotlib")}}
    human_summary = save_human_summary(output)
    summary["human_evaluation"] = human_summary
    write_json(output / "analysis_summary.json", summary)
    lines = ["# Ana deney analizi", "", "Mevcut 150 kaynak ve 450 kayıt kullanıldı; yeni inference yapılmadı.", "",
             "## Çıktı çeşitliliği", ""]
    for row in diversity:
        lines.append(f"- {row['normalization']} / {row['statistic']} / {row['comparison']}: {row['count']}/150 (%{100*row['proportion']:.2f}).")
    lines += ["", "## Uzunluklar", ""]
    for row in lengths:
        lines.append(f"- T={row['temperature']}: kelime={row['mean_words']:.3f}, karakter={row['mean_characters']:.3f}, output token={row['mean_output_tokens']:.3f}.")
    lines += ["", "## Cümle skorlarında ikili kazanma/kaybetme/eşitlik", ""]
    for row in competitions:
        lines.append(f"- {row['metric']}, {row['temperature']} vs {row['opponent']}: {row['wins']}/{row['losses']}/{row['ties']} (toplam 150).")
    lines += ["", "## Metrik korelasyonları", "", "Her temperature için N=150; Pearson skorlar, Spearman ortalama sıralar üzerinden hesaplandı. Anlamsal doğruluk kanıtı değildir.", ""]
    for r in correlations:
        lines.append(f"- T={r['temperature']}, {r['method']}, {r['metric_a']}–{r['metric_b']}: {r['coefficient']:.4f}.")
    lines += ["", "## Keşifsel paired bootstrap", "", "Kaynak düzeyinde 1000 tekrar; N=150; seed=2026; %95 percentile aralıkları. BLEU/chrF doğrudan corpus_score ile hesaplandı.", ""]
    for r in bootstrap:
        lines.append(f"- {r['metric']} {r['comparison']} ({r['estimate_type']}): {r['estimate']:.4f}; [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]; sıfırı içerir={r['contains_zero']}.")
    lines += ["", "## Yorum ve sınırlar", "",
              "Temperature değişince bazı kaynaklarda aynı, bazılarında farklı çıktılar gözlendi. Tek seed ve temperature başına tek üretim, aynı temperature içindeki stochastic variability veya yaratıcılığı ölçmez. "
              "Bootstrap bu kaynak örneklemi ve sabit çıktılara koşulludur; generation varyansını kapsamaz. Çoklu karşılaştırma düzeltmesi yapılmadı. "
              "Sıfırı içeren fark aralıkları eşdeğerlik kanıtı değildir. Pilot ve ana deney farklı kaynak kümeleridir; fark yalnızca örneklem büyüklüğüne bağlanamaz. "
              "Metrikler anlam doğruluğunun yerine geçmez; referans kusurları skoru etkiler. Adaylar amaçlı seçildiği için hata prevalansı tahmini değildir.", "",
              f"{len(candidates)} çıktı / {len({r['sample_id'] for r in candidates})} farklı kaynak için agent ön incelemesi hazırlandı. İnsan alanları öğrenciye aittir; en az beş uyuşmazlık henüz doğrulanmış sayılmaz."]
    lines += ["", overview(human_summary)]
    (output / "analysis_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, digest in data["hashes"].items():
        if sha256_file(data["run_dir"] / name) != digest:
            raise ValueError(f"Protected input changed: {name}")
    print(f"Analysis saved: {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--candidate-notes", type=Path, help="Run-bound agent preliminary annotations")
    args = parser.parse_args()
    try:
        analyze(args.run_dir, args.candidate_notes)
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"Analysis aborted: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
