"""Validate and evaluate an existing pilot or main run without inference."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from src import config
from src.metrics import corpus_scores, metric_settings, sentence_scores
from src.ollama_client import request_payload
from src.prepare_dataset import sha256_file, validate_saved_dataset
from src.run_experiment import (
    ORDER_SEED, build_execution_order, load_main_samples, performance_summary, validate_frozen_config,
)

CORPUS_FIELDS = ["temperature", "sample_count", "success_count", "failure_count",
                 "bleu", "meteor_raw", "meteor", "chrf"]
SENTENCE_FIELDS = ["sample_id", "temperature", "source", "reference", "translation", "success",
                   "bleu", "meteor_raw", "meteor", "chrf"]
PERFORMANCE_FIELDS = [
    "expected_sample_count", "inference_success_count", "inference_failure_count",
    "token_limit_count", "token_limit_suspected_count", "mean_wall_time_seconds",
    "median_wall_time_seconds", "mean_load_duration_seconds", "mean_eval_count",
    "mean_tokens_per_second", "aggregate_tokens_per_second",
    "wall_time_observation_count", "load_duration_observation_count",
    "token_count_observation_count", "token_rate_observation_count",
]
MANUAL_START = "<!-- MANUAL_REVIEW_START -->"
MANUAL_END = "<!-- MANUAL_REVIEW_END -->"


def read_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path.name}, line {number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}, line {number}: expected an object")
        rows.append(row)
    return rows


def validate_records(rows, development, temperatures=config.TEMPERATURES, sample_count=config.PILOT_SIZE):
    """Reject missing/duplicate pairs and source/reference mismatches before scoring."""
    samples = development[:sample_count]
    expected = {r["sample_id"]: r for r in samples}
    if len(samples) != sample_count or len(expected) != sample_count:
        raise ValueError(f"Expected {sample_count} unique dataset sample IDs")
    indexed = {}
    required = {"sample_id", "temperature", "source", "reference", "translation",
                "success", "error", "done_reason", "eval_count"}
    for row in rows:
        if not required <= row.keys():
            raise ValueError(f"Missing result fields: {sorted(required - row.keys())}")
        sample_id, temperature = row["sample_id"], row["temperature"]
        if not isinstance(sample_id, str) or sample_id not in expected:
            raise ValueError(f"Unexpected sample_id: {sample_id!r}")
        if type(temperature) not in (float, int) or temperature not in temperatures:
            raise ValueError(f"Unexpected temperature: {temperature!r}")
        key = (sample_id, temperature)
        if key in indexed:
            raise ValueError(f"Duplicate sample_id/temperature: {key}")
        for field in ("source", "reference"):
            if row[field] != expected[sample_id][field]:
                raise ValueError(f"{field} mismatch for {key} against dataset CSV")
        if type(row["success"]) is not bool:
            raise ValueError(f"success must be a JSON boolean for {key}")
        if row["translation"] is not None and not isinstance(row["translation"], str):
            raise ValueError(f"translation must be a string or null for {key}")
        indexed[key] = row
    expected_keys = {(sample_id, t) for sample_id in expected for t in temperatures}
    if set(indexed) != expected_keys:
        raise ValueError(f"Missing sample_id/temperature records: {sorted(expected_keys - indexed.keys())}")
    return indexed


def evaluation_hypothesis(row, num_predict):
    """Keep invalid attempts in the denominator, using an empty scoring hypothesis."""
    reasons = []
    if not row["success"]:
        reasons.append("inference_failed")
    if row["error"]:
        reasons.append("inference_error")
    if not isinstance(row["translation"], str) or not row["translation"].strip():
        reasons.append("empty_translation")
    if row["done_reason"] != "stop":
        reasons.append("token_limit" if row["done_reason"] == "length" else "incomplete_or_unknown_stop")
    count = row["eval_count"]
    if type(count) is not int or count < 0:
        reasons.append("invalid_token_count")
    elif count >= num_predict:
        reasons.append("token_limit_reached_or_suspected")
    return ("" if reasons else row["translation"]), reasons


def check_csv_copy(path, rows):
    """Check every original CSV field against the canonical JSONL representation."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields, csv_rows = reader.fieldnames, list(reader)
    if not rows or not fields or len(fields) != len(set(fields)) or len(csv_rows) != len(rows):
        raise ValueError("CSV/JSONL count or header mismatch")
    for number, (csv_row, row) in enumerate(zip(csv_rows, rows), 1):
        expected = {k: "" if v is None else str(v) for k, v in row.items()}
        if set(fields) != set(row) or csv_row != expected:
            raise ValueError(f"CSV/JSONL content mismatch at row {number}")


def check_raw_responses(raw_rows, indexed, run):
    """Check raw output alignment without modifying or sending any API payload."""
    seen = set()
    for raw in raw_rows:
        key = (raw.get("sample_id"), raw.get("temperature"))
        if key not in indexed or key in seen:
            raise ValueError(f"Unexpected or duplicate raw response: {key}")
        seen.add(key)
        row = indexed[key]
        if raw.get("success") != row["success"] or raw.get("error") != row["error"]:
            raise ValueError(f"Raw response status mismatch: {key}")
        request = raw.get("request", {})
        expected_messages = [{"role": "system", "content": run["system_prompt"]},
                             {"role": "user", "content": row["source"]}]
        if request.get("messages") != expected_messages or request.get("model") != run["model"]:
            raise ValueError(f"Raw request source/model mismatch: {key}")
        if request.get("options") != {**run["options"], "temperature": row["temperature"]}:
            raise ValueError(f"Raw request generation options mismatch: {key}")
        for field in ("think", "stream", "keep_alive"):
            if request.get(field) != run.get(field):
                raise ValueError(f"Raw request {field} mismatch: {key}")
        if "execution_index" in row and raw.get("execution_index") != row["execution_index"]:
            raise ValueError(f"Raw execution_index mismatch: {key}")
        body = raw.get("raw_response")
        if body is not None:
            if json.loads(raw["raw_response_text"]) != body:
                raise ValueError(f"Raw JSON/text mismatch: {key}")
        if isinstance(body, dict):
            message = body.get("message") or {}
            if message.get("content") != row["translation"]:
                raise ValueError(f"Raw translation mismatch: {key}")
            for field in ("done_reason", "eval_count"):
                if body.get(field) != row[field]:
                    raise ValueError(f"Raw {field} mismatch: {key}")
        if row["success"] and (not isinstance(body, dict) or body.get("done") is not True
                               or raw.get("http_status") != 200):
            raise ValueError(f"Successful record contradicts raw completion/status: {key}")
    if seen != set(indexed):
        raise ValueError("Missing raw response records")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_text(value):
    """Escape display syntax only; stored data and scored strings remain unchanged."""
    if value is None:
        return "∅ (çıktı yok)"
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(
        ">", "&gt;").replace("|", "&#124;").replace("\n", "<br>")


def render_review(sentences, corpus, fingerprint, previous=""):
    """Render every output and preserve a human review only for identical inputs/settings."""
    marker = f"<!-- EVALUATION_FINGERPRINT: {fingerprint} -->"
    manual = "Elle inceleme henüz eklenmedi; otomatik skorlar anlamsal doğruluğu kanıtlamaz."
    if marker in previous and MANUAL_START in previous and MANUAL_END in previous:
        manual = previous.split(MANUAL_START, 1)[1].split(MANUAL_END, 1)[0].strip()
    lines = ["# Pilot metrik değerlendirmesi", "", marker, "",
             "Bu inceleme mevcut 10 development örneğinin 30 çıktısını değerlendirir. "
             "Yeni inference yapılmaz. BLEU, METEOR ve chrF tabloda 0–100 ölçeğindedir; "
             "bu ortak ölçek aynı kalite kavramını ölçtükleri anlamına gelmez. "
             "Cümle BLEU'sunda effective_order=true kullanılır; corpus BLEU cümle ortalaması değildir.", "",
             "| Temperature | Örnek | Başarılı | Başarısız/geçersiz | BLEU | METEOR | chrF |",
             "|---|---|---|---|---|---|---|"]
    for row in corpus:
        lines.append(f"| {row['temperature']} | {row['sample_count']} | {row['success_count']} | "
                     f"{row['failure_count']} | {row['bleu']:.4f} | {row['meteor']:.4f} | {row['chrf']:.4f} |")
    lines += ["", "Geçersiz çıktılar boş hipotezle değerlendirilir; hiçbir beklenen örnek çıkarılmaz. "
              "Aşağıdaki çeviri sütunu özgün çıktıyı korur. success değerlendirmeye uygunluk durumudur. "
              "Eksik kayıt veya eşleşme hatası değerlendirmeyi durdurur."]
    identical = []
    for sample_id in dict.fromkeys(r["sample_id"] for r in sentences):
        group = [r for r in sentences if r["sample_id"] == sample_id]
        lines += ["", f"## {sample_id}", "", f"**Kaynak:** {markdown_text(group[0]['source'])}", "",
                  f"**Referans:** {markdown_text(group[0]['reference'])}", "",
                  "| Temperature | Özgün çeviri | success | BLEU | METEOR | chrF |",
                  "|---|---|---|---|---|---|"]
        for r in group:
            lines.append(f"| {r['temperature']} | {markdown_text(r['translation'])} | {r['success']} | "
                         f"{r['bleu']:.4f} | {r['meteor']:.4f} | {r['chrf']:.4f} |")
        pairs = [f"{a['temperature']} = {b['temperature']}" for i, a in enumerate(group)
                 for b in group[i + 1:] if a["translation"] == b["translation"] and a["translation"]]
        if pairs:
            identical.append(f"- {sample_id}: {', '.join(pairs)}")
    lines += ["", "## Birebir aynı çıktılar", "", *(identical or ["Birebir aynı çıktı bulunmadı."]),
              "", "## Elle incelenen çeviri sorunları", "", MANUAL_START, manual, MANUAL_END, ""]
    return "\n".join(lines)


def validate_main_run(run_dir, run, samples, rows):
    """Require the pinned design, completed status, and exact saved execution plan."""
    validate_frozen_config()
    if (run.get("schema_version") != 1 or run.get("dataset_split") != "test"
            or run.get("expected_sample_count") != 150 or run.get("expected_request_count") != 450
            or run.get("generation_seed") != config.SEED or run.get("order_seed") != ORDER_SEED):
        raise ValueError("Invalid main experiment metadata")
    payload = request_payload(config.WARMUP_SOURCE, config.TEMPERATURES[0])
    for field in ("model", "options", "think", "stream", "keep_alive"):
        expected = config.GENERATION_OPTIONS if field == "options" else payload[field]
        if run.get(field) != expected:
            raise ValueError(f"Frozen run parameter mismatch: {field}")
    if run.get("system_prompt") != config.SYSTEM_PROMPT:
        raise ValueError("Frozen system prompt mismatch")
    if run.get("test_csv_sha256") != sha256_file(config.DATA_DIR / "test_150.csv"):
        raise ValueError("Main/test dataset hash mismatch")
    plan_path = run_dir / "execution_order.json"
    if run.get("execution_order_sha256") != sha256_file(plan_path):
        raise ValueError("Execution plan hash mismatch")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan != build_execution_order(samples, run["order_seed"]):
        raise ValueError("Saved execution plan differs from the balanced deterministic design")
    if len(rows) != len(plan["requests"]):
        raise ValueError("Incomplete main experiment")
    for row, expected in zip(rows, plan["requests"]):
        for field in ("sample_id", "dataset_index", "temperature", "execution_index"):
            if row.get(field) != expected[field]:
                raise ValueError(f"Execution plan {field} mismatch at {expected['execution_index']}")
        if row.get("seed") != config.SEED:
            raise ValueError("Generation seed mismatch")
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    expected_status = "completed" if all(r["success"] for r in rows) else "completed_with_failures"
    if (summary.get("status") != expected_status or summary.get("completed_measured_requests") != 450
            or summary.get("in_flight_execution_index") is not None or summary.get("warmup_included") is not False):
        raise ValueError("Main run is not confirmed complete by its summary")
    for name in ("translations.jsonl", "translations.csv", "raw_responses.jsonl"):
        if summary.get("result_file_sha256", {}).get(name) != sha256_file(run_dir / name):
            raise ValueError(f"Main result hash mismatch: {name}")


def evaluate(run_dir, experiment_type=None):
    """Validate all inputs before creating the evaluation output directory."""
    run_dir = Path(run_dir).resolve()
    development = validate_saved_dataset()
    run = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    declared_type = run.get("experiment_type")
    if experiment_type and declared_type and experiment_type != declared_type:
        raise ValueError("CLI experiment type conflicts with run metadata")
    kind = experiment_type or declared_type
    if kind is None:
        # Legacy pilots have no type field; identify them by explicit sample IDs and provenance.
        if run.get("sample_ids") != [r["sample_id"] for r in development[:config.PILOT_SIZE]]:
            raise ValueError("Unknown legacy run type; specify --experiment-type")
        kind = "pilot"
    if kind not in ("pilot", "main"):
        raise ValueError(f"Unknown experiment type: {kind}")
    samples = load_main_samples() if kind == "main" else development[:config.PILOT_SIZE]
    sample_count = 150 if kind == "main" else config.PILOT_SIZE
    result_name = "translations" if kind == "main" else "results"
    metadata_path = config.DATA_DIR / "dataset_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dev_hash = sha256_file(config.DATA_DIR / "dev_20.csv")
    if run["dev_csv_sha256"] != dev_hash or run["dataset_metadata_sha256"] != sha256_file(metadata_path):
        raise ValueError("Run/development dataset hash mismatch")
    expected_ids = [r["sample_id"] for r in samples]
    if run["sample_ids"] != expected_ids or run["temperatures"] != list(config.TEMPERATURES):
        raise ValueError("Sample IDs or temperatures differ from the declared experiment design")
    num_predict = run["options"]["num_predict"]
    if type(num_predict) is not int or num_predict <= 0:
        raise ValueError("Invalid recorded num_predict")
    rows = read_jsonl(run_dir / f"{result_name}.jsonl")
    indexed = validate_records(rows, samples, sample_count=sample_count)
    if kind == "main":
        validate_main_run(run_dir, run, samples, rows)
    check_csv_copy(run_dir / f"{result_name}.csv", rows)
    check_raw_responses(read_jsonl(run_dir / "raw_responses.jsonl"), indexed, run)
    performance = performance_summary(rows, expected_count=sample_count, num_predict=num_predict)
    sentences, corpora, invalid = [], [], []
    for temperature in config.TEMPERATURES:
        hypotheses, references = [], []
        failure_count = 0
        for sample_id in expected_ids:
            row = indexed[(sample_id, temperature)]
            hypothesis, reasons = evaluation_hypothesis(row, num_predict)
            if reasons:
                failure_count += 1
                invalid.append({"sample_id": sample_id, "temperature": temperature, "reasons": reasons})
            hypotheses.append(hypothesis)
            references.append(row["reference"])
            sentences.append({k: row[k] for k in SENTENCE_FIELDS[:5]} | {
                "success": not reasons, **sentence_scores(hypothesis, row["reference"])})
        corpora.append({"temperature": temperature, "sample_count": len(hypotheses),
                        "success_count": len(hypotheses) - failure_count, "failure_count": failure_count,
                        **corpus_scores(hypotheses, references)})
        if kind == "main":
            corpora[-1].update({field: performance[str(temperature)][field] for field in PERFORMANCE_FIELDS})
    settings = metric_settings(references)
    settings.update({
        "dataset": {"name": metadata["dataset_name"], "configuration": metadata["configuration"],
                    "revision": metadata["revision"], "evaluated_split": "test" if kind == "main" else "validation",
                    "sample_ids": expected_ids},
        "dataset_hashes": {name: sha256_file(config.DATA_DIR / name)
                           for name in ("dev_20.csv", "test_150.csv", "dataset_metadata.json")},
        "input_hashes": {name: sha256_file(run_dir / name) for name in (
            "run_config.json", f"{result_name}.jsonl", f"{result_name}.csv", "raw_responses.jsonl")},
        "evaluation_code_hashes": {name: sha256_file(config.ROOT_DIR / "src" / name)
                                   for name in ("metrics.py", "evaluate_metrics.py")},
        "failure_policy": {
            "hypothesis": "Empty string for failed, errored, empty, incomplete or token-limited inference",
            "denominator": f"All {sample_count} expected samples per temperature; no dropping",
            "integrity_errors": "Missing/duplicate records, mismatched texts or hashes abort before scoring",
            "sentence_translation_column": "Original unmodified output, even if an empty hypothesis was scored",
            "success_column": "Evaluation validity; may be false even when the original success flag is true",
            "failure_count": "Count of invalid scoring hypotheses, not only original success=false flags",
            "num_predict": num_predict,
        },
        "invalid_hypotheses": invalid,
    })
    if kind == "main":
        settings["experiment_type"] = kind
        settings["input_hashes"].update({name: sha256_file(run_dir / name)
                                        for name in ("execution_order.json", "run_summary.json", "environment.json")})
        settings["performance_policy"] = (
            "Wall time includes all recorded attempts; load duration is reported separately. "
            "Token counts/rates use all nonnegative available telemetry, including failed/truncated attempts. "
            "Missing telemetry is not imputed; observation counts are reported. "
            "Mean token/s is the arithmetic mean of per-request eval_count/(eval_duration_ns/1e9); "
            "aggregate token/s is sum(eval_count)/(sum(eval_duration_ns)/1e9) on the same observations. "
            "Token-limit and suspected counts are disjoint."
        )
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    output = run_dir / "evaluation"
    review_path = output / "pilot_review.md"
    previous = review_path.read_text(encoding="utf-8") if review_path.exists() else ""
    review = render_review(sentences, corpora, fingerprint, previous) if kind == "pilot" else None
    output.mkdir(exist_ok=True)
    write_csv(output / "corpus_metrics.csv", CORPUS_FIELDS + (PERFORMANCE_FIELDS if kind == "main" else []), corpora)
    write_csv(output / "sentence_metrics.csv", SENTENCE_FIELDS, sentences)
    corpus_document = {"corpus_metrics": corpora,
                       "original_inference_failure_count": sum(not r["success"] for r in rows),
                       "invalid_hypothesis_count": len(invalid), "invalid_hypotheses": invalid}
    if kind == "main":
        corpus_document["performance"] = performance
    for name, value in (("corpus_metrics.json", corpus_document), ("metric_settings.json", settings)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if review is not None:
        review_path.write_text(review, encoding="utf-8")
    return corpus_document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Existing pilot or main experiment directory")
    parser.add_argument("--experiment-type", choices=("pilot", "main"), help="Optional explicit run type; must agree with metadata")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.run_dir, args.experiment_type), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Evaluation aborted: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
