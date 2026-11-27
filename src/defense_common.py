"""Small shared helpers for isolated defense experiments and live demos."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src import config
from src.evaluate_metrics import evaluation_hypothesis
from src.metrics import corpus_scores, metric_settings, sentence_scores
from src.ollama_client import inspect_server, request_payload, translate, translate_payload
from src.pilot_test import write_json
from src.prepare_dataset import sha256_file, validate_saved_dataset
from src.run_experiment import load_main_samples, validate_frozen_config

MAIN_RUN = config.ROOT_DIR / "results/main/20261126T114412_767767Z_736f0c9c"


def first_five(split):
    """Validate frozen inputs, then retain their original CSV order."""
    validate_frozen_config()
    test = load_main_samples()
    if split not in ("development", "test"):
        raise ValueError("Expected development or test")
    return (validate_saved_dataset() if split == "development" else test)[:5]


def new_run(root):
    path = Path(root) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def score_record(row):
    """Reuse the main experiment's failure policy and exact metric functions."""
    if "reference" not in row:
        return {**row, "scores": None, "scoring_hypothesis": None, "scoring_errors": []}
    hypothesis, reasons = evaluation_hypothesis(row, config.GENERATION_OPTIONS["num_predict"])
    return {**row, "scores": sentence_scores(hypothesis, row["reference"]),
            "scoring_hypothesis": hypothesis, "scoring_errors": reasons}


def group_scores(rows):
    """Never substitute the mean of sentence BLEU for corpus BLEU."""
    if not rows:
        return None
    return {"sample_count": len(rows),
            "failure_count": sum(bool(r["scoring_errors"]) for r in rows),
            **corpus_scores([r["scoring_hypothesis"] for r in rows], [r["reference"] for r in rows])}


def payload_for(item):
    return request_payload(item["source"], item["temperature"], seed=item["seed"])


def execute_plan(run_dir, plan, *, payload_builder=payload_for, display=None):
    """Preflight once, warm up separately, and persist each real attempt immediately."""
    status = {"status": "preflight", "origin": "live_ollama", "planned_measured_requests": len(plan),
              "completed_measured_requests": 0, "warmup_included": False, "errors": []}
    rows = []
    references = [r["reference"] for r in plan if "reference" in r]
    manifest = {"plan": plan, "python": platform.python_version(), "platform": platform.platform(),
                "model": config.MODEL, "model_id": config.EXPECTED_MODEL_ID,
                "api_base_url": config.API_BASE_URL,
                "requests": [payload_builder(r) for r in plan],
                "metric_settings": metric_settings(references) if references else None,
                "failure_policy": "Failed attempts retain raw text; score an empty hypothesis. No retry.",
                "source_hashes": {p.name: sha256_file(p) for p in sorted((config.ROOT_DIR / "src").glob("*.py"))},
                "data_hashes": {p.name: sha256_file(p) for p in sorted(config.DATA_DIR.glob("*")) if p.is_file()}}
    write_json(run_dir / "run_config.json", manifest)
    write_json(run_dir / "run_summary.json", status)
    try:
        validate_frozen_config()
        evidence = inspect_server()
        write_json(run_dir / "preflight.json", evidence)
        status["errors"].extend(evidence["errors"])
        if not evidence["responses"].get("version", {}).get("body", {}).get("version"):
            status["errors"].append("Ollama version could not be verified")
        if status["errors"]:
            status["status"] = "blocked_before_warmup"
            return rows, status
        status["status"] = "warmup"
        write_json(run_dir / "run_summary.json", status)
        warmup = translate(config.WARMUP_SOURCE, plan[0]["temperature"], seed=42)
        write_json(run_dir / "warmup.json", {"measured": False, "request": request_payload(
            config.WARMUP_SOURCE, plan[0]["temperature"]), **warmup})
        if not warmup["success"]:
            status["status"] = "blocked_at_warmup"
            status["errors"].append(warmup["error"])
            return rows, status
        status["status"] = "running"
        with (run_dir / "measurements.jsonl").open("x", encoding="utf-8") as handle:
            for index, item in enumerate(plan, 1):
                status["in_flight_execution_index"] = index
                write_json(run_dir / "run_summary.json", status)
                payload = payload_builder(item)
                result = translate_payload(payload)
                row = score_record({**item, **result, "execution_index": index,
                                    "origin": "live_ollama", "request": payload})
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                rows.append(row)
                status["completed_measured_requests"] = len(rows)
                status["in_flight_execution_index"] = None
                write_json(run_dir / "run_summary.json", status)
                if display:
                    display(row)
                else:
                    print(f"{index}/{len(plan)} {item['measurement_id']} success={row['success']} "
                          f"time={row['wall_time_seconds']:.3f}s", flush=True)
        status["status"] = "completed" if all(r["success"] for r in rows) else "completed_with_failures"
    except KeyboardInterrupt:
        status["status"] = "interrupted"
        status["errors"].append("Interrupted; completed attempts retained; no retry.")
    except Exception as exc:
        status["status"] = "failed"
        status["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        status["completed_measured_requests"] = len(rows)
        status["inference_failure_count"] = sum(not r["success"] for r in rows)
        status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(run_dir / "run_summary.json", status)
        print(f"Run status: {status['status']}; records: {run_dir}", flush=True)
        for error in status["errors"]:
            print(error, flush=True)
    return rows, status


def show_scores(label, scores):
    print(f"{label:<24} {'BLEU':>9} {'METEOR':>9} {'chrF':>9}")
    print(f"{'Score (0-100)':<24} {scores['bleu']:9.4f} {scores['meteor']:9.4f} {scores['chrf']:9.4f}")
