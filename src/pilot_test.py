"""Run one warm-up and 30 measured local requests on development data only."""

import argparse
import csv
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from src import config
from src.ollama_client import inspect_server, request_payload, translate
from src.prepare_dataset import sha256_file, validate_saved_dataset

RESULT_FIELDS = [
    "sample_id", "source", "reference", "translation", "temperature", "seed",
    "success", "error", "wall_time_seconds", "total_duration_ns", "load_duration_ns",
    "prompt_eval_count", "prompt_eval_duration_ns", "eval_count", "eval_duration_ns",
    "done_reason", "tokens_per_second",
]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize(rows):
    """Summarize timing only; no translation-quality metrics are computed."""
    groups = {}
    for label, selected in [("overall", rows)] + [
        (str(t), [r for r in rows if r["temperature"] == t]) for t in config.TEMPERATURES
    ]:
        successes = [r for r in selected if r["success"]]
        timed = [r for r in successes if r["tokens_per_second"] is not None]
        mean = lambda values: statistics.mean(values) if values else None
        groups[label] = {
            "attempts": len(selected), "successes": len(successes),
            "failures": len(selected) - len(successes),
            "token_limit_or_suspected_count": sum(
                (r["error"] or "").startswith("token_limit") for r in selected),
            "mean_wall_time_seconds_all_attempts": mean([r["wall_time_seconds"] for r in selected]),
            "mean_wall_time_seconds_successful": mean([r["wall_time_seconds"] for r in successes]),
            "mean_tokens_per_second_successful": mean([r["tokens_per_second"] for r in timed]),
            "aggregate_tokens_per_second_successful": (
                sum(r["eval_count"] for r in timed) / (sum(r["eval_duration_ns"] for r in timed) / 1e9)
                if timed else None
            ),
        }
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    run_dir = config.PILOT_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    status = {"status": "running", "started_at_utc": started, "planned_measured_requests": 30,
              "completed_measured_requests": 0, "errors": [], "warmup_included": False}
    write_json(run_dir / "summary.json", status)
    try:
        evidence = inspect_server()
        write_json(run_dir / "preflight.json", evidence)
        status["errors"].extend(evidence["errors"])
        for warning in evidence["warnings"]:
            print(f"WARNING: {warning}", file=sys.stderr, flush=True)
        dev = []
        try:
            dev = validate_saved_dataset()
        except Exception as exc:
            status["errors"].append(f"Dataset validation: {type(exc).__name__}: {exc}")
        if status["errors"]:
            status["status"] = "blocked_before_warmup"
            return 1
        samples = dev[:config.PILOT_SIZE]
        write_json(run_dir / "run_config.json", {
            "api_base_url": config.API_BASE_URL, "model": config.MODEL,
            "expected_model_id": config.EXPECTED_MODEL_ID,
            "temperatures": config.TEMPERATURES, "options": config.GENERATION_OPTIONS,
            "system_prompt": config.SYSTEM_PROMPT, "think": config.THINK, "stream": config.STREAM,
            "keep_alive": config.KEEP_ALIVE, "timeout_seconds": config.REQUEST_TIMEOUT,
            "sample_ids": [r["sample_id"] for r in samples],
            "dev_csv_sha256": sha256_file(config.DATA_DIR / "dev_20.csv"),
            "dataset_metadata_sha256": sha256_file(config.DATA_DIR / "dataset_metadata.json"),
            "source_code_sha256": {path.name: sha256_file(path) for path in sorted(
                (config.ROOT_DIR / "src").glob("*.py"))},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{name: version(name) for name in ("datasets", "requests", "huggingface-hub")}},
            "request_order": "Development CSV order; temperatures 0.1, 0.7, 1.2 within each sample",
            "retry_policy": "No automatic retries; every attempted request is recorded once",
            "warmup_source": config.WARMUP_SOURCE,
            "reproducibility_note": "A fixed seed does not guarantee identical GPU outputs across runtimes.",
        })
        print("Running separate warm-up...", flush=True)
        warmup = translate(config.WARMUP_SOURCE, config.TEMPERATURES[0])
        write_json(run_dir / "warmup.json", warmup)
        if not warmup["success"]:
            status["errors"].append(f"Warm-up failed: {warmup['error']}")
            status["status"] = "blocked_at_warmup"
            return 1
        with (run_dir / "results.csv").open("w", encoding="utf-8", newline="") as csv_file, \
             (run_dir / "results.jsonl").open("w", encoding="utf-8") as jsonl_file, \
             (run_dir / "raw_responses.jsonl").open("w", encoding="utf-8") as raw_file:
            writer = csv.DictWriter(csv_file, fieldnames=RESULT_FIELDS, lineterminator="\n")
            writer.writeheader()
            for sample in samples:
                for temperature in config.TEMPERATURES:
                    result = translate(sample["source"], temperature)
                    row = {"sample_id": sample["sample_id"], "source": sample["source"],
                           "reference": sample["reference"],
                           **{key: result[key] for key in RESULT_FIELDS[3:]}}
                    raw = {"sample_id": sample["sample_id"], "temperature": temperature,
                           "request": request_payload(sample["source"], temperature),
                           **{key: result[key] for key in (
                               "raw_response", "raw_response_text", "http_status", "success", "error")}}
                    raw_file.write(json.dumps(raw, ensure_ascii=False) + "\n")
                    jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    writer.writerow(row)
                    for handle in (raw_file, jsonl_file, csv_file):
                        handle.flush()
                    rows.append(row)
                    status["completed_measured_requests"] = len(rows)
                    write_json(run_dir / "summary.json", status)
                    print(f"{len(rows):02d}/30 {row['sample_id']} temperature={temperature} "
                          f"success={row['success']} time={row['wall_time_seconds']:.3f}s "
                          f"error={row['error']}", flush=True)
        expected = {(r["sample_id"], t) for r in samples for t in config.TEMPERATURES}
        observed = {(r["sample_id"], r["temperature"]) for r in rows}
        if len(rows) != 30 or expected != observed:
            raise ValueError("Pilot does not contain exactly the planned 30 sample/temperature pairs")
        status["status"] = "completed" if all(r["success"] for r in rows) else "completed_with_failures"
        status["output_review"] = "Pending manual inspection for explanations, English text and repetition."
        return 0 if status["status"] == "completed" else 1
    except KeyboardInterrupt:
        status["status"] = "interrupted"
        status["errors"].append("Interrupted by user; flushed results are retained")
        return 130
    except Exception as exc:
        status["status"] = "failed"
        status["errors"].append(f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        status["completed_measured_requests"] = len(rows)
        status["timing_summary"] = summarize(rows)
        write_json(run_dir / "summary.json", status)
        print(json.dumps(status, ensure_ascii=False, indent=2))
        print(f"Saved run: {run_dir}")


if __name__ == "__main__":
    sys.exit(main())
