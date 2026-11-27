"""Run the frozen, balanced 150-by-3 local translation experiment."""

import argparse
import csv
import itertools
import json
import math
import os
import platform
import random
import signal
import statistics
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from src import config
from src.ollama_client import inspect_server, request_payload, translate
from src.pilot_test import RESULT_FIELDS, summarize, write_json
from src.prepare_dataset import sha256_file, validate_saved_dataset

ORDER_SEED = 43
EXPECTED_REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
EXPECTED_HASHES = {
    "test_150.csv": "8b6da3b0f95d795eb97456215c74922d1d38c8f86f3e052ffaf6ed426d077725",
    "dev_20.csv": "e21715efd596da0667068f253e76c0474621a62e5decce0544416474cca2c0e7",
}
MAIN_FIELDS = ["sample_id", "dataset_index", *RESULT_FIELDS[1:6], "execution_index", *RESULT_FIELDS[6:]]


def validate_frozen_config():
    """Fail rather than silently run a different scientific configuration."""
    expected_options = {"seed": 42, "num_ctx": 1024, "num_predict": 128,
                        "top_k": 20, "top_p": 0.8, "repeat_penalty": 1.1}
    expected_prompt = ("You are a professional English-to-Turkish translator. "
                       "Preserve the meaning of the source text. Output only the Turkish translation.")
    if (config.GENERATION_OPTIONS != expected_options or config.SEED != 42
            or config.MODEL != "qwen3:4b-instruct-2507-q4_K_M"
            or config.EXPECTED_MODEL_ID != "0edcdef34593"
            or config.EXPECTED_QUANTIZATION != "Q4_K_M"
            or config.API_BASE_URL != "http://localhost:11434"
            or config.SYSTEM_PROMPT != expected_prompt or config.TEMPERATURES != (0.1, 0.7, 1.2)
            or config.THINK is not False or config.STREAM is not False or config.KEEP_ALIVE != "10m"):
        raise ValueError("Frozen generation configuration has changed")


def load_main_samples():
    """Verify pinned hashes, original selection rules, and development/test isolation."""
    for filename, expected in EXPECTED_HASHES.items():
        if sha256_file(config.DATA_DIR / filename) != expected:
            raise ValueError(f"Pinned SHA-256 mismatch: {filename}")
    validate_saved_dataset()
    metadata = json.loads((config.DATA_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    if metadata["revision"] != EXPECTED_REVISION:
        raise ValueError("Dataset revision mismatch")
    with (config.DATA_DIR / "test_150.csv").open(encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle))
    if len(samples) != 150 or len({r["sample_id"] for r in samples}) != 150:
        raise ValueError("Expected exactly 150 unique test samples")
    for sample in samples:
        sample["dataset_index"] = int(sample["dataset_index"])
    if config.WARMUP_SOURCE in {r["source"] for r in samples}:
        raise ValueError("Warm-up source overlaps with the test set")
    return samples


def build_execution_order(samples, order_seed=ORDER_SEED):
    """Shuffle a balanced multiset of six permutations; keep CSV sample order."""
    if len(samples) != 150 or len({r["sample_id"] for r in samples}) != 150:
        raise ValueError("The main design requires 150 unique samples")
    permutations = list(itertools.permutations(config.TEMPERATURES))
    assignments = permutations * 25
    random.Random(order_seed).shuffle(assignments)
    requests = []
    for sample, temperatures in zip(samples, assignments):
        for position, temperature in enumerate(temperatures, 1):
            requests.append({"execution_index": len(requests) + 1, "sample_id": sample["sample_id"],
                             "dataset_index": int(sample["dataset_index"]),
                             "temperature": temperature, "position_within_sample": position})
    return {"order_seed": order_seed, "generation_seed": config.SEED,
            "algorithm": "25 copies of each permutation, shuffled with random.Random(order_seed); CSV sample order",
            "permutation_counts": [{"temperatures": list(p), "count": n}
                                   for p, n in sorted(Counter(assignments).items())],
            "requests": requests}


def performance_summary(rows, expected_count=150, num_predict=128):
    """Report all-attempt timing and observed telemetry, plus successful-only rates."""
    result = {}
    pilot_summary = summarize(rows)
    for temperature in config.TEMPERATURES:
        group = [r for r in rows if r["temperature"] == temperature]
        def values(field):
            return [r[field] for r in group if type(r.get(field)) in (int, float)
                    and math.isfinite(r[field]) and r[field] >= 0]
        def mean(numbers):
            return statistics.mean(numbers) if numbers else None
        wall, tokens, load = values("wall_time_seconds"), values("eval_count"), values("load_duration_ns")
        timed = [r for r in group if type(r.get("eval_count")) is int and r["eval_count"] >= 0
                 and type(r.get("eval_duration_ns")) is int and r["eval_duration_ns"] > 0]
        result[str(temperature)] = {
            **pilot_summary[str(temperature)],
            "expected_sample_count": expected_count, "recorded_sample_count": len(group),
            "inference_success_count": sum(r["success"] for r in group),
            "inference_failure_count": sum(not r["success"] for r in group),
            "token_limit_count": sum(r["done_reason"] == "length" for r in group),
            "token_limit_suspected_count": sum(r["done_reason"] != "length" and
                type(r.get("eval_count")) is int and r["eval_count"] >= num_predict for r in group),
            "mean_wall_time_seconds": mean(wall),
            "median_wall_time_seconds": statistics.median(wall) if wall else None,
            "mean_load_duration_seconds": mean([n / 1e9 for n in load]),
            "mean_eval_count": mean(tokens),
            "mean_tokens_per_second": mean([r["eval_count"] / (r["eval_duration_ns"] / 1e9) for r in timed]),
            "aggregate_tokens_per_second": (sum(r["eval_count"] for r in timed) /
                (sum(r["eval_duration_ns"] for r in timed) / 1e9)) if timed else None,
            "wall_time_observation_count": len(wall), "load_duration_observation_count": len(load),
            "token_count_observation_count": len(tokens), "token_rate_observation_count": len(timed),
        }
    return result


def save_summary(path, status):
    """Replace the status atomically; retain the last intact status after a crash."""
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, status)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


def run_experiment(output_root=None):
    """Create a new run; never resume, retry, or overwrite an earlier run."""
    root = Path(output_root) if output_root is not None else config.ROOT_DIR / "results" / "main"
    run_dir = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    status = {"status": "preflight", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "planned_measured_requests": 450, "completed_measured_requests": 0,
              "warmup_included": False, "in_flight_execution_index": None, "errors": []}
    rows, seen = [], set()
    save_summary(run_dir / "run_summary.json", status)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "libraries": {name: version(name) for name in ("requests", "datasets", "sacrebleu", "nltk", "snowballstemmer")},
                   "ollama_version_observed": None, "model_digest_observed": None,
                   "quantization_observed": None, "license_observed": None,
                   "declared_ollama_version": config.DECLARED_OLLAMA_VERSION,
                   "declared_model_license": config.DECLARED_MODEL_LICENSE}
    write_json(run_dir / "environment.json", environment)
    manifest = {
        "experiment_type": "main", "schema_version": 1, "dataset_split": "test",
        "expected_sample_count": 150, "expected_request_count": 450,
        "generation_seed": config.SEED, "order_seed": ORDER_SEED,
        "api_base_url": config.API_BASE_URL, "model": config.MODEL,
        "expected_model_id": config.EXPECTED_MODEL_ID, "temperatures": config.TEMPERATURES,
        "options": config.GENERATION_OPTIONS, "system_prompt": config.SYSTEM_PROMPT,
        "think": config.THINK, "stream": config.STREAM, "keep_alive": config.KEEP_ALIVE,
        "timeout_seconds": config.REQUEST_TIMEOUT, "sample_ids": [],
        "dataset_revision": EXPECTED_REVISION, "expected_dataset_hashes": EXPECTED_HASHES,
        "warmup_source": config.WARMUP_SOURCE, "retry_policy": "No retry or resume; a new invocation creates a new run",
        "source_code_sha256": {p.name: sha256_file(p) for p in sorted((config.ROOT_DIR / "src").glob("*.py"))},
    }
    write_json(run_dir / "run_config.json", manifest)
    write_json(run_dir / "execution_order.json", {"status": "not_planned", "order_seed": ORDER_SEED, "requests": []})
    try:
        with ExitStack() as stack:
            csv_file = stack.enter_context((run_dir / "translations.csv").open("x", encoding="utf-8", newline=""))
            jsonl_file = stack.enter_context((run_dir / "translations.jsonl").open("x", encoding="utf-8"))
            raw_file = stack.enter_context((run_dir / "raw_responses.jsonl").open("x", encoding="utf-8"))
            writer = csv.DictWriter(csv_file, fieldnames=MAIN_FIELDS, lineterminator="\n")
            writer.writeheader()
            csv_file.flush()
            samples = []
            try:
                validate_frozen_config()
                samples = load_main_samples()
                status["dataset_validation"] = "passed"
                plan = build_execution_order(samples)
                write_json(run_dir / "execution_order.json", plan)
                manifest.update({"sample_ids": [r["sample_id"] for r in samples],
                                 "test_csv_sha256": sha256_file(config.DATA_DIR / "test_150.csv"),
                                 "dev_csv_sha256": sha256_file(config.DATA_DIR / "dev_20.csv"),
                                 "dataset_metadata_sha256": sha256_file(config.DATA_DIR / "dataset_metadata.json"),
                                 "execution_order_sha256": sha256_file(run_dir / "execution_order.json")})
                write_json(run_dir / "run_config.json", manifest)
            except Exception as exc:
                status["dataset_validation"] = "failed"
                status["errors"].append(f"Configuration/dataset: {type(exc).__name__}: {exc}")
            evidence = inspect_server()
            write_json(run_dir / "preflight.json", evidence)
            status["errors"].extend(evidence["errors"])
            bodies = {key: value.get("body", {}) for key, value in evidence["responses"].items()}
            observed_version = bodies.get("version", {}).get("version")
            if not isinstance(observed_version, str) or not observed_version:
                status["errors"].append("The actual Ollama version could not be verified")
            models = bodies.get("tags", {}).get("models", [])
            model = next((m for m in models if config.MODEL in (m.get("name"), m.get("model"))), {})
            environment.update({"ollama_version_observed": observed_version,
                                "model_digest_observed": model.get("digest"),
                                "quantization_observed": model.get("details", {}).get("quantization_level"),
                                "license_observed": bodies.get("show", {}).get("license"),
                                "warnings": evidence["warnings"]})
            write_json(run_dir / "environment.json", environment)
            if status["errors"]:
                status["status"] = "blocked_before_warmup"
                return run_dir, status
            status["status"] = "warmup"
            save_summary(run_dir / "run_summary.json", status)
            warmup = translate(config.WARMUP_SOURCE, config.TEMPERATURES[0])
            write_json(run_dir / "warmup.json", warmup)
            if not warmup["success"]:
                status["errors"].append(f"Warm-up failed: {warmup['error']}")
                status["status"] = "blocked_at_warmup"
                return run_dir, status
            by_id = {r["sample_id"]: r for r in samples}
            status["status"] = "running"
            for item in plan["requests"]:
                key = (item["sample_id"], item["temperature"])
                if key in seen:
                    raise ValueError(f"Duplicate execution pair: {key}")
                seen.add(key)
                sample = by_id[item["sample_id"]]
                status["in_flight_execution_index"] = item["execution_index"]
                save_summary(run_dir / "run_summary.json", status)
                result = translate(sample["source"], item["temperature"])
                row = {**sample, "execution_index": item["execution_index"],
                       **{key: result[key] for key in RESULT_FIELDS[3:]}}
                raw = {"sample_id": item["sample_id"], "temperature": item["temperature"],
                       "execution_index": item["execution_index"],
                       "request": request_payload(sample["source"], item["temperature"]),
                       **{key: result[key] for key in (
                           "raw_response", "raw_response_text", "http_status", "success", "error")}}
                raw_file.write(json.dumps(raw, ensure_ascii=False) + "\n")
                jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.writerow(row)
                for handle in (raw_file, jsonl_file, csv_file):
                    handle.flush()
                    os.fsync(handle.fileno())
                rows.append(row)
                status["completed_measured_requests"] = len(rows)
                status["in_flight_execution_index"] = None
                save_summary(run_dir / "run_summary.json", status)
                print(f"{len(rows):03d}/450 {row['sample_id']} temperature={row['temperature']} "
                      f"success={row['success']} time={row['wall_time_seconds']:.3f}s error={row['error']}", flush=True)
            if len(rows) != 450 or len(seen) != 450:
                raise ValueError("The main experiment is incomplete")
            status["status"] = "completed" if all(r["success"] for r in rows) else "completed_with_failures"
    except KeyboardInterrupt:
        status["status"] = "interrupted"
        status["errors"].append("Interrupted; completed records retained. In-flight request outcome may be unknown; no retry.")
    except Exception as exc:
        status["status"] = "failed"
        status["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        status["completed_measured_requests"] = len(rows)
        status["performance"] = performance_summary(rows)
        status["result_file_sha256"] = {name: sha256_file(run_dir / name) for name in (
            "translations.jsonl", "translations.csv", "raw_responses.jsonl") if (run_dir / name).exists()}
        save_summary(run_dir / "run_summary.json", status)
        print(f"Run status: {status['status']}; saved: {run_dir}", flush=True)
        for error in status["errors"]:
            print(error, file=sys.stderr)
    return run_dir, status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.parse_args(argv)
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    _, status = run_experiment()
    if status["status"] == "interrupted":
        return 130
    return 0 if status["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
