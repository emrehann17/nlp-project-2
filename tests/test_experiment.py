"""Offline main-experiment tests; all generated fixtures stay in temporary directories."""

import contextlib
import copy
import csv
import io
import itertools
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src import config
from src import run_experiment as runner
from src.evaluate_metrics import evaluate, evaluation_hypothesis, validate_records
from src.metrics import metric_settings
from src.ollama_client import request_payload
from src.prepare_dataset import sha256_file

PILOT = config.PILOT_DIR / "20261126T112108_715958Z"


def server_evidence():
    """Provide explicit mock evidence, never an observed server result."""
    return {"errors": [], "warnings": [], "responses": {
        "version": {"body": {"version": "offline-fixture"}},
        "tags": {"body": {"models": [{"name": config.MODEL,
            "digest": config.EXPECTED_MODEL_ID + "0" * 52,
            "details": {"quantization_level": "Q4_K_M"}}]}},
        "show": {"body": {"license": "offline fixture"}},
    }}


def translation_fixture(source, temperature):
    body = {"message": {"role": "assistant", "content": "Yalnızca test çıktısı."},
            "done": True, "done_reason": "stop", "total_duration": 1000000000,
            "load_duration": 1000000, "prompt_eval_count": 10, "prompt_eval_duration": 100000000,
            "eval_count": 9, "eval_duration": 900000000}
    return {"translation": body["message"]["content"], "temperature": temperature, "seed": 42,
            "success": True, "error": None, "wall_time_seconds": 1.0,
            "total_duration_ns": body["total_duration"], "load_duration_ns": body["load_duration"],
            "prompt_eval_count": 10, "prompt_eval_duration_ns": body["prompt_eval_duration"],
            "eval_count": 9, "eval_duration_ns": body["eval_duration"], "done_reason": "stop",
            "tokens_per_second": 10.0, "raw_response": body,
            "raw_response_text": json.dumps(body), "http_status": 200}


class MainExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = runner.load_main_samples()
        protected = [p for root in (config.DATA_DIR, config.PILOT_DIR) for p in root.rglob("*") if p.is_file()]
        cls.original = {p: sha256_file(p) for p in protected}

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.original.items():
            if sha256_file(path) != expected:
                raise AssertionError(f"Protected data/pilot file modified: {path}")

    def setUp(self):
        self.network_guard = patch("requests.sessions.Session.request", side_effect=AssertionError("Offline test attempted HTTP"))
        self.network_guard.start()
        self.addCleanup(self.network_guard.stop)

    def run_fixture(self, directory, translator=translation_fixture, evidence=None):
        with patch.object(runner, "inspect_server", return_value=evidence or server_evidence()), \
             patch.object(runner, "translate", side_effect=translator) as mock_translate, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run_dir, status = runner.run_experiment(directory)
        return run_dir, status, mock_translate

    def records(self):
        by_id = {sample["sample_id"]: sample for sample in self.samples}
        return [{**by_id[item["sample_id"]], **translation_fixture("fixture", item["temperature"]),
                 "execution_index": item["execution_index"]}
                for item in runner.build_execution_order(self.samples)["requests"]]

    def test_plan_has_450_unique_pairs(self):
        plan = runner.build_execution_order(self.samples)
        self.assertEqual(len(plan["requests"]), 450)
        self.assertEqual(len({(r["sample_id"], r["temperature"]) for r in plan["requests"]}), 450)
        self.assertEqual([r["execution_index"] for r in plan["requests"]], list(range(1, 451)))

    def test_six_permutations_are_balanced(self):
        requests = runner.build_execution_order(self.samples)["requests"]
        counts = Counter(tuple(r["temperature"] for r in requests[i:i+3]) for i in range(0, 450, 3))
        self.assertEqual(counts, {p: 25 for p in itertools.permutations(config.TEMPERATURES)})
        positions = Counter((r["temperature"], r["position_within_sample"]) for r in requests)
        self.assertEqual(set(positions.values()), {50})

    def test_order_is_deterministic_and_seed_separate(self):
        a = runner.build_execution_order(self.samples)
        self.assertEqual(a, runner.build_execution_order(self.samples))
        self.assertNotEqual(a["order_seed"], a["generation_seed"])
        self.assertNotEqual(a["requests"], runner.build_execution_order(self.samples, 44)["requests"])
        self.assertEqual(a["generation_seed"], 42)

    def test_frozen_requests_and_no_references(self):
        runner.validate_frozen_config()
        for temperature in config.TEMPERATURES:
            payload = request_payload(self.samples[0]["source"], temperature)
            self.assertEqual(payload["options"], {**config.GENERATION_OPTIONS, "temperature": temperature})
            self.assertEqual(payload["messages"], [{"role": "system", "content": config.SYSTEM_PROMPT},
                                                    {"role": "user", "content": self.samples[0]["source"]}])
            self.assertEqual(payload["keep_alive"], "10m")
            self.assertIs(payload["think"], False)
            self.assertIs(payload["stream"], False)

    def test_changed_generation_parameter_rejected(self):
        with patch.dict(config.GENERATION_OPTIONS, {"top_k": 30}):
            with self.assertRaisesRegex(ValueError, "Frozen"):
                runner.validate_frozen_config()

    def test_pinned_dataset_hash_rejected(self):
        with patch.object(runner, "sha256_file", return_value="incorrect"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                runner.load_main_samples()

    def test_missing_main_record(self):
        with self.assertRaisesRegex(ValueError, "Missing sample_id"):
            validate_records(self.records()[:-1], self.samples, sample_count=150)

    def test_duplicate_main_record(self):
        rows = self.records()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_records(rows[:-1] + [rows[0]], self.samples, sample_count=150)

    def test_wrong_main_reference(self):
        rows = self.records()
        rows[2]["reference"] = "Wrong reference fixture"
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            validate_records(rows, self.samples, sample_count=150)

    def test_preflight_blocks_all_inference(self):
        evidence = server_evidence()
        evidence["errors"] = ["Operation not permitted (fixture)"]
        with tempfile.TemporaryDirectory() as directory:
            run_dir, status, translator = self.run_fixture(directory, evidence=evidence)
            translator.assert_not_called()
            self.assertEqual(status["status"], "blocked_before_warmup")
            self.assertEqual(status["completed_measured_requests"], 0)
            self.assertEqual((run_dir / "translations.jsonl").read_text(), "")
            self.assertEqual(len(json.loads((run_dir / "execution_order.json").read_text())["requests"]), 450)

    def test_warmup_failure_and_unique_directories(self):
        failed = translation_fixture("fixture", 0.1)
        failed.update(success=False, error="fixture timeout")
        with tempfile.TemporaryDirectory() as directory:
            first, status, translator = self.run_fixture(directory, lambda *args: failed)
            second, _, _ = self.run_fixture(directory, lambda *args: failed)
            self.assertNotEqual(first, second)
            self.assertEqual(status["status"], "blocked_at_warmup")
            self.assertEqual(translator.call_count, 1)
            self.assertEqual(status["completed_measured_requests"], 0)
            self.assertNotIn(config.WARMUP_SOURCE, {r["source"] for r in self.samples})

    def test_interruption_retains_flushed_records(self):
        calls = 0
        def interrupted(source, temperature):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return translation_fixture(source, temperature)
        with tempfile.TemporaryDirectory() as directory:
            run_dir, status, translator = self.run_fixture(directory, interrupted)
            self.assertEqual(translator.call_count, 3)
            self.assertEqual(status["status"], "interrupted")
            self.assertEqual(status["completed_measured_requests"], 1)
            self.assertEqual(status["in_flight_execution_index"], 2)
            self.assertEqual(len((run_dir / "translations.jsonl").read_text().splitlines()), 1)
            self.assertEqual(len((run_dir / "raw_responses.jsonl").read_text().splitlines()), 1)
            with (run_dir / "translations.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)
            with self.assertRaises(ValueError):
                evaluate(run_dir)
            self.assertFalse((run_dir / "evaluation").exists())

    def test_full_mock_run_and_evaluation_with_failure(self):
        calls = []
        def one_failure(source, temperature):
            calls.append((source, temperature))
            result = translation_fixture(source, temperature)
            if len(calls) == 2:
                result.update(success=False, error="token_limit: fixture", done_reason="length", eval_count=128)
                result["raw_response"].update(done_reason="length", eval_count=128)
                result["raw_response_text"] = json.dumps(result["raw_response"])
                result["tokens_per_second"] = 128 / 0.9
            return result
        with tempfile.TemporaryDirectory() as directory:
            run_dir, status, _ = self.run_fixture(directory, one_failure)
            self.assertEqual(status["status"], "completed_with_failures")
            self.assertEqual(status["completed_measured_requests"], 450)
            self.assertEqual(len(calls), 451)
            self.assertEqual(calls[0][0], config.WARMUP_SOURCE)
            result = evaluate(run_dir)
            self.assertEqual(result["invalid_hypothesis_count"], 1)
            self.assertEqual(result["original_inference_failure_count"], 1)
            self.assertEqual(sum(r["sample_count"] for r in result["corpus_metrics"]), 450)
            self.assertEqual(sum(r["token_limit_count"] for r in result["corpus_metrics"]), 1)
            rows = [json.loads(line) for line in (run_dir / "translations.jsonl").read_text().splitlines()]
            self.assertEqual(evaluation_hypothesis(rows[0], 128)[0], "")
            self.assertEqual(rows[0]["translation"], "Yalnızca test çıktısı.")
            self.assertFalse((run_dir / "evaluation" / "pilot_review.md").exists())
            # A complete row set must still be rejected if its persisted status says interrupted.
            summary = json.loads((run_dir / "run_summary.json").read_text())
            summary["status"] = "interrupted"
            (run_dir / "run_summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "not confirmed complete"):
                evaluate(run_dir)

    def test_mean_and_aggregate_rates_differ(self):
        rows = [translation_fixture("fixture", 0.1), translation_fixture("fixture", 0.1)]
        rows[0].update(eval_count=10, eval_duration_ns=1000000000, tokens_per_second=10.0)
        rows[1].update(eval_count=10, eval_duration_ns=2000000000, tokens_per_second=5.0)
        summary = runner.performance_summary(rows)["0.1"]
        self.assertEqual(summary["mean_tokens_per_second"], 7.5)
        self.assertAlmostEqual(summary["aggregate_tokens_per_second"], 20/3)
        self.assertEqual(summary["token_rate_observation_count"], 2)

    def test_pilot_backward_compatibility_and_original_files_unchanged(self):
        expected = json.loads((PILOT / "evaluation/corpus_metrics.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for name in ("run_config.json", "results.csv", "results.jsonl", "raw_responses.jsonl"):
                shutil.copyfile(PILOT / name, target / name)
            self.assertEqual(evaluate(target), expected)
            self.assertEqual(evaluate(target, "pilot"), expected)
            for path, digest in self.original.items():
                self.assertEqual(sha256_file(path), digest)

    def test_metric_signatures_remain_exact(self):
        settings = metric_settings([self.samples[0]["reference"]])
        self.assertEqual(settings["signatures"], {
            "bleu_corpus": "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0",
            "bleu_sentence": "nrefs:1|case:mixed|eff:yes|tok:13a|smooth:exp|version:2.6.0",
            "chrf_corpus": "nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0",
        })


if __name__ == "__main__":
    unittest.main()
