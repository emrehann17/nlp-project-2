"""Independent local Ollama requests with explicit failure records."""

import math
import time

import requests

from src import config

DURATION_FIELDS = (
    "total_duration", "load_duration", "prompt_eval_duration", "eval_duration",
)
COUNT_FIELDS = ("prompt_eval_count", "eval_count")


def request_payload(source, temperature, *, seed=config.SEED):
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
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": source},
        ],
        "options": {**config.GENERATION_OPTIONS, "temperature": temperature, "seed": seed},
        "think": config.THINK, "stream": config.STREAM, "keep_alive": config.KEEP_ALIVE,
    }


def translate(source, temperature, *, seed=config.SEED):
    """Return unmodified output, diagnostics, and the raw response; never retry."""
    return translate_payload(request_payload(source, temperature, seed=seed))


def translate_payload(payload):
    """Send an explicit payload, allowing controlled prompt ablations."""
    result = {
        "translation": None, "temperature": payload["options"]["temperature"],
        "seed": payload["options"]["seed"],
        "success": False, "error": None, "wall_time_seconds": None,
        **{name + "_ns": None for name in DURATION_FIELDS},
        **{name: None for name in COUNT_FIELDS},
        "done_reason": None, "tokens_per_second": None,
        "raw_response": None, "raw_response_text": None, "http_status": None,
    }
    started = time.perf_counter()
    try:
        response = requests.post(
            config.API_BASE_URL + "/api/chat", json=payload, timeout=config.REQUEST_TIMEOUT,
        )
        result["http_status"] = response.status_code
        result["raw_response_text"] = response.text
        try:
            body = response.json()
            result["raw_response"] = body
        except ValueError:
            body = None
        response.raise_for_status()
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object from /api/chat")
        # Preserve supplied telemetry even if the response later fails validation.
        for name in DURATION_FIELDS:
            result[name + "_ns"] = body.get(name)
        for name in COUNT_FIELDS:
            result[name] = body.get(name)
        result["done_reason"] = body.get("done_reason")
        message = body.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            result["translation"] = message["content"]
        if body.get("error"):
            raise ValueError(f"API error: {body['error']}")
        if body.get("done") is not True:
            raise ValueError("API response is not complete (done is not true)")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError("Missing or invalid assistant message")
        for name in (*DURATION_FIELDS, *COUNT_FIELDS):
            value = body.get(name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Missing or invalid telemetry field: {name}")
        if body["eval_duration"] > 0:
            result["tokens_per_second"] = body["eval_count"] / (body["eval_duration"] / 1e9)
        reason = body.get("done_reason")
        if reason == "length":
            result["error"] = "token_limit: generation ended with done_reason=length"
        elif reason != "stop":
            result["error"] = f"invalid_response: unexpected done_reason={reason!r}"
        elif body["eval_count"] >= config.GENERATION_OPTIONS["num_predict"]:
            result["error"] = "token_limit_suspected: eval_count reached num_predict despite done_reason=stop"
        elif result["translation"] is None or not result["translation"].strip():
            result["error"] = "empty_output: no non-whitespace translation"
        else:
            result["success"] = True
    except requests.Timeout as exc:
        result["error"] = f"timeout: {exc}"
    except requests.ConnectionError as exc:
        result["error"] = f"connection_error: {exc}"
    except requests.HTTPError as exc:
        result["error"] = f"http_error: {exc}"
    except requests.RequestException as exc:
        result["error"] = f"request_error: {exc}"
    except (ValueError, TypeError) as exc:
        result["error"] = f"invalid_response: {exc}"
    finally:
        result["wall_time_seconds"] = time.perf_counter() - started
    return result


def inspect_server():
    """Record server/model evidence without loading or downloading a model."""
    evidence = {"responses": {}, "errors": [], "warnings": []}
    for endpoint, payload in (
        ("version", None), ("tags", None), ("show", {"model": config.MODEL}), ("ps", None),
    ):
        response = None
        try:
            url = f"{config.API_BASE_URL}/api/{endpoint}"
            if payload is None:
                response = requests.get(url, timeout=(10, 30))
            else:
                response = requests.post(url, json=payload, timeout=(10, 30))
            evidence["responses"][endpoint] = {
                "http_status": response.status_code, "raw_response_text": response.text,
            }
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object")
            evidence["responses"][endpoint]["body"] = body
        except (requests.RequestException, ValueError) as exc:
            evidence["errors"].append(f"/api/{endpoint}: {type(exc).__name__}: {exc}")
    bodies = {name: value.get("body", {}) for name, value in evidence["responses"].items()}
    version = bodies.get("version", {}).get("version")
    if version and version != config.DECLARED_OLLAMA_VERSION:
        evidence["warnings"].append(
            f"Declared Ollama version {config.DECLARED_OLLAMA_VERSION}; observed {version}"
        )
    models = bodies.get("tags", {}).get("models", [])
    if not isinstance(models, list):
        models = []
    model = next((m for m in models if isinstance(m, dict) and
                  config.MODEL in (m.get("name"), m.get("model"))), None)
    if model is None:
        evidence["errors"].append("The required model could not be verified in /api/tags")
    else:
        digest = model.get("digest")
        if not isinstance(digest, str) or not digest.removeprefix("sha256:").startswith(config.EXPECTED_MODEL_ID):
            evidence["errors"].append(f"Model ID mismatch: {digest}")
        details = model.get("details") or {}
        if details.get("quantization_level") != config.EXPECTED_QUANTIZATION:
            evidence["errors"].append(f"Quantization mismatch: {details.get('quantization_level')}")
    evidence["default_options"] = {
        "model_parameters_observed": bodies.get("show", {}).get("parameters"),
        "effective_server_defaults_verified": False,
        "unverified_options": config.UNVERIFIED_DEFAULT_OPTIONS,
        "note": "Do not infer effective server defaults from current online documentation. "
                "Model parameters, templates and server version are preserved above when accessible.",
        "documentation": config.DEFAULTS_DOCUMENTATION,
    }
    return evidence
