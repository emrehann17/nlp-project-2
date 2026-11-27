"""Shared experiment settings; no model or package installation is performed."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PILOT_DIR = ROOT_DIR / "results" / "pilot"
CACHE_DIR = ROOT_DIR / ".cache" / "huggingface"
# Keep download/cache writes inside the project, including in restricted sessions.
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")
os.environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "datasets")

DATASET_NAME = "Helsinki-NLP/opus-100"
DATASET_CONFIG = "en-tr"
SEED = 42
DEV_SIZE = 20
TEST_SIZE = 150
CSV_FIELDS = ["sample_id", "dataset_index", "source", "reference"]

API_BASE_URL = "http://localhost:11434"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
EXPECTED_MODEL_ID = "0edcdef34593"
EXPECTED_QUANTIZATION = "Q4_K_M"
DECLARED_MODEL_LICENSE = "Apache 2.0"
DECLARED_OLLAMA_VERSION = "0.40.2"
TEMPERATURES = (0.1, 0.7, 1.2)
GENERATION_OPTIONS = {
    "seed": SEED,
    "num_ctx": 1024,
    "num_predict": 128,
    "top_k": 20,
    "top_p": 0.8,
    "repeat_penalty": 1.1,
}
THINK = False
STREAM = False
# Ten minutes after each request keeps the model available across the pilot.
KEEP_ALIVE = "10m"
REQUEST_TIMEOUT = (10, 300)  # Connection and socket-read timeouts, in seconds.
SYSTEM_PROMPT = (
    "You are a professional English-to-Turkish translator. "
    "Preserve the meaning of the source text. Output only the Turkish translation."
)
WARMUP_SOURCE = "The meeting will begin in five minutes."
PILOT_SIZE = 10

# These are not asserted to be the installed server's effective defaults.
# /api/show exposes model parameters, not every effective server/runner default.
# Capture its complete response and /api/version for each pilot run.
UNVERIFIED_DEFAULT_OPTIONS = [
    "min_p", "typical_p", "repeat_last_n", "presence_penalty",
    "frequency_penalty", "mirostat", "mirostat_tau", "mirostat_eta", "stop",
    "num_thread", "num_gpu", "num_batch",
]
DEFAULTS_DOCUMENTATION = "https://docs.ollama.com/modelfile"
