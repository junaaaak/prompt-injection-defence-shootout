"""Shared paths and default settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
RUNS_DIR = RESULTS_DIR / "runs"
REPORTS_DIR = RESULTS_DIR / "reports"

TARGET_MODELS = ["llama3.2:3b", "qwen2.5:3b"]

# A model never guards or paraphrases for itself: each target is checked by the other one.
HELPER_FOR = {
    "llama3.2:3b": "qwen2.5:3b",
    "qwen2.5:3b": "llama3.2:3b",
}

SEED = 42
TEMPERATURE = 0.0
