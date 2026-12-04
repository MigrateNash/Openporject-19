"""Shared paths and constants for the Python code-search project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "python"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

HF_ENDPOINT = "https://hf-mirror.com"
DATASET_ID = "code-search-net/code_search_net"
SPLIT_FILES = {
    "validation": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
    "train": "train-00000-of-00001.parquet",
}
