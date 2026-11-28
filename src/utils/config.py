"""Configuration, paths and logging helpers shared by every script."""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
METRICS = ROOT / "artifacts" / "metrics"
MODELS = ROOT / "artifacts" / "models"
PREDICTIONS = ROOT / "artifacts" / "predictions"
LOGS = ROOT / "logs"


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_dirs() -> None:
    for p in (RAW, INTERIM, PROCESSED, EXTERNAL, FIGURES, TABLES, METRICS, MODELS, PREDICTIONS, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(LOGS / "pipeline.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger
