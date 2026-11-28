"""Automated downloads. Every download is cached and logged with its URL + timestamp.

NOT automated (manual drop-in, see README):
  * DGCA monthly PDFs  -> data/raw/dgca_pdfs/
  * dataful.in datasets (login required) -> data/raw/manual/
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from ..utils.config import RAW, EXTERNAL, INTERIM, get_logger, load_config

log = get_logger(__name__)
PROVENANCE = RAW / "provenance.jsonl"


def _record(name: str, url: str, path: Path, note: str = "") -> None:
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    with open(PROVENANCE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"name": name, "url": url, "path": str(path),
                             "downloaded_utc": datetime.now(timezone.utc).isoformat(), "note": note}) + "\n")


def download_file(url: str, dest: Path, force: bool = False, timeout: int = 120) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        log.info("cached: %s", dest)
        return dest
    log.info("downloading %s", url)
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    _record(dest.name, url, dest)
    return dest


def download_airport_reference(cfg: dict) -> Path:
    """OurAirports (public domain) - airport names, IATA/ICAO, coordinates, ISO region."""
    return download_file(cfg["sources"]["ourairports_url"], RAW / "ourairports" / "airports.csv")


def download_schedule_dataset(cfg: dict) -> Path:
    """Hugging Face schedule dataset (schedules only - NOT actual performance)."""
    from huggingface_hub import snapshot_download  # lazy import

    dest = RAW / "hf_schedule"
    if dest.exists() and any(dest.rglob("*")):
        log.info("cached: %s", dest)
        return dest
    path = snapshot_download(repo_id=cfg["sources"]["hf_schedule_repo"], repo_type="dataset", local_dir=str(dest))
    _record("hf_schedule", f"https://huggingface.co/datasets/{cfg['sources']['hf_schedule_repo']}", Path(path))
    return Path(path)


def download_weather(cfg: dict, airports: pd.DataFrame) -> Path:
    """Daily Open-Meteo archive data per airport; one cached CSV per airport.

    `airports` needs columns iata_code, latitude_deg, longitude_deg.
    Airports that fail are listed in data/raw/open_meteo/failed.csv (missing coverage is documented, not hidden).
    Uses small batches + retry backoff on HTTP 429 to stay within free-tier rate limits.
    """
    wcfg = cfg["weather"]
    out_dir = RAW / "open_meteo"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    todo = airports.dropna(subset=["iata_code", "latitude_deg", "longitude_deg"]).drop_duplicates("iata_code")
    if wcfg.get("max_airports"):
        todo = todo.head(int(wcfg["max_airports"]))
    pending = [row for _, row in todo.iterrows() if not (out_dir / f"{row['iata_code']}.csv").exists()]
    batch_size = int(wcfg.get("batch_size", 10))
    pause = max(float(wcfg.get("pause_seconds", 1.5)), 1.0)
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        params = {
            "latitude": ",".join(f"{r['latitude_deg']:.4f}" for r in chunk),
            "longitude": ",".join(f"{r['longitude_deg']:.4f}" for r in chunk),
            "start_date": wcfg["start_date"],
            "end_date": wcfg["end_date"],
            "daily": ",".join(wcfg["daily_vars"]),
            "timezone": "Asia/Kolkata",
        }
        payload = None
        last_exc = None
        for attempt in range(4):
            try:
                r = requests.get(cfg["sources"]["open_meteo_archive_url"], params=params, timeout=120)
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", 15 * (attempt + 1)))
                    log.warning("Open-Meteo 429 rate limit; sleeping %ds", wait)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                payload = r.json()
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(5 * (attempt + 1))
        if payload is None:
            for r_row in chunk:
                log.warning("weather failed for %s: %s", r_row["iata_code"], last_exc)
                failed.append({"iata_code": r_row["iata_code"], "error": str(last_exc)[:200]})
            continue
        items = payload if isinstance(payload, list) else [payload]
        for r_row, item in zip(chunk, items):
            daily = item.get("daily") if isinstance(item, dict) else None
            if not daily:
                failed.append({"iata_code": r_row["iata_code"], "error": "no 'daily' block in response"})
            else:
                pd.DataFrame(daily).to_csv(out_dir / f"{r_row['iata_code']}.csv", index=False)
        time.sleep(pause)
    if failed:
        pd.DataFrame(failed).to_csv(out_dir / "failed.csv", index=False)
    elif (out_dir / "failed.csv").exists():
        (out_dir / "failed.csv").unlink()
    _record("open_meteo", cfg["sources"]["open_meteo_archive_url"], out_dir, f"{len(failed)} airports failed")
    return out_dir


def run_all() -> None:
    cfg = load_config()
    ref = download_airport_reference(cfg)
    airports = pd.read_csv(ref)
    airports = airports[(airports["iso_country"] == "IN") & airports["iata_code"].notna()]
    download_schedule_dataset(cfg)
    download_weather(cfg, airports)
    log.info("Automated downloads finished. Now place DGCA PDFs / dataful files as described in README.")
