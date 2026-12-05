"""Download raw datasets from the ODRÉ Opendatasoft Explore API v2.1 and cache them as parquet.

Datasets (identifiers checked against the ODRÉ catalogue on 2026-12-05):
- ``eco2mix-national-cons-def``: national eCO2mix, natures "Données définitives" (2012 -> 2025)
  and "Données consolidées" (2026). Consumption in MW every 30 min (quarter-hour rows are empty).
- ``temperature-quotidienne-regionale``: daily tmin / tmoy / tmax per metropolitan region, from 2016.

The full-table ``/exports/parquet`` endpoint is used (no pagination limit, unlike ``/records``).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import requests

from ..config import load_config, path

log = logging.getLogger(__name__)
TIMEOUT = 300


def _export(dataset: str, select: str, where: str | None = None) -> pd.DataFrame:
    cfg = load_config()["data"]
    url = f"{cfg['api_base']}/{dataset}/exports/parquet"
    params = {"select": select}
    if where:
        params["where"] = where
    log.info("GET %s %s", url, params)
    r = requests.get(url, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return pd.read_parquet(io.BytesIO(r.content))


def download_consumption(force: bool = False) -> Path:
    cfg = load_config()["data"]
    out = path("raw_dir") / f"{cfg['consumption_dataset']}.parquet"
    if out.exists() and not force:
        return out
    # Timestamps are UTC; start one day early so the first local (Europe/Paris) day is complete.
    start = (pd.Timestamp(cfg["start"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = _export(
        cfg["consumption_dataset"],
        select="date_heure,nature,consommation",
        where=f"date_heure >= date'{start}' AND consommation IS NOT NULL",
    )
    df.to_parquet(out, index=False)
    return out


def download_temperature(force: bool = False) -> Path:
    cfg = load_config()["data"]
    out = path("raw_dir") / f"{cfg['temperature_dataset']}.parquet"
    if out.exists() and not force:
        return out
    df = _export(cfg["temperature_dataset"], select="date,code_insee_region,region,tmin,tmax,tmoy")
    df.to_parquet(out, index=False)
    return out


def download_all(force: bool = False) -> dict[str, Path]:
    return {"consumption": download_consumption(force), "temperature": download_temperature(force)}
