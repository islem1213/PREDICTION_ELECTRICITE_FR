"""Download the raw ODRÉ datasets (cached) and build the daily / monthly tables.

Usage: uv run python scripts/download_data.py [--force]
"""

from __future__ import annotations

import argparse
import logging

from elecfr.data.build import build_all
from elecfr.data.odre import download_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for k, p in download_all(force=args.force).items():
        print(f"raw {k}: {p}")
    tables = build_all()
    d, m = tables["daily"], tables["monthly"]
    print(
        f"daily   : {d.index.min():%Y-%m-%d} -> {d.index.max():%Y-%m-%d}, {len(d)} days, "
        f"{d['load_mw'].isna().sum()} missing load, "
        f"temperature from {d['temp'].first_valid_index():%Y-%m-%d} "
        f"({d['temp_imputed'].sum()} days interpolated)"
    )
    print(f"monthly : {m.index.min():%Y-%m} -> {m.index.max():%Y-%m}, {m['energy_gwh'].notna().sum()} months")


if __name__ == "__main__":
    main()
