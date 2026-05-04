#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from ocean_sea_ice_dashboard.config import ensure_directories, load_config
from ocean_sea_ice_dashboard.processing import (
    generate_dashboard_placeholder_fields,
    monthly_from_daily_sie,
    precompute_oras5_hovmoller_cache,
)


def main() -> None:
    cfg = load_config()
    ensure_directories(cfg)

    processed_dir = Path(cfg["paths"]["processed"])
    daily_sie = processed_dir / "nsidc_sie_daily.csv"

    if daily_sie.exists():
        monthly = monthly_from_daily_sie(daily_sie, processed_dir)
        print(f"Updated monthly NSIDC timeseries: {monthly}")
    else:
        print("No daily NSIDC timeseries found yet. Run scripts/download_nsidc_sie.py first.")

    placeholder = generate_dashboard_placeholder_fields(processed_dir)
    print(f"Updated dashboard placeholder map table: {placeholder}")

    updated, skipped = precompute_oras5_hovmoller_cache(cfg)
    if updated == 0 and skipped == 0:
        print("No ORAS5 monthly archives found; skipped Hovmoller precompute.")
    else:
        print(f"Hovmoller cache precompute complete: updated={updated}, up-to-date={skipped}")


if __name__ == "__main__":
    main()
