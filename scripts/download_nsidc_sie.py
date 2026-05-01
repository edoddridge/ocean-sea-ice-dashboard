#!/usr/bin/env python3
from __future__ import annotations

from ocean_sea_ice_dashboard.config import ensure_directories, load_config
from ocean_sea_ice_dashboard.nsidc import (
    download_sie_csv,
    load_sie_dataframe,
    write_processed_sie,
)


def main() -> None:
    cfg = load_config()
    ensure_directories(cfg)

    nsidc_cfg = cfg["nsidc"]["sea_ice_extent"]
    paths = cfg["paths"]

    csv_path = download_sie_csv(
        url=nsidc_cfg["url"],
        filename=nsidc_cfg["filename"],
        target_dir=paths["nsidc"],
    )
    df = load_sie_dataframe(csv_path)
    out_file = write_processed_sie(df, paths["processed"])

    print(f"Downloaded NSIDC sea-ice extent: {csv_path}")
    print(f"Wrote processed daily timeseries: {out_file}")


if __name__ == "__main__":
    main()
