#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

from ocean_sea_ice_dashboard.config import ensure_directories, load_config
from ocean_sea_ice_dashboard.nsidc import (
    download_sic_netcdf_file,
    list_remote_netcdf_files,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download NSIDC gridded sea-ice concentration NetCDF (G02202)."
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override source URL. If omitted, uses nsidc.sic_cdr.base_url from config.",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Download only the latest matching NetCDF file (default behaviour).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all matching NetCDF files from the remote listing.",
    )
    parser.add_argument(
        "--match",
        default=None,
        help="Optional regex to filter remote NetCDF filenames before download.",
    )
    args = parser.parse_args()

    if args.latest and args.all:
        raise ValueError("Use either --latest or --all, not both")

    cfg = load_config()
    ensure_directories(cfg)

    sic_cfg = cfg["nsidc"]["sic_cdr"]
    source_url = args.url or sic_cfg["base_url"]
    target_dir = Path(cfg["paths"]["nsidc"])

    candidates = list_remote_netcdf_files(source_url)
    if args.match:
        pattern = re.compile(args.match)
        candidates = [u for u in candidates if pattern.search(Path(u).name)]

    if not candidates:
        raise RuntimeError(f"No NetCDF files found at {source_url}")

    if args.all:
        to_download = candidates
    else:
        to_download = [candidates[-1]]

    print(f"Found {len(candidates)} NetCDF files at {source_url}")
    print(f"Downloading {len(to_download)} file(s) to {target_dir}")

    for url in to_download:
        out = download_sic_netcdf_file(url, target_dir)
        print(f"Downloaded: {out}")


if __name__ == "__main__":
    main()
