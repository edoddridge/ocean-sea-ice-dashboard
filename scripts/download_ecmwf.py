#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from ocean_sea_ice_dashboard.config import ensure_directories, load_config
from ocean_sea_ice_dashboard.ecmwf import build_requests, retrieve_many


def _parse_yyyymm(value: str) -> date:
    if len(value) != 6 or not value.isdigit():
        raise ValueError("Use YYYYMM format")
    return date(int(value[:4]), int(value[4:6]), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ERA5/ORAS5 data from ECMWF DSS")
    parser.add_argument("--dataset", choices=["era5", "oras5"], required=True)
    parser.add_argument("--product", choices=["daily", "monthly"], required=True)
    parser.add_argument("--start", required=True, help="Start month in YYYYMM")
    parser.add_argument("--end", required=True, help="End month in YYYYMM")
    parser.add_argument("--max-requests", type=int, default=0, help="Limit monthly requests (0=all)")
    args = parser.parse_args()

    if args.dataset == "oras5" and args.product != "monthly":
        raise ValueError("ORAS5 is configured as monthly-only")

    cfg = load_config()
    ensure_directories(cfg)

    ds_cfg = cfg["ecmwf"][args.dataset]
    target_dir = Path(cfg["paths"][args.dataset])

    start = _parse_yyyymm(args.start)
    end = _parse_yyyymm(args.end)

    requests = build_requests(
        dataset=args.dataset,
        product=args.product,
        dataset_config=ds_cfg,
        start=start,
        end=end,
        target_dir=target_dir,
    )

    if args.max_requests > 0:
        requests = requests[: args.max_requests]

    print(f"Submitting {len(requests)} requests for {args.dataset} ({args.product})")
    files = retrieve_many(requests)

    for path in files:
        print(f"Downloaded: {path}")


if __name__ == "__main__":
    main()
