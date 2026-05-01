#!/usr/bin/env python3
"""Run all available diagnostic plots against processed data.

Usage
-----
    python scripts/plot_diagnostics.py [--year YYYY] [--months M [M ...]]

If --year is omitted, the previous calendar month's year is used.
If --months is omitted, the default seasonal window is March–July.

Plots are written to plots/maps/ and plots/timeseries/.

NSIDC SIE timeseries plots are produced whenever data/processed/nsidc_sie_daily.csv
is present.  ERA5 flux and SIC map plots require data in data/era5/ and data/nsidc/
respectively.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from ocean_sea_ice_dashboard.config import load_config


def _prev_month() -> date:
    today = date.today()
    if today.month == 1:
        return date(today.year - 1, 12, 1)
    return date(today.year, today.month - 1, 1)


def _run_sie_plots(cfg: dict, year: int) -> None:
    from ocean_sea_ice_dashboard.plotting import sia_timeseries

    clim_start = cfg["climatology"]["baseline_start"]
    clim_end = cfg["climatology"]["baseline_end"]
    daily_csv = Path(cfg["paths"]["processed"]) / "nsidc_sie_daily.csv"

    if not daily_csv.exists():
        print("[SKIP] NSIDC daily CSV not found – run scripts/download_nsidc_sie.py first.")
        return

    import pandas as pd

    df = pd.read_csv(daily_csv, parse_dates=["date"]).set_index("date").sort_index()

    latest = df.index.year.max()
    highlight_years = sorted({latest - 1, latest, year})

    for fn, kwargs in [
        (
            sia_timeseries.plot_total_sie_timeseries,
            {"clim_start": clim_start, "clim_end": clim_end},
        ),
        (
            sia_timeseries.plot_sie_cycle,
            {"years_to_highlight": highlight_years, "clim_start": clim_start, "clim_end": clim_end},
        ),
        (
            sia_timeseries.plot_sie_anoms_by_year,
            {"years_to_highlight": highlight_years, "clim_start": clim_start, "clim_end": clim_end},
        ),
        (
            sia_timeseries.plot_sie_anoms_by_month,
            {"clim_start": clim_start, "clim_end": clim_end},
        ),
    ]:
        out = fn(df, **kwargs)  # type: ignore[operator]
        print(f"[OK]   {out}")


def _run_era5_maps(cfg: dict, year: int, season_months: list[int]) -> None:
    from ocean_sea_ice_dashboard.plotting import era5_maps

    era5_dir = Path(cfg["paths"]["era5"])
    clim_start = cfg["climatology"]["baseline_start"]
    clim_end = cfg["climatology"]["baseline_end"]

    nc_files = sorted(era5_dir.glob("era5_monthly_*.nc"))
    if not nc_files:
        print("[SKIP] No ERA5 monthly NetCDF files found – run scripts/download_ecmwf.py first.")
        return

    import xarray as xr

    ds = xr.open_mfdataset(nc_files, combine="by_coords")
    out = era5_maps.plot_era5_flux_maps(
        ds, year=year, season_months=season_months,
        clim_start=clim_start, clim_end=clim_end,
    )
    print(f"[OK]   {out}")
    ds.close()


def _run_sic_maps(cfg: dict) -> None:
    from ocean_sea_ice_dashboard.plotting import sic_maps

    nsidc_dir = Path(cfg["paths"]["nsidc"])
    clim_start = cfg["climatology"]["baseline_start"]
    clim_end = cfg["climatology"]["baseline_end"]

    nc_files = sorted(nsidc_dir.glob("*.nc"))
    if not nc_files:
        print("[SKIP] No NSIDC NetCDF files found in data/nsidc/.")
        return

    import xarray as xr

    ds = xr.open_mfdataset(nc_files, combine="nested", concat_dim="time")
    out = sic_maps.plot_sic_climatology(ds, clim_start=clim_start, clim_end=clim_end)
    print(f"[OK]   {out}")
    ds.close()


def main() -> None:
    prev = _prev_month()

    parser = argparse.ArgumentParser(
        description="Generate all diagnostic plots from available processed data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--year", type=int, default=prev.year, help="Target year for map plots")
    parser.add_argument(
        "--months", type=int, nargs="+", default=[3, 4, 5, 6, 7],
        help="Calendar months to average for ERA5 season map (e.g. 3 4 5 for MAM)",
    )
    args = parser.parse_args()

    cfg = load_config()

    print("=== SIE timeseries plots ===")
    _run_sie_plots(cfg, year=args.year)

    print("\n=== ERA5 surface flux maps ===")
    _run_era5_maps(cfg, year=args.year, season_months=args.months)

    print("\n=== SIC climatology maps ===")
    _run_sic_maps(cfg)


if __name__ == "__main__":
    main()
