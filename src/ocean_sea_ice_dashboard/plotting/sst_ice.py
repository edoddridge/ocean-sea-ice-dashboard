"""Dual-axis SST anomaly + sea-ice extent anomaly timeseries.

Translated from the following NCL script in willrhobbs/Obs-seaice-analysis:
  - SST_ice_timeseries.ncl  -> plot_sst_ice_timeseries()

The SST data is expected as a pandas DataFrame with a DatetimeIndex and a column
named 'sst' (°C, already area-weighted over the desired domain).  The SIE data
is the NSIDC G02135 daily timeseries loaded by nsidc.load_sie_dataframe.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLIM_START = 1980
CLIM_END = 2010


def _monthly_anomalies(
    monthly: pd.Series,
    clim_start: int,
    clim_end: int,
) -> pd.Series:
    """Compute calendar-month anomalies relative to the baseline period."""
    anoms = monthly.copy()
    mask = (monthly.index.year >= clim_start) & (monthly.index.year <= clim_end)
    for m in range(1, 13):
        month_mask = monthly.index.month == m
        mean_val = monthly.loc[mask & month_mask].mean()
        anoms.loc[month_mask] = monthly.loc[month_mask] - mean_val
    return anoms


def plot_sst_ice_timeseries(
    sst_df: pd.DataFrame,
    sie_df: pd.DataFrame,
    output_path: str | Path = "plots/timeseries/SST_SIE_timeseries.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
    sst_ylim: float = 1.2,
    sie_ylim: float = 3.5,
) -> Path:
    """Dual-axis SST anomaly (colour-filled) and SIE anomaly (black line) timeseries.

    Positive SST anomalies are filled red/orange; negative are blue.  The SIE
    axis is inverted so that negative sea-ice anomalies (less ice) align visually
    with positive SST anomalies (warmer ocean), following the NCL original.

    Translated from SST_ice_timeseries.ncl.

    Parameters
    ----------
    sst_df:
        DataFrame with DatetimeIndex and a column whose name contains 'sst'
        (°C, area-weighted monthly Southern Ocean mean).
    sie_df:
        Daily or monthly SIE DataFrame from nsidc.load_sie_dataframe.
    """
    # Resample both to monthly means.
    sst_monthly = sst_df.resample("MS").mean(numeric_only=True)
    sie_monthly = sie_df.resample("MS").mean(numeric_only=True)

    # Find the SST column name.
    sst_col = next((c for c in sst_monthly.columns if "sst" in c.lower()), sst_monthly.columns[0])
    sie_col = "sea_ice_extent_million_km2"

    sst_anoms = _monthly_anomalies(sst_monthly[sst_col], clim_start, clim_end)
    sie_anoms = _monthly_anomalies(sie_monthly[sie_col], clim_start, clim_end)

    # Align on common time axis.
    common = sst_anoms.index.intersection(sie_anoms.index)
    sst_anoms = sst_anoms.loc[common]
    sie_anoms = sie_anoms.loc[common]
    times = sst_anoms.index.to_numpy()

    fig, ax1 = plt.subplots(figsize=(14, 5))

    # SST anomaly – filled.
    ax1.fill_between(times, sst_anoms.values, where=sst_anoms.values >= 0, color="orangered", alpha=0.65)
    ax1.fill_between(times, sst_anoms.values, where=sst_anoms.values < 0, color="deepskyblue", alpha=0.65)
    ax1.plot(times, sst_anoms.values, color="k", lw=1.0)
    ax1.axhline(0, color="k", lw=0.8, ls="--")
    ax1.set_ylim(-sst_ylim, sst_ylim)
    ax1.set_ylabel("SST anomaly (°C)")
    ax1.set_title(f"Southern Ocean SST and SIE Anomalies  (baseline {clim_start}–{clim_end})")
    ax1.grid(True, alpha=0.3)

    # SIE anomaly – right axis, inverted so -SIE aligns with +SST.
    ax2 = ax1.twinx()
    ax2.plot(times, sie_anoms.values, color="black", lw=2.5)
    ax2.set_ylim(sie_ylim, -sie_ylim)  # inverted
    ax2.set_ylabel("SIE anomaly (million km²)")

    fig.autofmt_xdate()
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
