"""Antarctic sea-ice extent / area timeseries plots.

Translated from the following NCL scripts in willrhobbs/Obs-seaice-analysis:
  - NSIDC_totalSIA_tplot.ncl      -> plot_total_sie_timeseries()
  - NSIDC_SIA_cycle_tplot.ncl     -> plot_sie_cycle()
  - NSIDC_totalSIA_anoms_byyear.ncl -> plot_sie_anoms_by_year()
  - SIA_anoms_tplot_bymonth.ncl   -> plot_sie_anoms_by_month()

All functions accept a daily pandas DataFrame (from the NSIDC G02135 CSV processed
by nsidc.load_sie_dataframe) and resample internally to monthly before plotting.
"""

from __future__ import annotations

import calendar
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_MONTHS_SHORT = [calendar.month_abbr[i] for i in range(1, 13)]

#: Default anomaly baseline period (1980-2010) used throughout this module.
CLIM_START = 1980
CLIM_END = 2010

_SIE_COL = "sea_ice_extent_million_km2"


def _monthly_from_daily(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("MS").mean(numeric_only=True)


def _compute_monthly_anomalies(
    monthly: pd.DataFrame,
    col: str = _SIE_COL,
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Return (anomaly Series, clim_mean[12], clim_std[12])."""
    clim_mean = np.zeros(12)
    clim_std = np.zeros(12)
    anoms = monthly[col].copy()
    mask = (monthly.index.year >= clim_start) & (monthly.index.year <= clim_end)

    for m in range(1, 13):
        month_mask = monthly.index.month == m
        clim_vals = monthly.loc[mask & month_mask, col]
        clim_mean[m - 1] = clim_vals.mean()
        clim_std[m - 1] = clim_vals.std()
        anoms.loc[month_mask] = monthly.loc[month_mask, col] - clim_mean[m - 1]

    return anoms, clim_mean, clim_std


def plot_total_sie_timeseries(
    daily_df: pd.DataFrame,
    output_path: str | Path = "plots/timeseries/NSIDC_SIE_monthly_tplot.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
) -> Path:
    """Monthly SIE anomaly timeseries + standardised anomaly panel.

    Fills positive anomalies cyan and negative anomalies orange, with a dashed
    zero line.  Lower panel shows standardised anomalies with ±1.96σ guide lines.

    Translated from NSIDC_totalSIA_tplot.ncl.
    """
    monthly = _monthly_from_daily(daily_df)
    anoms, _, clim_std = _compute_monthly_anomalies(monthly, _SIE_COL, clim_start, clim_end)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    times = monthly.index.to_numpy()

    # -- Raw anomaly panel --------------------------------------------------
    ax = axes[0]
    ax.fill_between(times, anoms.values, where=anoms.values >= 0, color="cyan", alpha=0.65)
    ax.fill_between(times, anoms.values, where=anoms.values < 0, color="orange", alpha=0.65)
    ax.plot(times, anoms.values, color="k", lw=0.8)
    ax.axhline(0, color="k", lw=1.0, ls="--")
    ax.set_ylabel(f"SIE anomaly (million km²)\n({clim_start}–{clim_end} baseline)")
    ax.set_title("Antarctic Sea-Ice Extent – Monthly Anomalies")
    ax.grid(True, alpha=0.3)

    # -- Standardised anomaly panel ----------------------------------------
    std_anoms = anoms.copy()
    for m in range(1, 13):
        mask = std_anoms.index.month == m
        if clim_std[m - 1] > 0:
            std_anoms.loc[mask] = std_anoms.loc[mask] / clim_std[m - 1]

    ax2 = axes[1]
    ax2.fill_between(times, std_anoms.values, where=std_anoms.values >= 0, color="cyan", alpha=0.65)
    ax2.fill_between(times, std_anoms.values, where=std_anoms.values < 0, color="orange", alpha=0.65)
    ax2.plot(times, std_anoms.values, color="k", lw=0.8)
    ax2.axhline(0, color="k", lw=1.0, ls="--")
    ax2.axhline(1.96, color="grey", lw=1.5, ls="--", alpha=0.7)
    ax2.axhline(-1.96, color="grey", lw=1.5, ls="--", alpha=0.7)
    ax2.set_ylabel("Standardised anomaly (σ)")
    ax2.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sie_cycle(
    daily_df: pd.DataFrame,
    years_to_highlight: list[int] | None = None,
    output_path: str | Path = "plots/timeseries/NSIDC_SIE_cycle.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
) -> Path:
    """Seasonal cycle plot with ±2σ grey shading and highlighted recent years.

    Translated from NSIDC_SIA_cycle_tplot.ncl.
    """
    monthly = _monthly_from_daily(daily_df)
    clim_mean = np.zeros(12)
    clim_lo = np.zeros(12)
    clim_hi = np.zeros(12)
    mask = (monthly.index.year >= clim_start) & (monthly.index.year <= clim_end)

    for m in range(1, 13):
        month_mask = monthly.index.month == m
        vals = monthly.loc[mask & month_mask, _SIE_COL]
        clim_mean[m - 1] = vals.mean()
        sd = vals.std()
        clim_lo[m - 1] = clim_mean[m - 1] - 2.0 * sd
        clim_hi[m - 1] = clim_mean[m - 1] + 2.0 * sd

    if years_to_highlight is None:
        latest = monthly.index.year.max()
        years_to_highlight = [latest]

    months_idx = np.arange(12)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(months_idx, clim_lo, clim_hi, color="grey", alpha=0.3, label=f"±2σ ({clim_start}–{clim_end})")
    ax.plot(months_idx, clim_mean, "k-", lw=2.5, label="Climatology")

    highlight_colors = plt.cm.autumn_r(np.linspace(0, 1, len(years_to_highlight)))
    for yr, col_c in zip(years_to_highlight, highlight_colors):
        yr_data = monthly.loc[monthly.index.year == yr, _SIE_COL]
        if not yr_data.empty:
            ax.plot(months_idx[: len(yr_data)], yr_data.values, lw=3.0, color=col_c, label=str(yr))

    ax.set_xticks(months_idx)
    ax.set_xticklabels(_MONTHS_SHORT, rotation=45)
    ax.set_ylabel("SIE (million km²)")
    ax.set_title("Antarctic Sea-Ice Extent – Seasonal Cycle")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sie_anoms_by_year(
    daily_df: pd.DataFrame,
    years_to_highlight: list[int] | None = None,
    output_path: str | Path = "plots/timeseries/NSIDC_SIE_anoms_byyear.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
) -> Path:
    """Annual SIE anomaly lines on a seasonal axis with highlighted years in orange/red.

    Each year is plotted as a separate grey line.  Highlighted years are drawn on top
    in warm colours.

    Translated from NSIDC_totalSIA_anoms_byyear.ncl.
    """
    monthly = _monthly_from_daily(daily_df)
    anoms, _, _ = _compute_monthly_anomalies(monthly, _SIE_COL, clim_start, clim_end)

    all_years = sorted(monthly.index.year.unique())
    if years_to_highlight is None:
        latest = all_years[-1]
        years_to_highlight = [latest - 1, latest]

    highlight_colors = ["orange", "darkorange", "orangered", "red"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for yr in all_years:
        yr_data = anoms.loc[anoms.index.year == yr]
        if not yr_data.empty:
            ax.plot(yr_data.index.month, yr_data.values, color="grey", lw=1.0, alpha=0.4)

    for i, yr in enumerate(years_to_highlight):
        yr_data = anoms.loc[anoms.index.year == yr]
        if not yr_data.empty:
            ax.plot(
                yr_data.index.month,
                yr_data.values,
                lw=3.5,
                color=highlight_colors[i % len(highlight_colors)],
                label=str(yr),
            )

    ax.axhline(0, color="k", lw=1.0, ls="--")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(_MONTHS_SHORT, rotation=45)
    ax.set_ylabel("SIE anomaly (million km²)")
    ax.set_title(f"Antarctic SIE – Annual Anomalies  (baseline {clim_start}–{clim_end})")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sie_anoms_by_month(
    daily_df: pd.DataFrame,
    output_path: str | Path = "plots/timeseries/NSIDC_SIE_anoms_bymonth.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
) -> Path:
    """Monthly SIE anomaly timeseries plotted as 12 individual coloured lines.

    Translated from SIA_anoms_tplot_bymonth.ncl.
    """
    monthly = _monthly_from_daily(daily_df)
    anoms, _, _ = _compute_monthly_anomalies(monthly, _SIE_COL, clim_start, clim_end)

    cmap = plt.cm.tab20(np.linspace(0, 1, 12))

    fig, ax = plt.subplots(figsize=(14, 6))
    for m in range(1, 13):
        mask = anoms.index.month == m
        yr_data = anoms.loc[mask]
        ax.plot(yr_data.index.year, yr_data.values, color=cmap[m - 1], lw=1.8, label=_MONTHS_SHORT[m - 1])

    ax.axhline(0, color="k", lw=1.0, ls="--")
    ax.set_xlabel("Year")
    ax.set_ylabel("SIE anomaly (million km²)")
    ax.set_title(
        f"Antarctic SIE – Anomaly by Month  ({clim_start}–{clim_end} climatology)"
    )
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
