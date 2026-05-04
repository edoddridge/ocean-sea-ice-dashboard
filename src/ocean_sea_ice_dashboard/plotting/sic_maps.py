"""Sea-ice concentration climatology map plots.

Translated from the following NCL script in willrhobbs/Obs-seaice-analysis:
  - NSIDC_sic_clim_map.ncl  -> plot_sic_climatology()

Requires cartopy and matplotlib.  Input data should be from NSIDC G02202 v6
(Sea Ice Concentration CDR), opened as an xarray Dataset.
"""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Sequence

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib import colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

try:
    import cmocean
except Exception:  # pragma: no cover - optional dependency fallback
    cmocean = None

NORTH_BOUNDARY = -40.0
CLIM_START = 1980
CLIM_END = 2010

#: Minimum SIC displayed in maps (5%).
ICE_EDGE_THRESHOLD = 0.05


def _zoom_to_data(ax: plt.Axes, lon2d: np.ndarray, lat2d: np.ndarray, north_lat: float) -> None:
    valid = np.isfinite(lon2d) & np.isfinite(lat2d) & (lat2d <= north_lat)
    if not np.any(valid):
        return

    pts = ax.projection.transform_points(ccrs.PlateCarree(), lon2d[valid], lat2d[valid])
    x = pts[:, 0]
    y = pts[:, 1]
    finite = np.isfinite(x) & np.isfinite(y)
    if not np.any(finite):
        return

    x = x[finite]
    y = y[finite]
    x_lo, x_hi = np.nanpercentile(x, [1, 99])
    y_lo, y_hi = np.nanpercentile(y, [1, 99])
    span = max(float(x_hi - x_lo), float(y_hi - y_lo), 1.0) * 1.03
    x_mid = 0.5 * float(x_hi + x_lo)
    y_mid = 0.5 * float(y_hi + y_lo)
    ax.set_xlim(x_mid - 0.5 * span, x_mid + 0.5 * span)
    ax.set_ylim(y_mid - 0.5 * span, y_mid + 0.5 * span)


def plot_sic_climatology(
    ds: xr.Dataset,
    months: Sequence[int] = (2, 9),
    output_path: str | Path = "plots/maps/NSIDC_sic_climatology_map.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
    north_lat: float = NORTH_BOUNDARY,
) -> Path:
    """Sea-ice concentration climatology maps for the requested months.

    Each requested month is shown as a separate panel with:
    - Dark-blue to white shading for SIC above 5 %
    - White indicating 100 % SIC
    - Polar stereographic projection (South Pole)

    Translated from NSIDC_sic_clim_map.ncl.

    Parameters
    ----------
    ds:
        xarray Dataset with variable ``cdr_seaice_conc_monthly`` or ``sic`` as
        ``(time, ygrid, xgrid)`` (G02202 native polar grid) with 2-D coordinate
        arrays ``latitude`` / ``longitude``, OR as a regular ``(time, lat, lon)``
        grid for regridded data.
    months:
        Calendar months (1-based) to plot (default: February and September).
    """
    # Resolve the SIC variable name across G02202 v4/v6 naming variants.
    for candidate in ("cdr_seaice_conc_monthly", "cdr_seaice_conc", "sic"):
        if candidate in ds:
            sic_var = candidate
            break
    else:
        raise KeyError("Cannot find sea-ice concentration variable in dataset")

    sic = ds[sic_var]

    # Compute climatological means for each requested month.
    clim_panels = []
    for m in months:
        baseline = sic.sel(time=sic.time.dt.month == m)
        baseline = baseline.sel(time=baseline.time.dt.year.isin(range(clim_start, clim_end + 1)))
        clim_panels.append((calendar.month_abbr[m], baseline.mean(dim="time")))

    # Determine coordinate type: 2-D native grid or regular lat/lon.
    has_2d_coords = "latitude" in ds.coords and ds["latitude"].ndim == 2
    if has_2d_coords:
        lat2d = ds["latitude"].values
        lon2d = ds["longitude"].values
    else:
        lon_vals = ds["longitude"].values if "longitude" in ds.coords else ds["lon"].values
        lat_vals = ds["latitude"].values if "latitude" in ds.coords else ds["lat"].values
        lon2d, lat2d = np.meshgrid(lon_vals, lat_vals)

    proj = ccrs.SouthPolarStereo()
    fig, axes = plt.subplots(
        1, len(months),
        figsize=(8.5 * len(months), 10),
        subplot_kw={"projection": proj},
    )
    if len(months) == 1:
        axes = [axes]

    cmap = cmocean.cm.ice if cmocean is not None else plt.cm.Blues_r
    norm = mcolors.Normalize(vmin=ICE_EDGE_THRESHOLD, vmax=1.0)
    for ax, (month_name, clim_data) in zip(axes, clim_panels):
        ax.set_extent([-180, 180, -90, north_lat], ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, color="lightgrey", zorder=3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=4)
        ax.gridlines(linestyle="--", linewidth=0.6, color="grey", alpha=0.5)
        ax.set_facecolor(cmap(0))  # open-ocean colour matches colormap base

        data = clim_data.values.copy()
        # Mask low-concentration areas (SIC < 5 %) as transparent.
        data_masked = np.where(data < ICE_EDGE_THRESHOLD, np.nan, data)

        im = ax.pcolormesh(
            lon2d, lat2d, data_masked,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            zorder=2,
        )
        _zoom_to_data(ax, lon2d, lat2d, north_lat)
        cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.045, pad=0.02)
        cbar.set_label("Sea-ice concentration", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        ax.set_title(f"{month_name}  ({clim_start}–{clim_end})", fontsize=11)

    fig.suptitle("NSIDC G02202 v6  Sea-Ice Concentration Climatology", fontsize=13)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
