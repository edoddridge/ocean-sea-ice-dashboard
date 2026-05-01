"""Sea-ice concentration climatology map plots.

Translated from the following NCL script in willrhobbs/Obs-seaice-analysis:
  - NSIDC_sic_clim_map.ncl  -> plot_sic_climatology()

Requires cartopy and matplotlib.  Input data should be from NSIDC G02202 v6
(Sea Ice Concentration CDR), opened as an xarray Dataset.
"""

from __future__ import annotations

import calendar
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

NORTH_BOUNDARY = -40.0
CLIM_START = 1980
CLIM_END = 2010

#: 15 % threshold for the conventional ice edge.
ICE_EDGE_THRESHOLD = 0.15


def plot_sic_climatology(
    ds: xr.Dataset,
    months: list[int] = (2, 9),
    output_path: str | Path = "plots/maps/NSIDC_sic_climatology_map.png",
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
    north_lat: float = NORTH_BOUNDARY,
) -> Path:
    """Sea-ice concentration climatology maps for the requested months.

    Each requested month is shown as a separate panel with:
    - Blue-to-white shading for SIC above 15 %
    - Magenta contour for the 15 % ice edge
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
        figsize=(7 * len(months), 8),
        subplot_kw={"projection": proj},
    )
    if len(months) == 1:
        axes = [axes]

    cmap = plt.cm.Blues_r
    norm = plt.Normalize(vmin=ICE_EDGE_THRESHOLD, vmax=0.95)
    last_im = None

    for ax, (month_name, clim_data) in zip(axes, clim_panels):
        ax.set_extent([-180, 180, -90, north_lat], ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, color="lightgrey", zorder=3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=4)
        ax.gridlines(linestyle="--", linewidth=0.4, color="grey", alpha=0.4)
        ax.set_facecolor(cmap(0))  # open-ocean colour matches colormap base

        data = clim_data.values.copy()
        # Mask ice-free areas (SIC < 15 %) as transparent.
        data_masked = np.where(data < ICE_EDGE_THRESHOLD, np.nan, data)

        im = ax.pcolormesh(
            lon2d, lat2d, data_masked,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            zorder=2,
        )
        last_im = im

        # Ice edge contour at 15 %.
        try:
            ax.contour(
                lon2d, lat2d, data,
                levels=[ICE_EDGE_THRESHOLD],
                colors="magenta",
                linewidths=2.0,
                transform=ccrs.PlateCarree(),
                zorder=5,
            )
        except Exception:
            pass  # contour silently skipped if not enough valid data

        ax.set_title(f"{month_name}  ({clim_start}–{clim_end})", fontsize=11)

    plt.colorbar(
        last_im, ax=axes,
        orientation="horizontal", fraction=0.04, pad=0.05,
        label="Sea-ice concentration",
    )
    fig.suptitle("NSIDC G02202 v6  Sea-Ice Concentration Climatology", fontsize=13)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
