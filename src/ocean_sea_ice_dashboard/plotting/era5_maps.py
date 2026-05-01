"""ERA5 surface heat-flux map plots.

Translated from the following NCL scripts in willrhobbs/Obs-seaice-analysis:
  - ERA5_sfcflux_map.ncl / Reanalysis_sfcflux_map.ncl -> plot_era5_flux_maps()

Requires cartopy and matplotlib.  Data should be an xarray Dataset with variables
'slhf', 'sshf', 'str', 'ssr' as (time, latitude, longitude) in J m⁻² (ERA5 raw),
with a CF-compliant time coordinate.
"""

from __future__ import annotations

import calendar
from pathlib import Path
from typing import Sequence

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

#: Northern boundary used for Southern Ocean polar stereographic views.
NORTH_BOUNDARY = -40.0
CLIM_START = 1980
CLIM_END = 2010

# ERA5 stores surface fluxes as accumulated J m⁻²; divide by seconds-per-day.
_J_PER_DAY_TO_W = 1.0 / (3600.0 * 24.0)

_VAR_NAMES = ["slhf", "sshf", "str", "ssr"]
_VAR_LABELS = ["Latent heat", "Sensible heat", "Net LW", "Net SW", "Net"]


def _season_mean(ds: xr.Dataset, year: int, months: Sequence[int]) -> xr.Dataset:
    """Return mean over the specified months in the given year."""
    sel = ds.sel(time=(ds.time.dt.year == year))
    sel = sel.sel(time=sel.time.dt.month.isin(months))
    return sel.mean(dim="time")


def _build_net(ds_slice: xr.Dataset) -> xr.DataArray:
    """Sum the four flux components (converted to W m⁻²) to give net flux."""
    return sum(ds_slice[v] * _J_PER_DAY_TO_W for v in _VAR_NAMES)  # type: ignore[return-value]


def _add_polar_background(ax: plt.Axes, north_lat: float) -> None:
    ax.set_extent([-180, 180, -90, north_lat], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color="lightgrey", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=4)
    ax.gridlines(linestyle="--", linewidth=0.4, color="grey", alpha=0.4)


def plot_era5_flux_maps(
    ds: xr.Dataset,
    year: int,
    season_months: Sequence[int],
    output_path: str | Path | None = None,
    clim_start: int = CLIM_START,
    clim_end: int = CLIM_END,
    north_lat: float = NORTH_BOUNDARY,
) -> Path:
    """Three-row panel of ERA5 surface heat-flux maps: actual / climatology / anomaly.

    Each row contains five columns: latent, sensible, net LW, net SW, and total net
    heat flux.  The map projection is South Polar Stereographic with a northern
    boundary at ``north_lat`` (default 40°S).

    Translated from ERA5_sfcflux_map.ncl and Reanalysis_sfcflux_map.ncl.

    Parameters
    ----------
    ds:
        xarray Dataset with ERA5 variables 'slhf', 'sshf', 'str', 'ssr' as
        ``(time, latitude, longitude)``, time in units decodable by xarray.
    year:
        Target year to display.
    season_months:
        Months to average over (e.g. ``[3, 4, 5]`` for MAM).
    output_path:
        Output PNG path.  Defaults to ``plots/maps/ERA5_sfcflux_<season>_<year>_map.png``.
    """
    season_str = f"{calendar.month_abbr[season_months[0]]}-{calendar.month_abbr[season_months[-1]]}"
    if output_path is None:
        output_path = f"plots/maps/ERA5_sfcflux_{season_str}_{year}_map.png"

    actual_raw = _season_mean(ds, year, season_months)

    # Climatology: average the season mean over all available baseline years.
    available_years = sorted(set(ds.time.dt.year.values.tolist()))
    clim_years = [y for y in available_years if clim_start <= y <= clim_end]
    if not clim_years:
        raise ValueError(
            f"No data in climatology period {clim_start}–{clim_end}. "
            "Check the dataset covers that range."
        )
    clim_raw = xr.concat([_season_mean(ds, y, season_months) for y in clim_years], dim="year").mean(dim="year")
    anom_raw = actual_raw - clim_raw

    def _net_w(ds_slice: xr.Dataset) -> xr.DataArray:
        return sum(ds_slice[v] * _J_PER_DAY_TO_W for v in _VAR_NAMES)  # type: ignore[return-value]

    rows = [
        (f"{year}  {season_str}", actual_raw, 120.0),
        (f"Climatology  {clim_start}–{clim_end}", clim_raw, 120.0),
        (f"Anomaly  {year}", anom_raw, 40.0),
    ]

    proj = ccrs.SouthPolarStereo()
    nrows, ncols = 3, 5
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(22, 13),
        subplot_kw={"projection": proj},
    )

    lats = ds.latitude.values
    lons = ds.longitude.values
    # Restrict to Southern Ocean for plotting.
    lat_mask = lats <= north_lat
    plot_lats = lats[lat_mask]
    lon2d, lat2d = np.meshgrid(lons, plot_lats)

    last_im = None
    for row_i, (row_title, ds_slice, vmax) in enumerate(rows):
        all_data = {v: ds_slice[v].values[lat_mask] * _J_PER_DAY_TO_W for v in _VAR_NAMES}
        net_data = sum(all_data.values())  # type: ignore[arg-type]
        panels = list(all_data.values()) + [net_data]

        for col_i, (data, label) in enumerate(zip(panels, _VAR_LABELS)):
            ax = axes[row_i, col_i]
            _add_polar_background(ax, north_lat)
            im = ax.pcolormesh(
                lon2d, lat2d, data,
                transform=ccrs.PlateCarree(),
                cmap="RdBu_r",
                vmin=-vmax, vmax=vmax,
            )
            last_im = im
            ax.set_title(label, fontsize=8)
            if col_i == 0:
                ax.text(
                    -0.08, 0.5, row_title, transform=ax.transAxes,
                    ha="right", va="center", rotation=90, fontsize=8,
                )

    fig.suptitle(f"ERA5 Surface Heat Fluxes – {season_str}  {year}", fontsize=13, y=1.01)
    cbar = fig.colorbar(
        last_im, ax=axes.ravel().tolist(),
        orientation="horizontal", fraction=0.02, pad=0.06, shrink=0.6,
    )
    cbar.set_label("W m⁻²")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
