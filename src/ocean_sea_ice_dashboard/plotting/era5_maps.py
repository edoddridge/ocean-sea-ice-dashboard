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
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

try:
    import cmocean
except Exception:  # pragma: no cover - optional dependency fallback
    cmocean = None

#: Northern boundary used for Southern Ocean polar stereographic views.
NORTH_BOUNDARY = -40.0
CLIM_START = 1980
CLIM_END = 2010

# ERA5 stores surface fluxes as accumulated J m⁻²; divide by seconds-per-day.
_J_PER_DAY_TO_W = 1.0 / (3600.0 * 24.0)

_VAR_NAMES = ["slhf", "sshf", "str", "ssr"]
_VAR_LABELS = ["Latent heat", "Sensible heat", "Net LW", "Net SW", "Net"]

_MET_VARS = ["msl", "u10", "v10", "t2m"]
_MET_LABELS = {
    "msl": "Mean sea level pressure",
    "u10": "10m zonal wind",
    "v10": "10m meridional wind",
    "t2m": "2m temperature",
}


def _resolve_coord_name(ds: xr.Dataset, candidates: Sequence[str], kind: str) -> str:
    for name in candidates:
        if name in ds.coords:
            return name
    raise KeyError(f"Could not find a {kind} coordinate. Tried: {', '.join(candidates)}")


def _season_mean(ds: xr.Dataset, time_name: str, year: int, months: Sequence[int]) -> xr.Dataset:
    """Return mean over the specified months in the given year."""
    t = ds[time_name]
    sel = ds.sel({time_name: t.dt.year == year})
    sel = sel.sel({time_name: sel[time_name].dt.month.isin(months)})
    return sel.mean(dim=time_name)


def _build_net(ds_slice: xr.Dataset) -> xr.DataArray:
    """Sum the four flux components (converted to W m⁻²) to give net flux."""
    return sum(ds_slice[v] * _J_PER_DAY_TO_W for v in _VAR_NAMES)  # type: ignore[return-value]


def _add_polar_background(ax: plt.Axes, north_lat: float) -> None:
    ax.set_extent([-180, 180, -90, north_lat], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color="lightgrey", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=4)
    ax.gridlines(linestyle="--", linewidth=0.6, color="grey", alpha=0.5)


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

    time_name = _resolve_coord_name(ds, ["time", "valid_time"], "time")
    lat_name = _resolve_coord_name(ds, ["latitude", "lat"], "latitude")
    lon_name = _resolve_coord_name(ds, ["longitude", "lon"], "longitude")

    has_flux = all(v in ds.data_vars for v in _VAR_NAMES)
    has_met = all(v in ds.data_vars for v in _MET_VARS)
    if not has_flux and not has_met:
        raise ValueError(
            "ERA5 dataset does not contain expected variables. "
            f"Need either {_VAR_NAMES} or {_MET_VARS}. "
            f"Found: {sorted(ds.data_vars)}"
        )

    actual_raw = _season_mean(ds, time_name, year, season_months)

    # Climatology: average the season mean over all available baseline years.
    available_years = sorted(set(ds[time_name].dt.year.values.tolist()))
    clim_years = [y for y in available_years if clim_start <= y <= clim_end]
    if not clim_years:
        warnings.warn(
            f"No years found in requested climatology period {clim_start}–{clim_end}; "
            f"using available years {available_years[0]}–{available_years[-1]} instead.",
            stacklevel=2,
        )
        clim_years = available_years
    clim_raw = xr.concat(
        [_season_mean(ds, time_name, y, season_months) for y in clim_years], dim="year"
    ).mean(dim="year")
    anom_raw = actual_raw - clim_raw

    rows = [
        (f"{year}  {season_str}", actual_raw),
        (f"Climatology  {clim_start}–{clim_end}", clim_raw),
        (f"Anomaly  {year}", anom_raw),
    ]

    proj = ccrs.SouthPolarStereo()
    nrows = 3
    ncols = 5 if has_flux else 4
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(22, 13),
        subplot_kw={"projection": proj},
    )

    lats = ds[lat_name].values
    lons = ds[lon_name].values
    # Restrict to Southern Ocean for plotting.
    lat_mask = lats <= north_lat
    plot_lats = lats[lat_mask]
    lon2d, lat2d = np.meshgrid(lons, plot_lats)

    if has_flux:
        panel_labels = _VAR_LABELS
    else:
        panel_labels = [_MET_LABELS[v] for v in _MET_VARS]
    unit = "W m$^{-2}$" if has_flux else "native units"

    for row_i, (row_title, ds_slice) in enumerate(rows):
        if has_flux:
            all_data = {v: ds_slice[v].values[lat_mask] * _J_PER_DAY_TO_W for v in _VAR_NAMES}
            net_data = sum(all_data.values())  # type: ignore[arg-type]
            panels = list(all_data.values()) + [net_data]
            unit = "W m$^{-2}$"
        else:
            panels = []
            for v in _MET_VARS:
                arr = ds_slice[v].values[lat_mask]
                if v == "msl":
                    arr = arr / 100.0  # Pa -> hPa
                elif v == "t2m":
                    arr = arr - 273.15  # K -> degC
                panels.append(arr)
            unit = "native units"

        for col_i, (data, label) in enumerate(zip(panels, panel_labels)):
            ax = axes[row_i, col_i]
            _add_polar_background(ax, north_lat)
            # For anomalies use diverging palette; otherwise use sequential palette.
            if row_i == 2:
                lim = np.nanpercentile(np.abs(data), 98)
                lim = max(float(lim), 1e-6)
                cmap = cmocean.cm.balance if cmocean is not None else "RdBu_r"
                vmin, vmax_plot = -lim, lim
            else:
                # Winds are signed fields and are clearer with a diverging palette.
                if has_met and _MET_VARS[col_i] in {"u10", "v10"}:
                    lim = np.nanpercentile(np.abs(data), 98)
                    lim = max(float(lim), 1e-6)
                    cmap = cmocean.cm.balance if cmocean is not None else "RdBu_r"
                    vmin, vmax_plot = -lim, lim
                else:
                    q02, q98 = np.nanpercentile(data, [2, 98])
                    if not np.isfinite(q02) or not np.isfinite(q98) or q02 == q98:
                        q02, q98 = float(np.nanmin(data)), float(np.nanmax(data))
                    cmap = "viridis"
                    vmin, vmax_plot = q02, q98

            im = ax.pcolormesh(
                lon2d, lat2d, data,
                transform=ccrs.PlateCarree(),
                cmap=cmap,
                vmin=vmin, vmax=vmax_plot,
            )
            _zoom_to_data(ax, lon2d, lat2d, north_lat)
            cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.045, pad=0.02)
            cbar.set_label(unit, fontsize=7)
            cbar.ax.tick_params(labelsize=7)
            ax.set_title(label, fontsize=8)
            if col_i == 0:
                ax.text(
                    -0.08, 0.5, row_title, transform=ax.transAxes,
                    ha="right", va="center", rotation=90, fontsize=8,
                )

    fig.suptitle(f"ERA5 Surface Heat Fluxes – {season_str}  {year}", fontsize=13, y=1.01)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
