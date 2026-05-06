from __future__ import annotations

import atexit
import calendar
import hashlib
import re
import shutil
import tempfile
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import ListedColormap
from pyproj import Transformer
import xarray as xr
from bokeh.models import BasicTicker, ColorBar, ColumnDataSource, LinearColorMapper, PrintfTickFormatter
from bokeh.palettes import Turbo256
from bokeh.plotting import figure

try:
    import cmocean
    from matplotlib import colors as mcolors
except Exception:  # pragma: no cover - optional dependency fallback
    cmocean = None
    mcolors = None

from ocean_sea_ice_dashboard.config import load_config

pn.extension("tabulator", sizing_mode="stretch_width")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ERA5_DIR = DATA / "era5"
ORAS5_DIR = DATA / "oras5"
NSIDC_DIR = DATA / "nsidc"
PROCESSED_DIR = DATA / "processed"
HOVMOLLER_CACHE_DIR = PROCESSED_DIR / "hovmoller_cache"

# Keep extracted ORAS5 members only for the current app process (no persistent duplicate files).
ORAS5_TEMP_DIR = Path(tempfile.mkdtemp(prefix="ocean_sea_ice_oras5_"))
atexit.register(lambda: shutil.rmtree(ORAS5_TEMP_DIR, ignore_errors=True))

cfg = load_config(ROOT / "config" / "datasets.yaml")
BASELINE_START = int(cfg["climatology"]["baseline_start"])
BASELINE_END = int(cfg["climatology"]["baseline_end"])
LAT_CUTOFF = float(cfg["project"]["region"]["north_boundary_latitude"])

REGION_OPTIONS: dict[str, dict[str, float]] = {
    f"Circumpolar south of {abs(LAT_CUTOFF):.0f}S": {"lat_max": LAT_CUTOFF, "lon_min": -180.0, "lon_max": 180.0},
    "Weddell Sea": {"lat_max": -50.0, "lon_min": -60.0, "lon_max": 20.0},
    "Indian Sector": {"lat_max": -50.0, "lon_min": 20.0, "lon_max": 90.0},
    "Pacific Sector": {"lat_max": -50.0, "lon_min": 90.0, "lon_max": 160.0},
    "Ross Sea": {"lat_max": -50.0, "lon_min": 160.0, "lon_max": -130.0},
    "Amundsen-Bellingshausen": {"lat_max": -50.0, "lon_min": -130.0, "lon_max": -60.0},
}


def _month_name(month: int) -> str:
    return calendar.month_abbr[int(month)]


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _to_lon180(lon: np.ndarray) -> np.ndarray:
    out = lon.copy()
    out = np.where(out > 180.0, out - 360.0, out)
    return out


def _empty_msg(msg: str) -> pn.pane.Markdown:
    return pn.pane.Markdown(f"**{msg}**")


def _regional_mask(lat2d: np.ndarray, lon2d: np.ndarray, region_name: str) -> np.ndarray:
    spec = REGION_OPTIONS.get(region_name, REGION_OPTIONS[f"Circumpolar south of {abs(LAT_CUTOFF):.0f}S"])
    lon = _to_lon180(lon2d)

    lat_ok = lat2d <= spec["lat_max"]
    lon_min = spec["lon_min"]
    lon_max = spec["lon_max"]
    if lon_min <= lon_max:
        lon_ok = (lon >= lon_min) & (lon <= lon_max)
    else:
        # Dateline-wrapping sector.
        lon_ok = (lon >= lon_min) | (lon <= lon_max)
    return lat_ok & lon_ok


def _sample_cmocean(name: str, n: int = 256, prefer_light_high: bool = False) -> list[str]:
    if cmocean is None or mcolors is None:
        return Turbo256

    cmap = getattr(cmocean.cm, name, None)
    if cmap is None:
        return Turbo256

    palette = [mcolors.to_hex(cmap(i / (n - 1))) for i in range(n)]
    if prefer_light_high:
        rgb0 = np.array(mcolors.to_rgb(palette[0]))
        rgb1 = np.array(mcolors.to_rgb(palette[-1]))
        lum0 = float(np.dot(rgb0, np.array([0.2126, 0.7152, 0.0722])))
        lum1 = float(np.dot(rgb1, np.array([0.2126, 0.7152, 0.0722])))
        if lum1 < lum0:
            palette = list(reversed(palette))
    return palette


PALETTE_RED_BLUE = _sample_cmocean("balance")
PALETTE_BLUE_RED = list(reversed(PALETTE_RED_BLUE))
PALETTE_SIC_CONC = _sample_cmocean("ice", prefer_light_high=True)
PALETTE_SIC_ANOM = _sample_cmocean("curl")
PALETTE_SST_ANOM = _sample_cmocean("delta")


def _plot_lonlat_line(
    ax,
    lon_vals: np.ndarray,
    lat_vals: np.ndarray,
    color: str = "#F4D35E",
    width: int = 3,
    alpha: float = 0.95,
):
    ax.plot(
        lon_vals,
        lat_vals,
        color=color,
        linewidth=width,
        alpha=alpha,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )


def _add_polar_background(ax, show_graticule: bool = True) -> None:
    ax.set_extent([-180, 180, -90, LAT_CUTOFF], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color="lightgrey", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=4)
    if show_graticule:
        ax.gridlines(linestyle="--", linewidth=0.6, color="grey", alpha=0.5)


def _zoom_to_data(ax, lon2d: np.ndarray, lat2d: np.ndarray, valid: np.ndarray) -> None:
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


def _add_region_outline(p, region_name: str) -> None:
    spec = REGION_OPTIONS.get(region_name)
    if spec is None:
        return

    lat_max = float(spec["lat_max"])
    lon_min = float(spec["lon_min"])
    lon_max = float(spec["lon_max"])

    if lon_min <= -180.0 and lon_max >= 180.0:
        # Circumpolar: draw only the northern boundary latitude ring.
        lon_ring = np.linspace(-180.0, 180.0, 720)
        lat_ring = np.full_like(lon_ring, lat_max)
        _plot_lonlat_line(p, lon_ring, lat_ring)
        return

    lat_mer = np.linspace(-89.5, lat_max, 220)

    if lon_min <= lon_max:
        lon_top = np.linspace(lon_min, lon_max, 360)
        lat_top = np.full_like(lon_top, lat_max)
        _plot_lonlat_line(p, lon_top, lat_top)
        _plot_lonlat_line(p, np.full_like(lat_mer, lon_min), lat_mer)
        _plot_lonlat_line(p, np.full_like(lat_mer, lon_max), lat_mer)
        return

    # Dateline-wrapping sector: split top boundary into two segments.
    lon_top_a = np.linspace(lon_min, 180.0, 220)
    lon_top_b = np.linspace(-180.0, lon_max, 220)
    _plot_lonlat_line(p, lon_top_a, np.full_like(lon_top_a, lat_max))
    _plot_lonlat_line(p, lon_top_b, np.full_like(lon_top_b, lat_max))
    _plot_lonlat_line(p, np.full_like(lat_mer, lon_min), lat_mer)
    _plot_lonlat_line(p, np.full_like(lat_mer, lon_max), lat_mer)


def _line_plot(x, y, title: str, x_label: str, y_label: str, x_datetime: bool = True):
    p = figure(
        height=320,
        sizing_mode="stretch_width",
        title=title,
        x_axis_type="datetime" if x_datetime else "auto",
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )
    p.line(x, y, line_width=2)
    p.xaxis.axis_label = x_label
    p.yaxis.axis_label = y_label
    return p


def _palette_to_cmap(palette: list[str] | None):
    if palette is None:
        return colormaps["turbo"]
    return ListedColormap(palette)


def _nice_contour_levels(
    values: np.ndarray,
    symmetric: bool = False,
    n_levels: int = 9,
    percentile: float = 95.0,
) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.array([])

    if symmetric:
        lim = float(np.nanpercentile(np.abs(finite), percentile))
        lim = max(lim, 1e-6)
        return np.linspace(-lim, lim, n_levels)

    vmin = float(np.nanpercentile(finite, 2))
    vmax = float(np.nanpercentile(finite, 98))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmin, vmax):
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
    return np.linspace(vmin, vmax, n_levels)


def _geo_cartopy_plot(
    lon2d: np.ndarray,
    lat2d: np.ndarray,
    val2d: np.ndarray,
    title: str,
    cbar_label: str,
    apply_lat_cutoff: bool = True,
    palette: list[str] | None = None,
    symmetric: bool = False,
    value_range: tuple[float, float] | None = None,
    mask_below: float | None = None,
    region_name: str | None = None,
    contour2d: np.ndarray | None = None,
    contour_lon2d: np.ndarray | None = None,
    contour_lat2d: np.ndarray | None = None,
    contour_levels: np.ndarray | None = None,
    contour_label: str | None = None,
    anomaly_percentile: float = 95.0,
    zoom_to_data: bool = True,
):
    finite = np.isfinite(lon2d) & np.isfinite(lat2d) & np.isfinite(val2d)
    if apply_lat_cutoff:
        finite &= lat2d <= LAT_CUTOFF
    finite_for_zoom = finite.copy()  # zoom to full data domain before mask_below
    if mask_below is not None:
        finite &= val2d >= mask_below
    if finite.sum() == 0:
        return _empty_msg(f"{title} (no valid data)")

    plot_vals = np.where(finite, val2d, np.nan)
    valid_vals = plot_vals[np.isfinite(plot_vals)]

    if value_range is not None:
        low, high = value_range
    elif symmetric:
        lim = float(np.nanpercentile(np.abs(valid_vals), anomaly_percentile))
        lim = max(lim, 1e-6)
        low, high = -lim, lim
    else:
        low, high = float(np.nanpercentile(valid_vals, 2)), float(np.nanpercentile(valid_vals, 98))
        if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
            low = float(np.nanmin(valid_vals))
            high = float(np.nanmax(valid_vals))

    fig, ax = plt.subplots(
        1,
        1,
        figsize=(7.2, 7.2),
        subplot_kw={"projection": ccrs.SouthPolarStereo()},
        constrained_layout=True,
    )
    _add_polar_background(ax, show_graticule=contour2d is None)
    mesh = ax.pcolormesh(
        lon2d,
        lat2d,
        plot_vals,
        transform=ccrs.PlateCarree(),
        cmap=_palette_to_cmap(palette),
        vmin=low,
        vmax=high,
        shading="auto",
        zorder=2,
    )
    if zoom_to_data:
        _zoom_to_data(ax, lon2d, lat2d, finite_for_zoom)

    if contour2d is not None:
        clons = contour_lon2d if contour_lon2d is not None else lon2d
        clats = contour_lat2d if contour_lat2d is not None else lat2d
        contour_vals = np.asarray(contour2d, dtype=float).copy()
        contour_mask = np.isfinite(contour_vals) & np.isfinite(clons) & np.isfinite(clats)
        if apply_lat_cutoff:
            contour_mask &= clats <= LAT_CUTOFF
        contour_vals[~contour_mask] = np.nan

        levels = contour_levels if contour_levels is not None else _nice_contour_levels(
            contour_vals,
            symmetric=symmetric,
            n_levels=7,
            percentile=anomaly_percentile,
        )
        if levels.size > 0:
            # Regular lat/lon grids can produce seam artefacts near +/-180.
            # Add a cyclic longitude point so contours close cleanly.
            is_rect_grid = (
                clons.ndim == 2
                and clats.ndim == 2
                and np.allclose(clats, clats[:, [0]], equal_nan=True)
                and np.allclose(clons, clons[[0], :], equal_nan=True)
            )

            if is_rect_grid:
                lon1d = np.asarray(clons[0, :], dtype=float)
                lat1d = np.asarray(clats[:, 0], dtype=float)

                lon_wrap = np.mod(lon1d, 360.0)
                order = np.argsort(lon_wrap)
                lon_sorted = lon_wrap[order]
                vals_sorted = contour_vals[:, order]

                vals_cyc, lon_cyc = add_cyclic_point(vals_sorted, coord=lon_sorted, axis=1)
                lon2d_cyc, lat2d_cyc = np.meshgrid(lon_cyc, lat1d)

                cs = ax.contour(
                    lon2d_cyc,
                    lat2d_cyc,
                    vals_cyc,
                    levels=levels,
                    colors="black",
                    linewidths=0.8,
                    alpha=0.75,
                    transform=ccrs.PlateCarree(),
                    zorder=5,
                )
            else:
                cs = ax.contour(
                    clons,
                    clats,
                    contour_vals,
                    levels=levels,
                    colors="black",
                    linewidths=0.8,
                    alpha=0.75,
                    transform=ccrs.PlateCarree(),
                    zorder=5,
                )
            ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")

    if region_name is not None:
        _add_region_outline(ax, region_name)
    ax.set_title(title)

    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", fraction=0.045, pad=0.02)
    cbar.set_label(cbar_label)
    if contour_label is not None:
        ax.text(
            0.01,
            0.01,
            contour_label,
            transform=ax.transAxes,
            fontsize=8,
            color="black",
            bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 2.0},
        )
    return pn.pane.Matplotlib(fig, tight=True, sizing_mode="stretch_width")


@lru_cache(maxsize=64)
def _era5_monthly_climatology(month: int, variable: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    fields = []
    lon2d = None
    lat2d = None

    for (yy, mm), fp in sorted(_list_era5_files().items()):
        if mm != month:
            continue
        if yy < BASELINE_START or yy > BASELINE_END:
            continue
        ds = xr.open_dataset(fp)
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        if lon2d is None or lat2d is None:
            lon2d, lat2d = np.meshgrid(ds[lon_name].values, ds[lat_name].values)

        field = ds[variable].isel(valid_time=0 if "valid_time" in ds[variable].dims else 0).values
        fields.append(field)
        ds.close()

    if not fields:
        # Fallback to all available years if requested baseline has no matching files.
        for (yy, mm), fp in sorted(_list_era5_files().items()):
            if mm != month:
                continue
            ds = xr.open_dataset(fp)
            lat_name = "latitude" if "latitude" in ds.coords else "lat"
            lon_name = "longitude" if "longitude" in ds.coords else "lon"
            if lon2d is None or lat2d is None:
                lon2d, lat2d = np.meshgrid(ds[lon_name].values, ds[lat_name].values)

            field = ds[variable].isel(valid_time=0 if "valid_time" in ds[variable].dims else 0).values
            fields.append(field)
            ds.close()

    if not fields or lon2d is None or lat2d is None:
        return None

    clim = np.nanmean(np.stack(fields, axis=0), axis=0)
    return lon2d, lat2d, clim


@lru_cache(maxsize=1)
def _load_sie_daily() -> pd.DataFrame:
    path = PROCESSED_DIR / "nsidc_sie_daily.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "sea_ice_extent_million_km2"])
    return pd.read_csv(path, parse_dates=["date"]).sort_values("date")


@lru_cache(maxsize=1)
def _load_sie_monthly() -> pd.DataFrame:
    daily = _load_sie_daily()
    if daily.empty:
        return pd.DataFrame(columns=["date", "sea_ice_extent_million_km2"])
    monthly = daily.set_index("date").resample("MS").mean(numeric_only=True).reset_index()
    return monthly


def _monthly_anomaly(monthly: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if monthly.empty:
        return monthly.copy()
    out = monthly.copy()
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    clim_mask = (out["year"] >= BASELINE_START) & (out["year"] <= BASELINE_END)
    if not clim_mask.any():
        clim_mask = pd.Series(True, index=out.index)
    clim = out.loc[clim_mask].groupby("month")[value_col].mean()
    out["anomaly"] = out.apply(lambda r: r[value_col] - float(clim.loc[r["month"]]), axis=1)
    return out


def _list_era5_files() -> dict[tuple[int, int], Path]:
    out: dict[tuple[int, int], Path] = {}
    for fp in sorted(ERA5_DIR.glob("era5_monthly_*.nc")):
        m = re.search(r"(\d{4})(\d{2})", fp.stem)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = fp
    return out


def _list_sic_files() -> dict[tuple[int, int], Path]:
    out: dict[tuple[int, int], Path] = {}
    for fp in sorted(NSIDC_DIR.glob("sic_pss25_*.nc")):
        m = re.search(r"_(\d{4})(\d{2})_", fp.name)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = fp
    return out


def _list_oras5_archives() -> dict[tuple[int, int], Path]:
    out: dict[tuple[int, int], Path] = {}
    for fp in sorted(ORAS5_DIR.glob("oras5_monthly_*.nc")):
        m = re.search(r"(\d{4})(\d{2})", fp.stem)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = fp
    return out


@lru_cache(maxsize=1)
def _oras5_archive_signature() -> str:
    """Return a stable signature of available ORAS5 archives for cache invalidation."""
    h = hashlib.sha256()
    for key, fp in sorted(_list_oras5_archives().items()):
        stat = fp.stat()
        h.update(str(key).encode("utf-8"))
        h.update(fp.name.encode("utf-8"))
        h.update(str(stat.st_size).encode("utf-8"))
        h.update(str(stat.st_mtime_ns).encode("utf-8"))
    return h.hexdigest()


def _hovmoller_cache_path(variable: str, region_name: str) -> Path:
    HOVMOLLER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return HOVMOLLER_CACHE_DIR / f"oras5_hovmoller_{variable}_{_slugify(region_name)}.npz"


def _era5_open(year: int, month: int) -> xr.Dataset | None:
    files = _list_era5_files()
    fp = files.get((year, month))
    if fp is None:
        return None
    return xr.open_dataset(fp)


def _era5_time_name(ds: xr.Dataset) -> str:
    return "time" if "time" in ds.coords else "valid_time"


@lru_cache(maxsize=1)
def _era5_area_index() -> pd.DataFrame:
    rows = []
    for (year, month), fp in _list_era5_files().items():
        ds = xr.open_dataset(fp)
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        region = ds.where(ds[lat_name] <= LAT_CUTOFF, drop=True)

        row = {
            "date": pd.Timestamp(year=year, month=month, day=1),
            "msl_hpa": float(region["msl"].mean().values / 100.0),
            "u10": float(region["u10"].mean().values),
            "v10": float(region["v10"].mean().values),
            "t2m_c": float(region["t2m"].mean().values - 273.15),
        }
        ds.close()
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["date", "msl_hpa", "u10", "v10", "t2m_c"])
    return pd.DataFrame(rows).sort_values("date")


def _sic_open(year: int, month: int) -> xr.Dataset | None:
    files = _list_sic_files()
    fp = files.get((year, month))
    if fp is None:
        return None
    return xr.open_dataset(fp)


def _sic_climatology(month: int) -> xr.DataArray | None:
    baseline_files = [fp for (yy, mm), fp in _list_sic_files().items()
                      if mm == month and BASELINE_START <= yy <= BASELINE_END]
    # Fall back to all available years if baseline has no data.
    files = baseline_files or [fp for (yy, mm), fp in _list_sic_files().items() if mm == month]
    if not files:
        return None
    arrays = []
    for fp in files:
        ds = xr.open_dataset(fp)
        arrays.append(ds["cdr_seaice_conc_monthly"].isel(time=0))
        ds.close()
    return xr.concat(arrays, dim="sample").mean(dim="sample")


def _oras5_surface_climatology(month: int, variable: str = "votemper") -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    fields = []
    lon2d = None
    lat2d = None

    for (yy, mm) in sorted(_list_oras5_archives().keys()):
        if mm != month:
            continue
        ds = _oras5_open(yy, mm, variable)
        if ds is None:
            continue
        if lon2d is None or lat2d is None:
            lon2d = ds["nav_lon"].values
            lat2d = ds["nav_lat"].values
        fields.append(ds[variable].isel(time_counter=0, deptht=0).values)
        ds.close()

    if not fields or lon2d is None or lat2d is None:
        return None

    clim = np.nanmean(np.stack(fields, axis=0), axis=0)
    return lon2d, lat2d, clim


def _extract_oras5_member(archive: Path, prefix: str) -> Path | None:
    stem_cache = ORAS5_TEMP_DIR / archive.stem
    stem_cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        member = next((nm for nm in zf.namelist() if nm.startswith(prefix) and nm.endswith(".nc")), None)
        if member is None:
            return None
        out = stem_cache / Path(member).name
        if not out.exists():
            zf.extract(member, stem_cache)
        return out


def _oras5_open(year: int, month: int, variable: str) -> xr.Dataset | None:
    archive = _list_oras5_archives().get((year, month))
    if archive is None:
        return None

    if variable == "votemper":
        nc_path = _extract_oras5_member(archive, "votemper")
    else:
        nc_path = _extract_oras5_member(archive, "vosaline")

    if nc_path is None:
        return None
    return xr.open_dataset(nc_path)


@lru_cache(maxsize=10)
def _oras5_hovmoller_data(variable: str, region_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    cache_path = _hovmoller_cache_path(variable, region_name)
    expected_sig = _oras5_archive_signature()

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                cached_sig = str(cached["signature"].item())
                if cached_sig == expected_sig:
                    times = cached["times"]
                    depths = cached["depths"]
                    values = cached["values"]
                    return np.asarray(times), np.asarray(depths), np.asarray(values)
        except Exception:
            # Corrupt/incompatible cache; rebuild below.
            pass

    times: list[np.datetime64] = []
    profiles: list[np.ndarray] = []
    depths: np.ndarray | None = None

    for (year, month) in sorted(_list_oras5_archives().keys()):
        ds = _oras5_open(year, month, variable)
        if ds is None:
            continue

        da = ds[variable].isel(time_counter=0)
        lat2d = ds["nav_lat"].values
        lon2d = ds["nav_lon"].values
        mask = _regional_mask(lat2d, lon2d, region_name)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prof = da.where(mask).mean(dim=("x", "y"), skipna=True)

        if depths is None:
            depths = prof["deptht"].values

        profiles.append(np.asarray(prof.values, dtype=float))
        times.append(np.datetime64(pd.Timestamp(year=year, month=month, day=1)))
        ds.close()

    if not profiles or depths is None:
        return None

    arr = np.stack(profiles, axis=0).T  # (depth, time)
    times_arr = np.array(times)
    depths_arr = np.asarray(depths, dtype=float)
    vals_arr = np.asarray(arr, dtype=np.float32)

    try:
        np.savez_compressed(
            cache_path,
            times=times_arr,
            depths=depths_arr,
            values=vals_arr,
            signature=np.array(expected_sig),
        )
    except Exception:
        # Cache write failures should not block dashboard rendering.
        pass

    return times_arr, depths_arr, vals_arr


def _overview_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    def _build(year: int, month: int):
        sie_daily = _load_sie_daily()
        sie_monthly = _monthly_anomaly(_load_sie_monthly(), "sea_ice_extent_million_km2")
        era_idx = _era5_area_index()

        if sie_daily.empty:
            return _empty_msg("NSIDC SIE data not found.")

        current_daily = sie_daily.iloc[-1]
        latest_extent = float(current_daily["sea_ice_extent_million_km2"])

        if sie_monthly.empty:
            latest_anom = np.nan
        else:
            latest_anom = float(sie_monthly["anomaly"].iloc[-1])

        card_md = pn.pane.Markdown(
            "\n".join(
                [
                    "### Snapshot",
                    f"- Latest SIE: **{latest_extent:.2f} million km²**",
                    f"- Latest monthly SIE anomaly: **{latest_anom:.2f} million km²**",
                    f"- Baseline: **{BASELINE_START}–{BASELINE_END}**",
                    f"- Region: **south of {abs(LAT_CUTOFF):.0f}S**",
                ]
            )
        )

        p_sie = _line_plot(
            sie_daily["date"],
            sie_daily["sea_ice_extent_million_km2"],
            "Antarctic Sea-Ice Extent (Daily)",
            "Date",
            "million km²",
        )

        if not era_idx.empty:
            p_t2m = _line_plot(era_idx["date"], era_idx["t2m_c"], "ERA5 Southern Ocean Mean 2m Temperature", "Date", "°C")
        else:
            p_t2m = _line_plot([], [], "ERA5 Southern Ocean Mean 2m Temperature (no data)", "Date", "°C")

        return pn.Column(card_md, pn.Row(p_sie, p_t2m))

    return pn.bind(_build, year=year_w, month=month_w)


def _sea_ice_tab():
    daily = _load_sie_daily()
    monthly = _load_sie_monthly()
    anom = _monthly_anomaly(monthly, "sea_ice_extent_million_km2")

    if daily.empty:
        return _empty_msg("No NSIDC SIE data found at data/processed/nsidc_sie_daily.csv")

    p_daily = _line_plot(daily["date"], daily["sea_ice_extent_million_km2"], "Daily Sea-Ice Extent", "Date", "million km²")

    # Annual cycle: climatology + recent years
    clim_mask = (anom["year"] >= BASELINE_START) & (anom["year"] <= BASELINE_END)
    clim_data = anom.loc[clim_mask] if clim_mask.any() else anom
    cycle = clim_data.groupby("month")["sea_ice_extent_million_km2"].mean()

    p_cycle = figure(height=320, sizing_mode="stretch_width", title="SIE Annual Cycle", tools="pan,wheel_zoom,box_zoom,reset,save")
    p_cycle.line(cycle.index, cycle.values, line_width=3, legend_label="Climatology")
    for y in sorted(anom["year"].unique())[-3:]:
        yd = anom[anom["year"] == y]
        p_cycle.line(yd["month"], yd["sea_ice_extent_million_km2"], line_width=2, alpha=0.8, legend_label=str(int(y)))
    p_cycle.xaxis.axis_label = "Month"
    p_cycle.yaxis.axis_label = "million km²"

    p_anom = _line_plot(anom["date"], anom["anomaly"], "Monthly SIE Anomaly", "Date", "million km²")

    return pn.Column(
        "## Sea Ice",
        pn.Row(p_daily),
        pn.Row(p_cycle, p_anom),
    )


def _atmosphere_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    var_w = pn.widgets.Select(name="ERA5 variable", options=["msl", "u10", "v10", "t2m"], value="t2m")
    mode_w = pn.widgets.RadioButtonGroup(name="Map", options=["Absolute", "Monthly anomaly"], value="Absolute")

    def _build(year: int, month: int, var: str, mode: str):
        ds = _era5_open(year, month)
        if ds is None:
            return _empty_msg(f"No ERA5 file for {year}-{month:02d}.")

        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        field = ds[var].isel(valid_time=0 if "valid_time" in ds[var].dims else 0)
        msl_field = ds["msl"].isel(valid_time=0 if "valid_time" in ds["msl"].dims else 0)

        vals = field.values.copy()
        msl_vals = msl_field.values.copy()

        if mode == "Monthly anomaly":
            clim_var = _era5_monthly_climatology(month, var)
            clim_msl = _era5_monthly_climatology(month, "msl")
            if clim_var is not None:
                vals = vals - clim_var[2]
            if clim_msl is not None:
                msl_vals = msl_vals - clim_msl[2]

        if var == "msl":
            vals = vals / 100.0
            label = "hPa" if mode == "Absolute" else "hPa anomaly"
        elif var == "t2m":
            if mode == "Absolute":
                vals = vals - 273.15
            # Temperature anomalies are identical in K and degC, so no offset here.
            label = "°C" if mode == "Absolute" else "°C anomaly"
        else:
            label = "m s^-1" if mode == "Absolute" else "m s^-1 anomaly"

        msl_hpa = msl_vals / 100.0

        lon2d, lat2d = np.meshgrid(ds[lon_name].values, ds[lat_name].values)
        map_palette = PALETTE_RED_BLUE if (var in {"u10", "v10"} or mode == "Monthly anomaly") else None
        map_symmetric = (var in {"u10", "v10"}) or (mode == "Monthly anomaly")

        contour2d = None
        contour_levels = None
        contour_label = None
        if var in {"t2m", "u10", "v10"}:
            contour2d = msl_hpa
            contour_levels = _nice_contour_levels(
                msl_hpa,
                symmetric=(mode == "Monthly anomaly"),
                n_levels=7,
                percentile=90.0 if mode == "Monthly anomaly" else 95.0,
            )
            contour_label = "MSLP (hPa)" if mode == "Absolute" else "MSLP anomaly (hPa)"

        title_suffix = "" if mode == "Absolute" else " anomaly"
        p_map = _geo_cartopy_plot(
            _to_lon180(lon2d),
            lat2d,
            vals,
            f"ERA5 {_month_name(month)} {year}: {var}{title_suffix}",
            label,
            palette=map_palette,
            symmetric=map_symmetric,
            contour2d=contour2d,
            contour_levels=contour_levels,
            contour_label=contour_label,
            anomaly_percentile=90.0 if mode == "Monthly anomaly" else 95.0,
        )

        idx = _era5_area_index()
        if idx.empty:
            p_idx = _line_plot([], [], "ERA5 Southern Ocean Index", "Date", "value")
            p_corr = _line_plot([], [], "SIE vs ERA5 correlation", "SIE anomaly", "ERA5 anomaly", x_datetime=False)
        else:
            col = "t2m_c" if var == "t2m" else ("msl_hpa" if var == "msl" else var)
            p_idx = _line_plot(idx["date"], idx[col], f"Southern Ocean mean {var}", "Date", col)

            sie = _monthly_anomaly(_load_sie_monthly(), "sea_ice_extent_million_km2")
            era = idx.copy()
            era["month"] = era["date"].dt.month
            era["year"] = era["date"].dt.year
            clim_mask = (era["year"] >= BASELINE_START) & (era["year"] <= BASELINE_END)
            era_clim = era.loc[clim_mask] if clim_mask.any() else era
            clim = era_clim.groupby("month")[col].mean()
            era["anom"] = era.apply(lambda r: r[col] - float(clim.loc[r["month"]]), axis=1)

            merged = pd.merge(sie[["date", "anomaly"]], era[["date", "anom"]], on="date", how="inner")
            p_corr = figure(height=320, sizing_mode="stretch_width", title=f"SIE anomaly vs {var} anomaly", tools="pan,wheel_zoom,box_zoom,reset,save")
            p_corr.scatter(merged["anomaly"], merged["anom"], size=6, alpha=0.6)
            p_corr.xaxis.axis_label = "SIE anomaly (million km²)"
            p_corr.yaxis.axis_label = f"{var} anomaly"

        ds.close()
        return pn.Column(pn.Row(var_w, mode_w), pn.Row(p_map), pn.Row(p_idx, p_corr))

    return pn.bind(_build, year=year_w, month=month_w, var=var_w, mode=mode_w)


def _sic_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    mode_w = pn.widgets.RadioButtonGroup(name="Map", options=["Absolute", "Monthly anomaly"], value="Absolute")

    def _build(year: int, month: int, mode: str):
        ds = _sic_open(year, month)
        if ds is None:
            return _empty_msg(f"No NSIDC SIC file for {year}-{month:02d}.")

        sic = ds["cdr_seaice_conc_monthly"].isel(time=0).values
        # G02202 monthly files are in polar stereographic projected x/y coordinates.
        if "longitude" in ds.variables and "latitude" in ds.variables:
            lon2d = ds["longitude"].values
            lat2d = ds["latitude"].values
        else:
            xx, yy = np.meshgrid(ds["x"].values, ds["y"].values)
            # EPSG:3412 (NSIDC SH polar stereographic) -> EPSG:4326
            transformer = Transformer.from_crs("EPSG:3412", "EPSG:4326", always_xy=True)
            lon2d, lat2d = transformer.transform(xx, yy)

        if mode == "Monthly anomaly":
            clim = _sic_climatology(month)
            plot_vals = (sic - clim.values) if clim is not None else np.full_like(sic, np.nan)
            map_palette = PALETTE_BLUE_RED
            map_symmetric = True
            map_label = "fraction anomaly"
            map_value_range = None
            map_mask_below = None
            title_suffix = " anomaly"
        else:
            plot_vals = sic  # mask_below=0.05 applied inside _geo_cartopy_plot
            map_palette = PALETTE_SIC_CONC
            map_symmetric = False
            map_label = "fraction"
            map_value_range = (0.05, 1.0)
            map_mask_below = 0.05
            title_suffix = ""

        # Build MSLP contour field from ERA5 on its native grid.
        contour2d = None
        contour_lon2d = None
        contour_lat2d = None
        contour_levels = None
        contour_label = None
        ds_era5 = _era5_open(year, month)
        if ds_era5 is not None:
            era_lat_name = "latitude" if "latitude" in ds_era5.coords else "lat"
            era_lon_name = "longitude" if "longitude" in ds_era5.coords else "lon"
            contour_lon2d, contour_lat2d = np.meshgrid(ds_era5[era_lon_name].values, ds_era5[era_lat_name].values)
            msl_abs = ds_era5["msl"].isel(valid_time=0 if "valid_time" in ds_era5["msl"].dims else 0).values
            if mode == "Monthly anomaly":
                clim_msl = _era5_monthly_climatology(month, "msl")
                if clim_msl is not None:
                    msl_abs = msl_abs - clim_msl[2]
                contour_label = "MSLP anomaly (hPa)"
                contour_levels = _nice_contour_levels(msl_abs / 100.0, symmetric=True, n_levels=7, percentile=90.0)
            else:
                contour_label = "MSLP (hPa)"
                contour_levels = _nice_contour_levels(msl_abs / 100.0, symmetric=False, n_levels=7, percentile=95.0)
            contour2d = msl_abs / 100.0
            ds_era5.close()

        p_map = _geo_cartopy_plot(
            _to_lon180(lon2d),
            lat2d,
            plot_vals,
            f"SIC{title_suffix} {_month_name(month)} {year}",
            map_label,
            apply_lat_cutoff=True,
            palette=map_palette,
            symmetric=map_symmetric,
            value_range=map_value_range,
            mask_below=map_mask_below,
            contour2d=contour2d,
            contour_lon2d=_to_lon180(contour_lon2d) if contour_lon2d is not None else None,
            contour_lat2d=contour_lat2d,
            contour_levels=contour_levels,
            contour_label=contour_label,
            anomaly_percentile=98.0 if mode == "Monthly anomaly" else 95.0,
            zoom_to_data=True,
        )
        ds.close()
        return pn.Column(pn.Row(mode_w), pn.Row(p_map))

    return pn.bind(_build, year=year_w, month=month_w, mode=mode_w)


def _ocean_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    var_w = pn.widgets.Select(name="ORAS5 variable", options={"Temperature": "votemper", "Salinity": "vosaline"}, value="votemper")
    region_w = pn.widgets.Select(name="Region", options=list(REGION_OPTIONS.keys()), value=f"Circumpolar south of {abs(LAT_CUTOFF):.0f}S")
    hov_mode_w = pn.widgets.RadioButtonGroup(name="Hovmoller", options=["Absolute", "Monthly anomaly"], value="Absolute")
    hov_shallow_w = pn.widgets.Checkbox(name="Zoom to upper 500 m", value=False)

    def _build(year: int, month: int, var: str, region_name: str, hov_mode: str, hov_shallow: bool):
        ds = _oras5_open(year, month, var)
        if ds is None:
            return _empty_msg(f"No ORAS5 archive/member for {year}-{month:02d} ({var}).")

        da = ds[var]
        surface = da.isel(time_counter=0, deptht=0)
        lat2d = ds["nav_lat"].values
        lon2d = ds["nav_lon"].values
        values = surface.values

        if var == "votemper":
            label = "°C"
            hov_palette = _sample_cmocean("thermal")
        else:
            label = "PSU"
            hov_palette = _sample_cmocean("haline")

        # Ocean map anomaly mode follows the Hovmoller mode toggle.
        map_vals = values.copy()
        map_palette = None
        map_symmetric = False
        map_label = label
        map_title_suffix = ""
        if hov_mode == "Monthly anomaly":
            clim_ocean = _oras5_surface_climatology(month, var)
            if clim_ocean is not None:
                map_vals = map_vals - clim_ocean[2]
            map_palette = PALETTE_RED_BLUE
            map_symmetric = True
            map_label = f"{label} anomaly"
            map_title_suffix = " anomaly"

        # Build MSLP contour field from ERA5 on its native grid.
        contour2d = None
        contour_lon2d = None
        contour_lat2d = None
        contour_levels = None
        contour_label = None
        ds_era5 = _era5_open(year, month)
        if ds_era5 is not None:
            era_lat_name = "latitude" if "latitude" in ds_era5.coords else "lat"
            era_lon_name = "longitude" if "longitude" in ds_era5.coords else "lon"
            contour_lon2d, contour_lat2d = np.meshgrid(ds_era5[era_lon_name].values, ds_era5[era_lat_name].values)
            msl_abs = ds_era5["msl"].isel(valid_time=0 if "valid_time" in ds_era5["msl"].dims else 0).values
            if hov_mode == "Monthly anomaly":
                clim_msl = _era5_monthly_climatology(month, "msl")
                if clim_msl is not None:
                    msl_abs = msl_abs - clim_msl[2]
                contour_label = "MSLP anomaly (hPa)"
                contour_levels = _nice_contour_levels(msl_abs / 100.0, symmetric=True, n_levels=7, percentile=90.0)
            else:
                contour_label = "MSLP (hPa)"
                contour_levels = _nice_contour_levels(msl_abs / 100.0, symmetric=False, n_levels=7, percentile=95.0)
            contour2d = msl_abs / 100.0
            ds_era5.close()

        reg_mask = _regional_mask(lat2d, lon2d, region_name)

        p_map = _geo_cartopy_plot(
            _to_lon180(lon2d),
            lat2d,
            map_vals,
            f"ORAS5 {var} surface{map_title_suffix} {_month_name(month)} {year} ({region_name})",
            map_label,
            palette=map_palette,
            symmetric=map_symmetric,
            region_name=region_name,
            contour2d=contour2d,
            contour_lon2d=_to_lon180(contour_lon2d) if contour_lon2d is not None else None,
            contour_lat2d=contour_lat2d,
            contour_levels=contour_levels,
            contour_label=contour_label,
            anomaly_percentile=90.0 if hov_mode == "Monthly anomaly" else 95.0,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = da.isel(time_counter=0).where(reg_mask).mean(dim=("x", "y"), skipna=True)

        p_profile = figure(
            height=420,
            sizing_mode="stretch_width",
            title=f"ORAS5 {var} vertical profile ({region_name})",
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )
        p_profile.line(profile.values, profile["deptht"].values, line_width=2)
        p_profile.y_range.flipped = True
        p_profile.xaxis.axis_label = label
        p_profile.yaxis.axis_label = "Depth (m)"

        hov = _oras5_hovmoller_data(var, region_name)
        if hov is None:
            p_hov = _empty_msg(f"No Hovmoller data available for {region_name} ({var}).")
        else:
            hov_times, hov_depths, hov_vals = hov
            hov_field = hov_vals.copy()
            hov_label = label
            hov_title_suffix = ""

            if hov_mode == "Monthly anomaly":
                month_index = pd.DatetimeIndex(hov_times.astype("datetime64[ns]")).month
                hov_anom = hov_vals.copy()
                for m in range(1, 13):
                    idx = month_index == m
                    if np.any(idx):
                        clim_m = np.nanmean(hov_vals[:, idx], axis=1, keepdims=True)
                        hov_anom[:, idx] = hov_vals[:, idx] - clim_m
                hov_field = hov_anom
                hov_label = f"{label} anomaly"
                hov_title_suffix = " anomaly"

            valid = np.isfinite(hov_field)
            if np.any(valid):
                if hov_mode == "Monthly anomaly":
                    lim = float(np.nanpercentile(np.abs(hov_field), 98))
                    lim = max(lim, 1e-6)
                    vmin, vmax = -lim, lim
                else:
                    vmin = float(np.nanpercentile(hov_field, 2))
                    vmax = float(np.nanpercentile(hov_field, 98))
            else:
                vmin, vmax = 0.0, 1.0
            if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmin, vmax):
                vmin, vmax = float(np.nanmin(hov_field)), float(np.nanmax(hov_field))
            if hov_mode == "Monthly anomaly":
                hov_palette = PALETTE_RED_BLUE

            mapper = LinearColorMapper(palette=hov_palette, low=vmin, high=vmax)
            t_ms = hov_times.astype("datetime64[ms]").astype(np.int64).astype(float)

            # Compute time cell edges (midpoints between adjacent steps)
            t_edges = np.empty(len(t_ms) + 1)
            if len(t_ms) > 1:
                t_edges[1:-1] = 0.5 * (t_ms[:-1] + t_ms[1:])
                half_dt0 = 0.5 * (t_ms[1] - t_ms[0])
                half_dt1 = 0.5 * (t_ms[-1] - t_ms[-2])
            else:
                half_dt0 = half_dt1 = 30.0 * 24.0 * 3600.0 * 1000.0
            t_edges[0] = t_ms[0] - half_dt0
            t_edges[-1] = t_ms[-1] + half_dt1

            # Compute depth cell edges (midpoints between adjacent levels)
            d = hov_depths.astype(float)
            d_edges = np.empty(len(d) + 1)
            d_edges[1:-1] = 0.5 * (d[:-1] + d[1:])
            d_edges[0] = d[0] - 0.5 * (d[1] - d[0]) if len(d) > 1 else d[0]
            d_edges[-1] = d[-1] + 0.5 * (d[-1] - d[-2]) if len(d) > 1 else d[-1] + 1.0
            d_edges = np.maximum(d_edges, 0.0)  # no negative depths

            # Build flat quad arrays: shape (N_depths * N_times,)
            N_d, N_t = hov_field.shape
            tops = np.repeat(d_edges[:-1], N_t)
            bots = np.repeat(d_edges[1:], N_t)
            lefts = np.tile(t_edges[:-1], N_d)
            rights = np.tile(t_edges[1:], N_d)
            flat_vals = hov_field.ravel().astype(float)

            y_bottom = min(float(d_edges[-1]), 500.0) if hov_shallow else float(d_edges[-1])
            p_hov = figure(
                height=420,
                sizing_mode="stretch_width",
                x_axis_type="datetime",
                y_range=(y_bottom, float(d_edges[0])),
                title=f"ORAS5 {var} Hovmoller{hov_title_suffix} ({region_name})",
                tools="pan,wheel_zoom,box_zoom,reset,save",
            )
            hov_src = ColumnDataSource(dict(
                top=tops, bottom=bots, left=lefts, right=rights, value=flat_vals
            ))
            p_hov.quad(
                top="top", bottom="bottom", left="left", right="right",
                fill_color={"field": "value", "transform": mapper},
                line_color=None,
                source=hov_src,
            )
            p_hov.xaxis.axis_label = "Time"
            p_hov.yaxis.axis_label = "Depth (m)"
            p_hov.add_layout(
                ColorBar(
                    color_mapper=mapper,
                    ticker=BasicTicker(desired_num_ticks=6),
                    formatter=PrintfTickFormatter(format="%.2f"),
                    title=hov_label,
                ),
                "right",
            )

        ds.close()
        return pn.Column(pn.Row(var_w, region_w, hov_mode_w, hov_shallow_w), pn.Row(p_map, p_profile), pn.Row(p_hov))

    return pn.bind(_build, year=year_w, month=month_w, var=var_w, region_name=region_w, hov_mode=hov_mode_w, hov_shallow=hov_shallow_w)


def _coupled_cartopy_plot(year: int, month: int, mode: str):
    """Single map: SST pcolormesh + SIC ice-edge/anomaly contours + MSLP contours."""
    # --- Load SST (ORAS5 surface) ---
    ds_oras = _oras5_open(year, month, "votemper")
    sst_lon2d = sst_lat2d = sst_vals = None
    if ds_oras is not None:
        sst_lon2d = _to_lon180(ds_oras["nav_lon"].values)
        sst_lat2d = ds_oras["nav_lat"].values
        sst_vals = ds_oras["votemper"].isel(time_counter=0, deptht=0).values
        if mode == "Monthly anomaly":
            clim_ocean = _oras5_surface_climatology(month, "votemper")
            if clim_ocean is not None:
                sst_vals = sst_vals - clim_ocean[2]
        ds_oras.close()

    # --- Load SIC (NSIDC) ---
    ds_sic = _sic_open(year, month)
    sic_lon2d = sic_lat2d = sic_vals = None
    sic_current = None
    sic_clim = None
    sic_x2d = None
    sic_y2d = None
    sic_src_crs = None
    if ds_sic is not None:
        sic_raw = ds_sic["cdr_seaice_conc_monthly"].isel(time=0).values
        sic_current = sic_raw
        if "x" in ds_sic.variables and "y" in ds_sic.variables:
            _sx, _sy = np.meshgrid(ds_sic["x"].values, ds_sic["y"].values)
            sic_x2d = _sx
            sic_y2d = _sy
            try:
                sic_src_crs = ccrs.epsg(3412)
            except Exception:
                sic_src_crs = None
        if "longitude" in ds_sic.variables and "latitude" in ds_sic.variables:
            sic_lon2d = _to_lon180(ds_sic["longitude"].values)
            sic_lat2d = ds_sic["latitude"].values
        else:
            xx = sic_x2d
            yy = sic_y2d
            if xx is None or yy is None:
                xx, yy = np.meshgrid(ds_sic["x"].values, ds_sic["y"].values)
            transformer = Transformer.from_crs("EPSG:3412", "EPSG:4326", always_xy=True)
            _sl, _sr = transformer.transform(xx, yy)
            sic_lon2d = _to_lon180(_sl)
            sic_lat2d = _sr
        if mode == "Monthly anomaly":
            clim_sic = _sic_climatology(month)
            sic_clim = clim_sic.values if clim_sic is not None else None
            sic_vals = (sic_raw - sic_clim) if sic_clim is not None else np.full_like(sic_raw, np.nan)
        else:
            sic_vals = sic_raw
        ds_sic.close()

    # --- Load MSLP (ERA5) ---
    ds_era5 = _era5_open(year, month)
    mslp_lon2d = mslp_lat2d = mslp_vals = None
    if ds_era5 is not None:
        era_lat_name = "latitude" if "latitude" in ds_era5.coords else "lat"
        era_lon_name = "longitude" if "longitude" in ds_era5.coords else "lon"
        _mlon_raw, _mlat = np.meshgrid(ds_era5[era_lon_name].values, ds_era5[era_lat_name].values)
        mslp_lon2d = _to_lon180(_mlon_raw)
        mslp_lat2d = _mlat
        msl_abs = ds_era5["msl"].isel(valid_time=0 if "valid_time" in ds_era5["msl"].dims else 0).values
        if mode == "Monthly anomaly":
            clim_msl = _era5_monthly_climatology(month, "msl")
            if clim_msl is not None:
                msl_abs = msl_abs - clim_msl[2]
        mslp_vals = msl_abs / 100.0
        ds_era5.close()

    # --- Build figure ---
    fig, ax = plt.subplots(
        1, 1, figsize=(8.0, 8.0),
        subplot_kw={"projection": ccrs.SouthPolarStereo()},
        constrained_layout=True,
    )
    _add_polar_background(ax, show_graticule=False)
    title_suffix = " anomaly" if mode == "Monthly anomaly" else ""
    ax.set_title(f"SST{title_suffix} + SIC + MSLP{title_suffix} — {_month_name(month)} {year}")

    mesh = None

    # SST pcolormesh
    if sst_lon2d is not None and sst_vals is not None:
        finite_sst = (
            np.isfinite(sst_lon2d) & np.isfinite(sst_lat2d)
            & np.isfinite(sst_vals) & (sst_lat2d <= LAT_CUTOFF)
        )
        sst_plot = np.where(finite_sst, sst_vals, np.nan)
        valid_sst = sst_plot[np.isfinite(sst_plot)]
        if mode == "Monthly anomaly":
            cmap_sst = _palette_to_cmap(PALETTE_RED_BLUE)
            lim = float(np.nanpercentile(np.abs(valid_sst), 98)) if valid_sst.size > 0 else 1.0
            lim = max(lim, 1e-6)
            vmin_sst, vmax_sst = -lim, lim
        else:
            cmap_sst = _palette_to_cmap(_sample_cmocean("thermal"))
            vmin_sst = float(np.nanpercentile(valid_sst, 2)) if valid_sst.size > 0 else -2.0
            vmax_sst = float(np.nanpercentile(valid_sst, 98)) if valid_sst.size > 0 else 20.0
        mesh = ax.pcolormesh(
            sst_lon2d, sst_lat2d, sst_plot,
            transform=ccrs.PlateCarree(),
            cmap=cmap_sst, vmin=vmin_sst, vmax=vmax_sst,
            shading="auto", zorder=2,
        )
        _zoom_to_data(ax, sst_lon2d, sst_lat2d, finite_sst)

    # SIC contour overlay
    if sic_lon2d is not None and sic_vals is not None:
        sic_finite = np.isfinite(sic_lon2d) & np.isfinite(sic_lat2d) & (sic_lat2d <= LAT_CUTOFF)
        try:
            is_rect_grid = (
                sic_lon2d.ndim == 2
                and sic_lat2d.ndim == 2
                and np.allclose(sic_lat2d, sic_lat2d[:, [0]], equal_nan=True)
                and np.allclose(sic_lon2d, sic_lon2d[[0], :], equal_nan=True)
            )

            def _draw_sic_15(field2d: np.ndarray, color: str, linestyle: str = "solid", lw: float = 2.0):
                field_plot = np.where(sic_finite & np.isfinite(field2d), field2d, np.nan)
                # Preferred path: contour on native NSIDC projected grid to avoid
                # longitude seam artefacts in curvilinear lon/lat representations.
                if sic_x2d is not None and sic_y2d is not None and sic_src_crs is not None:
                    return ax.contour(
                        sic_x2d, sic_y2d, field_plot,
                        levels=[0.15],
                        colors=[color], linewidths=lw,
                        linestyles=linestyle,
                        transform=sic_src_crs, zorder=6,
                    )
                if is_rect_grid:
                    lon1d = np.asarray(sic_lon2d[0, :], dtype=float)
                    lat1d = np.asarray(sic_lat2d[:, 0], dtype=float)
                    lon_wrap = np.mod(lon1d, 360.0)
                    order = np.argsort(lon_wrap)
                    vals_cyc, lon_cyc = add_cyclic_point(field_plot[:, order], coord=lon_wrap[order], axis=1)
                    lon2d_cyc, lat2d_cyc = np.meshgrid(lon_cyc, lat1d)
                    return ax.contour(
                        lon2d_cyc, lat2d_cyc, vals_cyc,
                        levels=[0.15],
                        colors=[color], linewidths=lw,
                        linestyles=linestyle,
                        transform=ccrs.PlateCarree(), zorder=6,
                    )
                # On curvilinear projected grids, break contours at the dateline seam
                # to prevent long artefact segments from wrapping across the map.
                lon_wrap = np.mod(sic_lon2d, 360.0)
                seam_jump = np.abs(np.diff(lon_wrap, axis=1)) > 180.0
                field_seam_safe = field_plot.copy()
                field_seam_safe[:, 1:][seam_jump] = np.nan
                field_seam_safe[:, :-1][seam_jump] = np.nan
                return ax.contour(
                    sic_lon2d, sic_lat2d, field_seam_safe,
                    levels=[0.15],
                    colors=[color], linewidths=lw,
                    linestyles=linestyle,
                    transform=ccrs.PlateCarree(), zorder=6,
                )

            if mode == "Absolute":
                # Ice edge at 15% as a white contour line
                cs_sic = _draw_sic_15(sic_vals, color="white", linestyle="solid", lw=2.0)
                ax.clabel(cs_sic, inline=True, fontsize=7, fmt={0.15: "ice edge"})
            else:
                # Two SIC contours only: climatology 15% and current month 15%.
                if sic_clim is not None:
                    _draw_sic_15(sic_clim, color="#FFD166", linestyle="solid", lw=2.1)
                if sic_current is not None:
                    _draw_sic_15(sic_current, color="white", linestyle="solid", lw=2.0)
        except Exception:
            pass

    # MSLP contours (seam-safe, ERA5 regular grid)
    if mslp_lon2d is not None and mslp_vals is not None:
        mslp_mask = (
            np.isfinite(mslp_lon2d) & np.isfinite(mslp_lat2d)
            & np.isfinite(mslp_vals) & (mslp_lat2d <= LAT_CUTOFF)
        )
        mslp_plot = np.where(mslp_mask, mslp_vals, np.nan)
        mslp_levels = _nice_contour_levels(
            mslp_plot,
            symmetric=(mode == "Monthly anomaly"),
            n_levels=7,
            percentile=90.0 if mode == "Monthly anomaly" else 95.0,
        )
        if mslp_levels.size > 0:
            lon1d = np.asarray(mslp_lon2d[0, :], dtype=float)
            lat1d = np.asarray(mslp_lat2d[:, 0], dtype=float)
            lon_wrap = np.mod(lon1d, 360.0)
            order = np.argsort(lon_wrap)
            try:
                vals_cyc, lon_cyc = add_cyclic_point(mslp_plot[:, order], coord=lon_wrap[order], axis=1)
                lon2d_cyc, lat2d_cyc = np.meshgrid(lon_cyc, lat1d)
                cs = ax.contour(
                    lon2d_cyc, lat2d_cyc, vals_cyc,
                    levels=mslp_levels,
                    colors="black", linewidths=0.8, alpha=0.75,
                    transform=ccrs.PlateCarree(), zorder=5,
                )
                ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")
            except Exception:
                pass

    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", fraction=0.045, pad=0.02)
        cbar.set_label("SST anomaly (°C)" if mode == "Monthly anomaly" else "SST (°C)")

    if mode == "Absolute":
        note = "White contour: SIC ice edge (15%) | Black contours: MSLP (hPa)"
    else:
        note = "White contour: SIC 15% current month | Yellow contour: SIC 15% climatology | Black: MSLP anomaly (hPa)"
    ax.text(
        0.01, 0.01, note,
        transform=ax.transAxes, fontsize=7.5, color="black",
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 2.5},
    )
    return pn.pane.Matplotlib(fig, tight=True, sizing_mode="stretch_width")


def _coupled_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    mode_w = pn.widgets.RadioButtonGroup(
        name="Map mode", options=["Absolute", "Monthly anomaly"], value="Absolute"
    )

    sie = _monthly_anomaly(_load_sie_monthly(), "sea_ice_extent_million_km2")
    era = _era5_area_index()
    if sie.empty or era.empty:
        return _empty_msg("Need both monthly SIE and ERA5 data for coupled diagnostics.")

    era2 = era.copy()
    era2["month"] = era2["date"].dt.month
    era2["year"] = era2["date"].dt.year
    clim_mask = (era2["year"] >= BASELINE_START) & (era2["year"] <= BASELINE_END)
    era_clim = era2.loc[clim_mask] if clim_mask.any() else era2
    clim = era_clim.groupby("month")["t2m_c"].mean()
    era2["t2m_anom"] = era2.apply(lambda r: r["t2m_c"] - float(clim.loc[r["month"]]), axis=1)

    merged = pd.merge(sie[["date", "anomaly"]], era2[["date", "t2m_anom"]], on="date", how="inner")

    p_dual = figure(
        height=320, sizing_mode="stretch_width", x_axis_type="datetime",
        title="SIE anomaly and ERA5 2m temperature anomaly",
    )
    p_dual.line(merged["date"], merged["anomaly"], line_width=2, color="navy", legend_label="SIE anomaly (million km²)")
    p_dual.line(merged["date"], merged["t2m_anom"], line_width=2, color="firebrick", legend_label="t2m anomaly (°C)")
    p_dual.legend.click_policy = "hide"
    p_dual.xaxis.axis_label = "Date"

    p_scatter = figure(
        height=320, sizing_mode="stretch_width",
        title="SIE anomaly vs ERA5 t2m anomaly",
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )
    p_scatter.scatter(merged["anomaly"], merged["t2m_anom"], size=7, alpha=0.6)
    p_scatter.xaxis.axis_label = "SIE anomaly (million km²)"
    p_scatter.yaxis.axis_label = "t2m anomaly (°C)"

    region_info = pn.pane.Markdown(
        f"ERA5 2m temperature and SIE averaged over: **circumpolar south of {abs(LAT_CUTOFF):.0f}°S** "
        f"(anomaly baseline: **{BASELINE_START}–{BASELINE_END}**)"
    )

    def _build(year: int, month: int, mode: str):
        p_map = _coupled_cartopy_plot(year, month, mode)
        return pn.Column(
            pn.Row(mode_w),
            region_info,
            pn.Row(p_map),
            pn.Row(p_dual, p_scatter),
        )

    return pn.bind(_build, year=year_w, month=month_w, mode=mode_w)


def _data_qa_tab():
    def _latest_file_and_mtime(files: list[Path]) -> tuple[str, str]:
        if not files:
            return "none", "n/a"
        latest = max(files, key=lambda p: p.stat().st_mtime)
        ts = pd.to_datetime(latest.stat().st_mtime, unit="s", utc=True).strftime("%Y-%m-%d %H:%M UTC")
        return latest.name, ts

    era5_files = sorted(ERA5_DIR.glob("era5_monthly_*.nc"))
    oras5_files = sorted(ORAS5_DIR.glob("oras5_monthly_*.nc"))
    sic_files = sorted(NSIDC_DIR.glob("sic_pss25_*.nc"))

    daily_sie_fp = PROCESSED_DIR / "nsidc_sie_daily.csv"
    monthly_sie_fp = PROCESSED_DIR / "nsidc_sie_monthly.csv"
    hov_cache_files = sorted(HOVMOLLER_CACHE_DIR.glob("oras5_hovmoller_*.npz"))

    era5_latest, era5_updated = _latest_file_and_mtime(era5_files)
    oras5_latest, oras5_updated = _latest_file_and_mtime(oras5_files)
    sic_latest, sic_updated = _latest_file_and_mtime(sic_files)
    hov_latest, hov_updated = _latest_file_and_mtime(hov_cache_files)

    rows = [
        {
            "dataset": "ERA5 reanalysis (ECMWF)",
            "local_store": "data/era5",
            "count": len(era5_files),
            "latest_file": era5_latest,
            "last_updated_utc": era5_updated,
        },
        {
            "dataset": "ORAS5 reanalysis (ECMWF)",
            "local_store": "data/oras5",
            "count": len(oras5_files),
            "latest_file": oras5_latest,
            "last_updated_utc": oras5_updated,
        },
        {
            "dataset": "NSIDC SIC G02202 v6",
            "local_store": "data/nsidc",
            "count": len(sic_files),
            "latest_file": sic_latest,
            "last_updated_utc": sic_updated,
        },
        {
            "dataset": "ORAS5 Hovmoller cache",
            "local_store": "data/processed/hovmoller_cache",
            "count": len(hov_cache_files),
            "latest_file": hov_latest,
            "last_updated_utc": hov_updated,
        },
    ]

    sie = _load_sie_daily()
    if not sie.empty:
        sie_status = f"SIE daily rows: {len(sie)} ({sie['date'].min().date()} to {sie['date'].max().date()})"
    else:
        sie_status = "SIE daily rows: 0"

    monthly_status = "missing"
    if monthly_sie_fp.exists():
        monthly_status = f"present ({monthly_sie_fp.name})"

    daily_status = "missing"
    if daily_sie_fp.exists():
        daily_status = f"present ({daily_sie_fp.name})"

    source_md = pn.pane.Markdown(
        "\n".join(
            [
                "## Data & QA",
                "### Data Sources",
                "- **ERA5 (ECMWF CDS)**: atmospheric reanalysis single-level monthly means (MSLP, 10 m winds, 2 m temperature).",
                "- **ORAS5 (ECMWF CDS)**: ocean reanalysis monthly 3D potential temperature and salinity archives.",
                "- **NSIDC G02135 v4**: Antarctic daily sea-ice extent CSV used for time-series diagnostics.",
                "- **NSIDC G02202 v6**: monthly gridded sea-ice concentration NetCDF used for SIC map diagnostics.",
                "",
                "### When And How Data Are Obtained",
                "- ERA5/ORAS5 downloads are requested via `scripts/download_ecmwf.py` using `ecmwf-datastores-client` and CDS credentials.",
                "- Default ECMWF behaviour downloads the **previous calendar month** unless `--start YYYYMM --end YYYYMM` is provided.",
                "- NSIDC daily SIE is downloaded and standardized via `scripts/download_nsidc_sie.py` to `data/processed/nsidc_sie_daily.csv`.",
                "- NSIDC SIC is downloaded via `scripts/download_nsidc_sic.py` (latest by default, or full archive with `--all`).",
                "",
                "### Processing Pipeline",
                "1. Acquire source files using download scripts in `scripts/`.",
                "2. Run `scripts/run_pipeline.py` to generate monthly SIE and refresh dashboard intermediates.",
                "3. ORAS5 monthly archives are unpacked on demand and used to precompute Hovmoller caches in `data/processed/hovmoller_cache`.",
                "4. Dashboard tabs compute climatologies/anomalies at render time using baseline years from config.",
                "",
                "### Current Processed-Data Status",
                f"- Daily SIE file: **{daily_status}**",
                f"- Monthly SIE file: **{monthly_status}**",
                f"- {sie_status}",
                f"- Climatology baseline configured: **{BASELINE_START}–{BASELINE_END}**",
                f"- Plotting domain: **south of {abs(LAT_CUTOFF):.0f}°S**",
            ]
        )
    )

    table_df = pd.DataFrame(rows)
    try:
        table = pn.widgets.Tabulator(
            table_df,
            pagination="local",
            page_size=10,
            disabled=True,
            sizing_mode="stretch_width",
        )
    except Exception:
        # Fallback keeps the tab usable even if Tabulator JS fails to initialize.
        table = pn.pane.DataFrame(table_df, sizing_mode="stretch_width", height=280)
    return pn.Column(source_md, table)


def build_dashboard() -> pn.template.FastListTemplate:
    era_keys = sorted(_list_era5_files().keys())
    if era_keys:
        y_min = min(y for y, _ in era_keys)
        y_max = max(y for y, _ in era_keys)
        default_y, default_m = era_keys[-1]
    else:
        y_min = BASELINE_START
        y_max = BASELINE_END
        default_y, default_m = BASELINE_END, 1

    year_w = pn.widgets.IntSlider(name="Year", start=y_min, end=y_max, value=default_y, step=1)
    month_w = pn.widgets.IntSlider(name="Month", start=1, end=12, value=default_m, step=1)

    # Use throttled slider values so expensive plots only refresh after drag release.
    year_binding = year_w.param.value_throttled
    month_binding = month_w.param.value_throttled

    sidebar = pn.Column(
        "## Controls",
        year_w,
        month_w,
        pn.pane.Markdown(
            "\n".join(
                [
                    f"- Baseline: **{BASELINE_START}–{BASELINE_END}**",
                    f"- Region: **south of {abs(LAT_CUTOFF):.0f}S**",
                ]
            )
        ),
    )

    tabs = pn.Tabs(
        ("Overview", _overview_tab(year_binding, month_binding)),
        ("Sea Ice", _sea_ice_tab()),
        ("Atmosphere", _atmosphere_tab(year_binding, month_binding)),
        ("SIC Maps", _sic_tab(year_binding, month_binding)),
        ("Ocean", _ocean_tab(year_binding, month_binding)),
        ("Coupled", _coupled_tab(year_binding, month_binding)),
        ("Data & QA", _data_qa_tab()),
        dynamic=True,
    )

    return pn.template.FastListTemplate(
        title="Ocean and Sea-Ice Dashboard",
        sidebar=[sidebar],
        main=[tabs],
        accent_base_color="#0A6A88",
        header_background="#0B4F6C",
        theme_toggle=False,
    )


app = build_dashboard()
app.servable()
