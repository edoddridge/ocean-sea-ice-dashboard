from __future__ import annotations

import calendar
import re
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
from pyproj import Transformer
import xarray as xr
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper
from bokeh.palettes import Turbo256
from bokeh.plotting import figure

from ocean_sea_ice_dashboard.config import load_config

pn.extension(sizing_mode="stretch_width")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ERA5_DIR = DATA / "era5"
ORAS5_DIR = DATA / "oras5"
NSIDC_DIR = DATA / "nsidc"
PROCESSED_DIR = DATA / "processed"
ORAS5_CACHE_DIR = PROCESSED_DIR / "oras5_cache"

cfg = load_config(ROOT / "config" / "datasets.yaml")
BASELINE_START = int(cfg["climatology"]["baseline_start"])
BASELINE_END = int(cfg["climatology"]["baseline_end"])
LAT_CUTOFF = float(cfg["project"]["region"]["north_boundary_latitude"])

# Geographic <-> projected transforms used for Antarctica-centred map views.
_LL_TO_PS = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)


def _month_name(month: int) -> str:
    return calendar.month_abbr[int(month)]


def _to_lon180(lon: np.ndarray) -> np.ndarray:
    out = lon.copy()
    out = np.where(out > 180.0, out - 360.0, out)
    return out


def _empty_msg(msg: str) -> pn.pane.Markdown:
    return pn.pane.Markdown(f"**{msg}**")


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


def _geo_scatter_plot(lon, lat, val, title: str, cbar_label: str, apply_lat_cutoff: bool = True):
    finite = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(val)
    if apply_lat_cutoff:
        finite &= lat <= LAT_CUTOFF
    if finite.sum() == 0:
        return _line_plot([], [], f"{title} (no valid data)", "x (km)", "y (km)", x_datetime=False)

    lon = lon[finite]
    lat = lat[finite]
    val = val[finite]
    x_m, y_m = _LL_TO_PS.transform(lon, lat)

    # Decimate dense grids for browser performance.
    stride = max(1, int(np.sqrt(len(val) / 15000)))
    lon = lon[::stride]
    lat = lat[::stride]
    x_km = (x_m[::stride]) / 1000.0
    y_km = (y_m[::stride]) / 1000.0
    val = val[::stride]

    mapper = LinearColorMapper(palette=Turbo256, low=float(np.nanpercentile(val, 2)), high=float(np.nanpercentile(val, 98)))

    source = ColumnDataSource(data={"x": x_km, "y": y_km, "lon": lon, "lat": lat, "val": val})
    p = figure(
        height=420,
        sizing_mode="stretch_width",
        title=title,
        tools="pan,wheel_zoom,box_zoom,reset,save",
        x_axis_label="Polar stereographic x (km)",
        y_axis_label="Polar stereographic y (km)",
        match_aspect=True,
    )
    p.scatter("x", "y", source=source, size=4, alpha=0.7, line_alpha=0, color={"field": "val", "transform": mapper})
    p.add_tools(HoverTool(tooltips=[("lon", "@lon{0.00}"), ("lat", "@lat{0.00}"), (cbar_label, "@val{0.000}")]))
    return p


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
    files = [fp for (yy, mm), fp in _list_sic_files().items() if mm == month]
    if not files:
        return None
    arrays = []
    for fp in files:
        ds = xr.open_dataset(fp)
        arrays.append(ds["cdr_seaice_conc_monthly"].isel(time=0))
        ds.close()
    return xr.concat(arrays, dim="sample").mean(dim="sample")


def _extract_oras5_member(archive: Path, prefix: str) -> Path | None:
    ORAS5_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stem_cache = ORAS5_CACHE_DIR / archive.stem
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

    def _build(year: int, month: int, var: str):
        ds = _era5_open(year, month)
        if ds is None:
            return _empty_msg(f"No ERA5 file for {year}-{month:02d}.")

        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        field = ds[var].isel(valid_time=0 if "valid_time" in ds[var].dims else 0)

        vals = field.values.copy()
        if var == "msl":
            vals = vals / 100.0
            label = "hPa"
        elif var == "t2m":
            vals = vals - 273.15
            label = "°C"
        else:
            label = "m s^-1"

        lon2d, lat2d = np.meshgrid(ds[lon_name].values, ds[lat_name].values)
        p_map = _geo_scatter_plot(_to_lon180(lon2d.ravel()), lat2d.ravel(), vals.ravel(), f"ERA5 {_month_name(month)} {year}: {var}", label)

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
        return pn.Column(pn.Row(var_w), pn.Row(p_map), pn.Row(p_idx, p_corr))

    return pn.bind(_build, year=year_w, month=month_w, var=var_w)


def _sic_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    def _build(year: int, month: int):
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

        clim = _sic_climatology(month)
        if clim is not None:
            anom = sic - clim.values
        else:
            anom = np.full_like(sic, np.nan)

        p_sic = _geo_scatter_plot(
            _to_lon180(lon2d.ravel()),
            lat2d.ravel(),
            sic.ravel(),
            f"SIC {_month_name(month)} {year}",
            "fraction",
            apply_lat_cutoff=True,
        )
        p_anom = _geo_scatter_plot(
            _to_lon180(lon2d.ravel()),
            lat2d.ravel(),
            anom.ravel(),
            f"SIC anomaly {_month_name(month)} {year}",
            "fraction",
            apply_lat_cutoff=True,
        )
        ds.close()
        return pn.Column(pn.Row(p_sic, p_anom))

    return pn.bind(_build, year=year_w, month=month_w)


def _ocean_tab(year_w: pn.widgets.IntSlider, month_w: pn.widgets.IntSlider):
    var_w = pn.widgets.Select(name="ORAS5 variable", options={"Temperature": "votemper", "Salinity": "vosaline"}, value="votemper")

    def _build(year: int, month: int, var: str):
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
        else:
            label = "PSU"

        p_map = _geo_scatter_plot(_to_lon180(lon2d.ravel()), lat2d.ravel(), values.ravel(), f"ORAS5 {var} surface {_month_name(month)} {year}", label)

        mask = ds["nav_lat"] <= LAT_CUTOFF
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profile = da.isel(time_counter=0).where(mask).mean(dim=("x", "y"), skipna=True)

        p_profile = figure(height=420, sizing_mode="stretch_width", title=f"ORAS5 {var} vertical profile (south of {abs(LAT_CUTOFF):.0f}S)", tools="pan,wheel_zoom,box_zoom,reset,save")
        p_profile.line(profile.values, profile["deptht"].values, line_width=2)
        p_profile.y_range.flipped = True
        p_profile.xaxis.axis_label = label
        p_profile.yaxis.axis_label = "Depth (m)"

        ds.close()
        return pn.Column(pn.Row(var_w), pn.Row(p_map, p_profile))

    return pn.bind(_build, year=year_w, month=month_w, var=var_w)


def _coupled_tab():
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

    p_dual = figure(height=320, sizing_mode="stretch_width", x_axis_type="datetime", title="SIE anomaly and ERA5 t2m anomaly")
    p_dual.line(merged["date"], merged["anomaly"], line_width=2, color="navy", legend_label="SIE anomaly")
    p_dual.line(merged["date"], merged["t2m_anom"], line_width=2, color="firebrick", legend_label="t2m anomaly")
    p_dual.legend.click_policy = "hide"

    p_scatter = figure(height=320, sizing_mode="stretch_width", title="SIE anomaly vs ERA5 t2m anomaly", tools="pan,wheel_zoom,box_zoom,reset,save")
    p_scatter.scatter(merged["anomaly"], merged["t2m_anom"], size=7, alpha=0.6)
    p_scatter.xaxis.axis_label = "SIE anomaly (million km²)"
    p_scatter.yaxis.axis_label = "t2m anomaly (°C)"

    return pn.Column(pn.Row(p_dual, p_scatter))


def _data_qa_tab():
    rows = []
    for name, path, pattern in [
        ("ERA5 monthly", ERA5_DIR, "era5_monthly_*.nc"),
        ("ORAS5 monthly archives", ORAS5_DIR, "oras5_monthly_*.nc"),
        ("NSIDC SIC monthly", NSIDC_DIR, "sic_pss25_*.nc"),
    ]:
        files = sorted(path.glob(pattern))
        latest = files[-1].name if files else "none"
        rows.append({"dataset": name, "count": len(files), "latest_file": latest})

    sie = _load_sie_daily()
    if not sie.empty:
        sie_status = f"SIE daily rows: {len(sie)} ({sie['date'].min().date()} to {sie['date'].max().date()})"
    else:
        sie_status = "SIE daily rows: 0"

    table = pn.widgets.Tabulator(pd.DataFrame(rows), pagination="local", page_size=10, disabled=True, sizing_mode="stretch_width")
    return pn.Column("## Data & QA", pn.pane.Markdown(f"- {sie_status}"), table)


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
        ("Overview", _overview_tab(year_w, month_w)),
        ("Sea Ice", _sea_ice_tab()),
        ("Atmosphere", _atmosphere_tab(year_w, month_w)),
        ("SIC Maps", _sic_tab(year_w, month_w)),
        ("Ocean", _ocean_tab(year_w, month_w)),
        ("Coupled", _coupled_tab()),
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
