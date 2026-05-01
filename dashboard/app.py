from __future__ import annotations

from pathlib import Path

import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, LinearColorMapper
from bokeh.palettes import Viridis256
from bokeh.plotting import figure

pn.extension()

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def _load_sie_daily() -> pd.DataFrame:
    path = PROCESSED / "nsidc_sie_daily.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "sea_ice_extent_million_km2"])

    df = pd.read_csv(path, parse_dates=["date"])
    return df


def _load_map_placeholder() -> pd.DataFrame:
    path = PROCESSED / "map_placeholder.csv"
    if not path.exists():
        return pd.DataFrame(columns=["lat", "lon", "value", "variable", "source"])
    return pd.read_csv(path)


def make_timeseries_plot(df: pd.DataFrame):
    p = figure(
        height=350,
        width=900,
        x_axis_type="datetime",
        title="NSIDC Antarctic Sea-Ice Extent (Daily)",
        x_axis_label="Date",
        y_axis_label="Extent (million km^2)",
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )

    if not df.empty:
        source = ColumnDataSource(df)
        p.line("date", "sea_ice_extent_million_km2", source=source, line_width=2)
    return p


def make_map_plot(df: pd.DataFrame):
    p = figure(
        height=500,
        width=900,
        title="Southern Ocean Map View (lat <= -40)",
        x_axis_label="Longitude",
        y_axis_label="Latitude",
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )

    if not df.empty:
        df = df[df["lat"] <= -40.0].copy()
        source = ColumnDataSource(df)
        mapper = LinearColorMapper(palette=Viridis256, low=df["value"].min(), high=df["value"].max())
        p.circle(
            "lon",
            "lat",
            source=source,
            size=4,
            color={"field": "value", "transform": mapper},
            alpha=0.8,
            line_alpha=0,
        )

    return p


def build_dashboard() -> pn.Column:
    daily_df = _load_sie_daily()
    map_df = _load_map_placeholder()

    summary = pn.pane.Markdown(
        "\n".join(
            [
                "## Ocean and Sea-Ice Dashboard",
                "- Region: Antarctica + Southern Ocean",
                "- Northern boundary: 40S",
                "- Daily: lightweight timeseries",
                "- Monthly: all other diagnostics",
            ]
        )
    )

    map_plot = make_map_plot(map_df)
    ts_plot = make_timeseries_plot(daily_df)

    tabs = pn.Tabs(
        ("Map", pn.pane.Bokeh(map_plot)),
        ("Timeseries", pn.pane.Bokeh(ts_plot)),
    )

    return pn.Column(summary, tabs)


app = build_dashboard()
app.servable(title="Ocean and Sea-Ice Dashboard")
