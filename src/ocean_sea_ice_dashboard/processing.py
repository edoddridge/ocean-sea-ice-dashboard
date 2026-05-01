from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def monthly_from_daily_sie(daily_csv: str | Path, output_dir: str | Path) -> Path:
    df = pd.read_csv(daily_csv, parse_dates=["date"]).set_index("date")
    monthly = df.resample("MS").mean(numeric_only=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nsidc_sie_monthly.csv"
    monthly.to_csv(out_path, index=True)
    return out_path


def generate_dashboard_placeholder_fields(output_dir: str | Path) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic Southern Ocean field used to make the dashboard runnable before heavy reanalysis ingestion.
    lats = np.linspace(-90.0, -40.0, 100)
    lons = np.linspace(0.0, 360.0, 180, endpoint=False)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")

    values = (
        980.0
        + 20.0 * np.cos(np.deg2rad(lat_grid + 70.0))
        + 5.0 * np.sin(np.deg2rad(lon_grid * 2.0))
    )

    flat = pd.DataFrame(
        {
            "lat": lat_grid.ravel(),
            "lon": lon_grid.ravel(),
            "value": values.ravel(),
            "variable": "mean_sea_level_pressure",
            "source": "placeholder",
        }
    )

    out_path = out_dir / "map_placeholder.csv"
    flat.to_csv(out_path, index=False)
    return out_path
