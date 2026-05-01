from __future__ import annotations

from pathlib import Path

import pandas as pd
import pooch


def download_sie_csv(url: str, filename: str, target_dir: str | Path) -> Path:
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    local_file = pooch.retrieve(url=url, known_hash=None, path=target_path, fname=filename)
    return Path(local_file)


def load_sie_dataframe(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skipinitialspace=True, skiprows=[1])
    date_col = pd.to_datetime(df[["Year", "Month", "Day"]])
    df["date"] = date_col
    df = df.set_index("date").sort_index()

    # Standardize expected extent column naming across product updates.
    extent_column = "Extent"
    if extent_column not in df.columns:
        candidates = [c for c in df.columns if "extent" in c.lower()]
        if not candidates:
            raise ValueError("No sea-ice extent column found in NSIDC file")
        extent_column = candidates[0]

    out = df[[extent_column]].rename(columns={extent_column: "sea_ice_extent_million_km2"})
    return out


def write_processed_sie(df: pd.DataFrame, processed_dir: str | Path) -> Path:
    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    out_file = processed_path / "nsidc_sie_daily.csv"
    df.to_csv(out_file, index=True)
    return out_file
