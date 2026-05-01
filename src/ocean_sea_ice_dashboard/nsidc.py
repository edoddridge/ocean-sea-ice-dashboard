from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import pooch
import requests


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


def list_remote_netcdf_files(base_url: str) -> list[str]:
    """Return sorted NetCDF file URLs from a directory-style NSIDC HTTP listing."""
    candidates = [base_url]
    # Handle legacy configuration that omits the dataset version suffix.
    if "G02202/south/monthly" in base_url:
        candidates.append(base_url.replace("G02202/south/monthly", "G02202_V6/south/monthly"))

    response = None
    last_error: Exception | None = None
    for url in candidates:
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            base_url = url
            break
        except requests.HTTPError as exc:
            last_error = exc
            continue

    if response is None:
        raise RuntimeError(
            f"Could not access NSIDC listing URL: {base_url}. "
            "For G02202 v6 monthly SIC, expected path resembles "
            "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/south/monthly/."
        ) from last_error

    hrefs = re.findall(r'href=["\']([^"\']+\.nc)["\']', response.text, flags=re.IGNORECASE)
    urls = []
    for href in hrefs:
        url = urljoin(base_url if base_url.endswith("/") else f"{base_url}/", href)
        if url.lower().endswith(".nc"):
            urls.append(url)

    return sorted(set(urls))


def _filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    return Path(parsed.path).name


def download_sic_netcdf_file(url: str, target_dir: str | Path) -> Path:
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    fname = _filename_from_url(url)
    local_file = pooch.retrieve(url=url, known_hash=None, path=target_path, fname=fname)
    return Path(local_file)
