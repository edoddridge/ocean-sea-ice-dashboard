from __future__ import annotations

import hashlib
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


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


def _to_lon180(lon: np.ndarray) -> np.ndarray:
    return np.where(lon > 180.0, lon - 360.0, lon)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _list_oras5_archives(oras5_dir: Path) -> dict[tuple[int, int], Path]:
    out: dict[tuple[int, int], Path] = {}
    for fp in sorted(oras5_dir.glob("oras5_monthly_*.nc")):
        m = re.search(r"(\d{4})(\d{2})", fp.stem)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = fp
    return out


def _oras5_archive_signature(archives: dict[tuple[int, int], Path]) -> str:
    h = hashlib.sha256()
    for key, fp in sorted(archives.items()):
        stat = fp.stat()
        h.update(str(key).encode("utf-8"))
        h.update(fp.name.encode("utf-8"))
        h.update(str(stat.st_size).encode("utf-8"))
        h.update(str(stat.st_mtime_ns).encode("utf-8"))
    return h.hexdigest()


def _region_options(lat_cutoff: float) -> dict[str, dict[str, float]]:
    return {
        f"Circumpolar south of {abs(lat_cutoff):.0f}S": {"lat_max": lat_cutoff, "lon_min": -180.0, "lon_max": 180.0},
        "Weddell Sea": {"lat_max": -50.0, "lon_min": -60.0, "lon_max": 20.0},
        "Indian Sector": {"lat_max": -50.0, "lon_min": 20.0, "lon_max": 90.0},
        "Pacific Sector": {"lat_max": -50.0, "lon_min": 90.0, "lon_max": 160.0},
        "Ross Sea": {"lat_max": -50.0, "lon_min": 160.0, "lon_max": -130.0},
        "Amundsen-Bellingshausen": {"lat_max": -50.0, "lon_min": -130.0, "lon_max": -60.0},
    }


def _regional_mask(lat2d: np.ndarray, lon2d: np.ndarray, spec: dict[str, float]) -> np.ndarray:
    lon = _to_lon180(lon2d)
    lat_ok = lat2d <= spec["lat_max"]
    lon_min = spec["lon_min"]
    lon_max = spec["lon_max"]
    if lon_min <= lon_max:
        lon_ok = (lon >= lon_min) & (lon <= lon_max)
    else:
        lon_ok = (lon >= lon_min) | (lon <= lon_max)
    return lat_ok & lon_ok


def _extract_oras5_member_to_temp(archive: Path, prefix: str, work_dir: Path) -> Path | None:
    stem_cache = work_dir / archive.stem
    stem_cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        member = next((nm for nm in zf.namelist() if nm.startswith(prefix) and nm.endswith(".nc")), None)
        if member is None:
            return None
        out = stem_cache / Path(member).name
        if not out.exists():
            zf.extract(member, stem_cache)
        return out


def precompute_oras5_hovmoller_cache(cfg: dict[str, Any]) -> tuple[int, int]:
    """Precompute and persist ORAS5 Hovmoller caches used by the dashboard.

    Returns
    -------
    tuple[int, int]
        (updated_count, skipped_count)
    """
    oras5_dir = Path(cfg["paths"]["oras5"])
    processed_dir = Path(cfg["paths"]["processed"])
    hov_cache_dir = processed_dir / "hovmoller_cache"
    hov_cache_dir.mkdir(parents=True, exist_ok=True)

    lat_cutoff = float(cfg["project"]["region"]["north_boundary_latitude"])
    regions = _region_options(lat_cutoff)
    archives = _list_oras5_archives(oras5_dir)
    if not archives:
        return (0, 0)

    signature = _oras5_archive_signature(archives)
    updated = 0
    skipped = 0

    with tempfile.TemporaryDirectory(prefix="ocean_sea_ice_oras5_precompute_") as tmp:
        tmp_path = Path(tmp)
        for variable, prefix in (("votemper", "votemper"), ("vosaline", "vosaline")):
            for region_name, spec in regions.items():
                cache_path = hov_cache_dir / f"oras5_hovmoller_{variable}_{_slugify(region_name)}.npz"

                if cache_path.exists():
                    try:
                        with np.load(cache_path, allow_pickle=False) as cached:
                            if str(cached["signature"].item()) == signature:
                                skipped += 1
                                continue
                    except Exception:
                        pass

                times: list[np.datetime64] = []
                profiles: list[np.ndarray] = []
                depths: np.ndarray | None = None

                for (year, month), archive in sorted(archives.items()):
                    nc_path = _extract_oras5_member_to_temp(archive, prefix, tmp_path)
                    if nc_path is None:
                        continue

                    ds = xr.open_dataset(nc_path)
                    da = ds[variable].isel(time_counter=0)
                    lat2d = ds["nav_lat"].values
                    lon2d = ds["nav_lon"].values
                    mask = _regional_mask(lat2d, lon2d, spec)

                    prof = da.where(mask).mean(dim=("x", "y"), skipna=True)
                    if depths is None:
                        depths = np.asarray(prof["deptht"].values, dtype=float)

                    profiles.append(np.asarray(prof.values, dtype=float))
                    times.append(np.datetime64(pd.Timestamp(year=year, month=month, day=1)))
                    ds.close()

                if not profiles or depths is None:
                    continue

                values = np.stack(profiles, axis=0).T.astype(np.float32)
                np.savez_compressed(
                    cache_path,
                    times=np.array(times),
                    depths=depths,
                    values=values,
                    signature=np.array(signature),
                )
                updated += 1

    return (updated, skipped)
