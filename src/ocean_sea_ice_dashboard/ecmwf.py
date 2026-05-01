from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ecmwf.datastores import Client


_ECMWF_API_RC = Path.home() / ".ecmwfapirc"
# CDS API URL used by ecmwf-datastores-client (ERA5 / ORAS5 via Copernicus CDS)
_CDS_URL = "https://cds.climate.copernicus.eu/api"


def _make_client() -> Client:
    """Instantiate ecmwf.datastores Client.

    Credentials are read, in order, from:
    1. ~/.ecmwfapirc  (JSON with 'key' and optionally 'url')
    2. ~/.ecmwfdatastoresrc  (YAML read automatically by Client)
    3. ECMWF_DATASTORES_URL / ECMWF_DATASTORES_KEY environment variables

    The ~/.ecmwfapirc format is::

        {"url": "https://cds.climate.copernicus.eu/api", "key": "<your-uid>:<your-api-key>"}
    """
    if _ECMWF_API_RC.exists():
        with _ECMWF_API_RC.open() as fh:
            rc = json.load(fh)
        key = rc.get("key", "")
        # ~/.ecmwfapirc may contain a legacy ECMWF API URL; always use the CDS endpoint.
        url = _CDS_URL
        return Client(url=url, key=key)
    # Fall back to ~/.ecmwfdatastoresrc or environment variables.
    return Client()


@dataclass
class ECMWFRequest:
    collection_id: str
    request: dict[str, Any]
    target: Path


def _year_month_sequence(start: date, end: date) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return out


def build_era5_request(
    *,
    collection_id: str,
    variables: list[str],
    year: int,
    month: int,
    product: str,
    output_format: str,
    download_format: str,
    target_dir: Path,
) -> ECMWFRequest:
    req: dict[str, Any] = {
        "variable": variables,
        "year": [f"{year:04d}"],
        "month": [f"{month:02d}"],
        "data_format": output_format,
        "download_format": download_format,
    }

    if "daily" in collection_id or product == "daily":
        req.update(
            {
                "daily_statistic": "daily_mean",
                "time_zone": "UTC+00:00",
                "frequency": "1_hourly",
            }
        )
    else:
        req["product_type"] = ["monthly_averaged_reanalysis"]
        req["time"] = ["00:00"]

    target = target_dir / f"era5_{product}_{year:04d}{month:02d}.nc"
    return ECMWFRequest(collection_id=collection_id, request=req, target=target)


def build_oras5_request(
    *,
    collection_id: str,
    variables: list[str],
    year: int,
    month: int,
    output_format: str,
    download_format: str,
    target_dir: Path,
) -> ECMWFRequest:
    req = {
        "variable": variables,
        "year": [f"{year:04d}"],
        "month": [f"{month:02d}"],
        "product_type": ["consolidated"],
        "data_format": output_format,
        "download_format": download_format,
    }

    target = target_dir / f"oras5_monthly_{year:04d}{month:02d}.nc"
    return ECMWFRequest(collection_id=collection_id, request=req, target=target)


def retrieve_many(requests: list[ECMWFRequest]) -> list[Path]:
    client = _make_client()
    downloaded: list[Path] = []

    for req in requests:
        req.target.parent.mkdir(parents=True, exist_ok=True)
        client.retrieve(req.collection_id, req.request, target=str(req.target))
        downloaded.append(req.target)

    return downloaded


def build_requests(
    *,
    dataset: str,
    product: str,
    dataset_config: dict[str, Any],
    start: date,
    end: date,
    target_dir: Path,
) -> list[ECMWFRequest]:
    requests: list[ECMWFRequest] = []

    for year, month in _year_month_sequence(start, end):
        if dataset == "era5":
            collection_id = (
                dataset_config["collection_id_daily"]
                if product == "daily"
                else dataset_config["collection_id_monthly"]
            )
            requests.append(
                build_era5_request(
                    collection_id=collection_id,
                    variables=dataset_config["variables"],
                    year=year,
                    month=month,
                    product=product,
                    output_format=dataset_config["output_format"],
                    download_format=dataset_config["download_format"],
                    target_dir=target_dir,
                )
            )
        elif dataset == "oras5":
            requests.append(
                build_oras5_request(
                    collection_id=dataset_config["collection_id_monthly"],
                    variables=dataset_config["variables"],
                    year=year,
                    month=month,
                    output_format=dataset_config["output_format"],
                    download_format=dataset_config["download_format"],
                    target_dir=target_dir,
                )
            )
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

    return requests
