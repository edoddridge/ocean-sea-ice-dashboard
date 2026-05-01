# Ocean and Sea-Ice Dashboard

Repository for downloading, processing, plotting, and interactively displaying ocean and Antarctic sea-ice diagnostics using:

- ERA5 atmospheric reanalysis (ECMWF)
- ORAS5 ocean reanalysis (ECMWF)
- NSIDC sea-ice extent (G02202 v6)
- Panel + Bokeh dashboard
- Python and NCL plotting workflows

## Scope

- Geographic plotting focus: Antarctica and the Southern Ocean
- Map projection target: polar stereographic (Southern Hemisphere)
- Northern map boundary: 40S
- Data domain: retain global fields in storage; subset to Southern Ocean at plotting time
- Temporal setup:
  - daily products for lightweight timeseries
  - monthly products for all other diagnostics

## Directory layout

- `config/`: dataset and dashboard configuration
- `scripts/`: command-line entry points for download and orchestration
- `src/ocean_sea_ice_dashboard/`: reusable Python package modules
- `dashboard/`: Panel+Bokeh dashboard app
- `ncl/`: NCL integration notes and wrappers
- `external/`: external plotting repositories/submodules
- `data/era5`, `data/oras5`, `data/nsidc`: raw source data stores
- `data/processed`: dashboard-ready tables and intermediates
- `plots/maps`, `plots/timeseries`: generated figures

## Setup

1. Create and activate a Python environment.
2. Install the package in editable mode:

```bash
pip install -e .[plotting,dev]
```

3. Configure ECMWF credentials for `ecmwf-datastores-client` via one of:
   - `~/.ecmwfdatastoresrc`
   - `ECMWF_DATASTORES_URL` and `ECMWF_DATASTORES_KEY`

Example `~/.ecmwfdatastoresrc`:

```yaml
url: https://cds.climate.copernicus.eu/api
key: <your-api-key>
```

## Typical workflow

1. Download NSIDC sea-ice extent:

```bash
python scripts/download_nsidc_sie.py
```

2. Download ERA5 daily or monthly products:

```bash
python scripts/download_ecmwf.py --dataset era5 --product daily
python scripts/download_ecmwf.py --dataset era5 --product monthly
```

3. Download ORAS5 monthly 3D temperature/salinity:

```bash
python scripts/download_ecmwf.py --dataset oras5 --product monthly
```

4. Run pipeline helper (download + lightweight preprocessing):

```bash
python scripts/run_pipeline.py
```

5. Launch dashboard:

```bash
panel serve dashboard/app.py --autoreload --show
```

## Plotting scripts from Obs-seaice-analysis

This repository supports inclusion of plotting scripts from:

- https://github.com/willrhobbs/Obs-seaice-analysis

Use the helper in `scripts/fetch_obs_seaice_analysis.sh` to clone/update those scripts under `external/Obs-seaice-analysis`.

## Notes

- ORAS5 full 3D fields can be very large. Store raw files in `data/oras5/` and consider requesting by month chunks.
- Configure request chunking in `config/datasets.yaml`.
