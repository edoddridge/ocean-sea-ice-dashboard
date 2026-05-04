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

1. Create and activate a Python environment (see **Dependencies** below).
2. Install the package in editable mode:

```bash
pip install -e .[plotting,dev]
```

3. Configure ECMWF Data Stores credentials using one of the documented methods:

   - Keyword arguments when creating the client (handled by this project internally).
   - Environment variables:
     - `ECMWF_DATASTORES_URL`
     - `ECMWF_DATASTORES_KEY`
   - Configuration file at `~/.ecmwfdatastoresrc` (or path set by `ECMWF_DATASTORES_RC_FILE`).

Recommended `~/.ecmwfdatastoresrc` format:

```yaml
url: https://cds.climate.copernicus.eu/api
key: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

The API key is available from your CDS account profile:
https://cds.climate.copernicus.eu/profile

---

## Dependencies

Install into the `base` conda environment:

```bash
conda install -c conda-forge \
    bokeh \
    cartopy \
    matplotlib \
    netcdf4 \
    numpy \
    pandas \
    panel \
    pooch \
    pyyaml \
    xarray

pip install ecmwf-datastores-client
```

Or install the package and extras in one step:

```bash
pip install -e .[plotting,dev]
pip install ecmwf-datastores-client
```

## Plotting scripts (translated from NCL)

All NCL scripts from the Obs-seaice-analysis repository have been translated to Python
and are available in `src/ocean_sea_ice_dashboard/plotting/`:

| Module | Plots | Source NCL |
|---|---|---|
| `sia_timeseries` | SIE anomaly timeseries, seasonal cycle, anomalies by year, anomalies by month | `NSIDC_totalSIA_tplot.ncl`, `NSIDC_SIA_cycle_tplot.ncl`, `NSIDC_totalSIA_anoms_byyear.ncl`, `SIA_anoms_tplot_bymonth.ncl` |
| `era5_maps` | ERA5 surface heat-flux panel maps (actual / climatology / anomaly) | `ERA5_sfcflux_map.ncl`, `Reanalysis_sfcflux_map.ncl` |
| `sic_maps` | SIC climatology maps with ice-edge contour | `NSIDC_sic_clim_map.ncl` |
| `sst_ice` | Dual-axis SST anomaly + SIE anomaly timeseries | `SST_ice_timeseries.ncl` |

The original NCL scripts are retained under `external/Obs-seaice-analysis` as reference.

## Anomaly baseline period

All anomaly calculations use **1980–2010** as the climatological baseline, set in
`config/datasets.yaml` under `climatology.baseline_start/end`.

## Typical workflow

1. Download NSIDC sea-ice extent:

```bash
python scripts/download_nsidc_sie.py
```

1. Download NSIDC gridded sea-ice concentration NetCDF (latest file by default):

```bash
python scripts/download_nsidc_sic.py
# download all available files from the remote listing
python scripts/download_nsidc_sic.py --all
```

2. Download ERA5 daily or monthly products (defaults to previous month):

```bash
python scripts/download_ecmwf.py --dataset era5 --product daily
python scripts/download_ecmwf.py --dataset era5 --product monthly
# Specify a custom date range:
python scripts/download_ecmwf.py --dataset era5 --product monthly --start 202401 --end 202412
```

3. Download ORAS5 monthly 3D temperature/salinity:

```bash
python scripts/download_ecmwf.py --dataset oras5 --product monthly
```

4. Run pipeline helper (lightweight preprocessing + Hovmoller cache precompute):

```bash
python scripts/run_pipeline.py
```

5. Generate diagnostic plots:

```bash
python scripts/plot_diagnostics.py          # uses previous month's year by default
python scripts/plot_diagnostics.py --year 2024 --months 3 4 5 6 7
```

6. Launch dashboard:

```bash
panel serve dashboard/app.py --autoreload --show
```

## Notes

- ORAS5 full 3D fields are large. Store raw files in `data/oras5/` and request by month with `--max-requests 1` initially to test credentials.
- ERA5 downloads are chunked by month. Default behaviour downloads the previous calendar month only.
- NSIDC G02202 v6 gridded SIC files (monthly NetCDF) should be placed in `data/nsidc/` for SIC map plots.
- Configure anomaly baseline period in `config/datasets.yaml` under `climatology`.

