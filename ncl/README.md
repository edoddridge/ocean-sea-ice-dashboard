# NCL Plotting Integration

NCL plotting scripts are sourced from:

- https://github.com/willrhobbs/Obs-seaice-analysis

Fetch/update scripts with:

```bash
bash scripts/fetch_obs_seaice_analysis.sh
```

The scripts are checked out under `external/Obs-seaice-analysis`.

## Suggested usage

1. Generate or download required inputs into `data/`.
2. Adapt file paths inside selected `.ncl` scripts to use local `data/` paths.
3. Execute NCL scripts and write outputs to:
   - `plots/maps/`
   - `plots/timeseries/`
