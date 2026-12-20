# EUVI to AIA cross-calibration

To reproduce [MAGiDiff-STEREO](../../README.md#magidiff-stereo), use the [original mapping](../../helpers/stereo_quantile_mapping.npz). The training loader applies it to the EUVI intensities. The optional commands below fit a new mapping for your own training run and leave the HDF5 samples unchanged.

## Collect observations

From the [repository root](../../README.md#setup), choose the calibration interval and set `JSOC_EMAIL`. The date range below illustrates how to sample the historical interval. Restrict it to the dates allowed by your experiment.

```bash
cal="$data/calibration"
times="$cal/timestamps.json"
mkdir -p "$cal"
python -m stereo.cross_calibration.sample_timestamps --start 2011-01 --end 2025-12 \
    --per-month 10 --validate --jsoc-email "$JSOC_EMAIL" --output "$times"
python -m stereo.cross_calibration.download_stereo --timestamps "$times" \
    --output-dir "$cal/stereo" --resume
python -m stereo.cross_calibration.download_aia --timestamps "$times" \
    --output-dir "$cal/aia" --jsoc-email "$JSOC_EMAIL" \
    --corr-table-cache "$cal/aia_corr_table.pkl"
```

`--validate` checks candidate times against VSO and JSOC. Omit it for offline timestamp selection. The EUVI download creates `stereo_calibration_mapping.json` with raw filenames. Before computing quantiles, follow [the SECCHI calibration step](../../README.md#2-calibrate-the-images-from-level-05-to-level-1) with `root = getenv('data') + '/calibration/stereo'`. This points SolarSoft at the calibration downloads under `$cal/stereo`.

This branch processes full-disk AIA images at 171, 193 and 304 Å using a cached JSOC correction table. Retain that table for repeat runs. Only read a pickle cache you created or trust. The paired training raster pipeline separately pins the bundled V10 table.

## Fit and inspect

```bash
python -m stereo.cross_calibration.compute_quantiles --timestamps "$times" \
    --stereo-dir "$cal/stereo" --level1-dir "$cal/stereo" --aia-dir "$cal/aia" \
    --output "$cal/raw_quantile_tables.npz"
python -m stereo.cross_calibration.fit_quantile_mapping --input "$cal/raw_quantile_tables.npz" \
    --output "$cal/stereo_quantile_mapping.npz" --plot-dir "$cal/plots"
python -m stereo.cross_calibration.verify_mapping --raw-quantiles "$cal/raw_quantile_tables.npz" \
    --mapping "$cal/stereo_quantile_mapping.npz" --output-dir "$cal/verification"
```

`--level1-dir` resolves raw names to calibrated files in `171/`, `195/` and `304/`. Omit it only if the mapping already contains calibrated paths. The fit uses 101 on-disk quantile breakpoints in log1p space per channel by default, combines observations into half-year bins and smooths over time. EUVI channels 171, 195 and 304 Å map to AIA 171, 193 and 304 Å, respectively. Inspect the plots and `samples_per_bin` before using a new mapping.
