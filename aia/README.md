# Paired AIA and Hinode/SP rasters

The [MAGiDiff guide](../README.md#magidiff) has the commands to download AIA images for both disk and polar scans.

## Inputs

Start with the [Hinode/SP vector magnetic field data from DARTS](https://darts.isas.jaxa.jp/en/datasets/darts:hinode-sot-sp-level2.1-mirror/) and matching [HMI observations from JSOC](https://solarweb1.stanford.edu/). We use the Hinode/SP magnetogram as the training target and the HMI coordinates to align the AIA images.

Before generating the AIA download list, you need to co-align each Hinode/SP scan with HMI and prepare the two NPZ files and reference FITS file below. This repo does not include the code for that preparation. The [HMI Stokes download for STEREO and GOES](../hmi/README.md) serves a different purpose.

In the following example, `<area>` is `disk` or `pole`. The outer timestamp identifies the Hinode raster and the inner timestamp identifies the matched scan. Both use `YYYYMMDD_HHMMSS`. Choose `<period>` from the year in `<scan>`.

- `pre2022` for scans through 2021 (`--hmi_base_pre2022`)
- `post2022` for scans from 2022 onward (`--hmi_base_post2022`)

```text
flow/<area>/<raster>.fits/<scan>/<scan>_flowedSPDisambig.npz
hmi/<period>/<area>/<raster>.fits/<scan>/<scan>_hmiObs.npz
hmi/<period>/<area>/<raster>.fits/<scan>/<reference>.fits
```

The `flow/` folder contains Hinode/SP magnetograms already aligned to the HMI grid. [generate_download_list.py](generate_download_list.py) adds a scan from this folder to the AIA download list only if it finds a matching HMI archive. [build_dataset.py](build_dataset.py) reads `spInversion` from each `*_flowedSPDisambig.npz` file and saves it as the training target (`hinode_data`).

The `hmi/` folder provides the reference grid and crop bounds. Each HMI archive contains `cornersUse`, `hmiMetaHeliographic` and `obsDate`. Keep one HMI reference FITS file per scan for the image coordinates.

## Download and pair

- **A scan is missing from the download list.** Check the raster and scan names in both input folders. [generate_download_list.py](generate_download_list.py) requires a Hinode archive and the corresponding `_hmiObs.npz` file. The reference FITS file is needed at the alignment step.
- **The download looks complete but verification reports missing files.** We look for all nine wavelengths and at least 16 FITS files in a single export folder. A typical export contains seven EUV images, seven spike files and two UV images.
- **You want to process a subset.** Use `--years` to limit the list. The builder scans the entire download cache, so please keep separate caches for different selections.

[build_dataset.py](build_dataset.py) checks the bundled V10 calibration table, corrects for instrument degradation and exposure time, aligns each channel to the HMI grid and crops to the inclusive bounds in `cornersUse`. The output is `<area>/<raster>.fits/<scan>/<scan>_paired.npz`.

We keep the downloaded FITS files by default. If you use a dedicated cache, `--remove_cached_fits` deletes the exposures in the selected export folder after a successful new write.

## Build the manifests

We [split the scans](../README.md#5-split-the-disk-and-polar-scans) by **raster date**. Each list contains disk scans first, followed by polar scans. Both `--disk_dir` and `--pole_dir` are required.

| Split | Raster dates |
| --- | --- |
| Training | All remaining years |
| Validation | Jan–Jun 2015, Jul–Dec 2017 and Jan–Jun 2023 |
| Test | 2016 and 2024 |
| Excluded | Jul–Dec 2015, Jan–Jun 2017 and Jul–Dec 2023 |

[filter_dataset.py](filter_dataset.py) excludes three known problematic scans, scans with missing or duplicate pair files, and AIA images with NaNs or a peak below 20. It reserves 107 pixels on each edge, so a 256 × 256 crop requires at least 470 pixels in each dimension.

For your own selection, use the [filtered file lists](../docs/dataset_format.md#split-manifests) and include the crop size in the path for the MAGiDiff loader. The optional command in [step 6](../README.md#6-filter-the-scans-and-generate-the-aia-file-lists) checks the [original observations and crop bounds](../docs/dataset_format.md#original-splits).

## AIA normalization for MAGiDiff checkpoints

Use the [original training parameters](../helpers/AIA_norm_params_log1p.npz) with the published MAGiDiff checkpoints. The model loader applies `log1p(max(x, 0))` and standardizes each AIA channel using the saved `mean` and `std`. Leave the paired NPZ files unchanged.
