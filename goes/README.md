# GOES SUVI pairs

Please see the [MAGiDiff-GOES guide](../README.md#magidiff-goes) for the complete commands, from downloading SUVI images to generating the file lists.

## Download and preprocess

We use Level 2 SUVI composites from NOAA NCEI. The start and end dates are both included. Each satellite has its own `timestamp_to_file_mapping.csv` and five folders under `raw/g16/` or `raw/g18/`, one for each wavelength.

| Question | What to check |
| --- | --- |
| How do we match the five images? | We use the midpoint of the 171 Å observation as the reference. For each other channel, we select the nearest midpoint within `--tolerance_min`. |
| Why is a timestamp missing? | All five channels must match and download successfully. We select one complete set near each 4-hour interval. |
| Can I resume a download? | Yes. Repeat [step 1](../README.md#1-download-data-from-goes-16-and-goes-18) with the same output folder. The script reuses existing files and skips timestamps already in the CSV. |
| Where does the 94 Å image go? | The downloader uses three digits in folder names. Look under `094_raw/`. |

[preprocess.py](preprocess.py) aligns the other four channels to the 171 Å grid. The scale factor of 4.17 changes the pixel spacing from about 2.5 to 0.6 arcseconds per pixel by interpolation. The resulting FITS file contains the five images and a solar disk mask.

## Build a combined manifest

GOES-16 and GOES-18 can observe at the same time. Since the filenames contain only the timestamp and instrument, please keep `g16/` and `g18/` separate for downloads, aligned images and paired files. When [pairing SUVI images](../README.md#4-reproject-the-magnetograms-onto-the-goes-images) with [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetograms, `--satellite` records the satellite ID in each HDF5 file.

- **Both satellites.** The file list builder checks `--h5_dir` and its `g16/` and `g18/` folders. The [original GOES lists](../docs/dataset_format.md#original-splits) require both satellites.
- **One satellite.** For example, use `--satellite g18` for the download, keep only `g18` in both loops and set `--h5_dir` to `"$suvi/pairs/g18"`. Use the lists in `filtered/`. The optional [reproduction command](../README.md#5-generate-the-goes-file-lists) requires both satellites.
- **Missing pairs.** See [HMI filenames and matching](../hmi/README.md#component-layout). If a pair exists but is missing from a list, check the [date and image quality filters](../docs/dataset_format.md#split-manifests).

## SUVI normalization

Use the original [GOES-16](../helpers/SUVI_norm_params_log1p_g16.npz) and [GOES-18](../helpers/SUVI_norm_params_log1p_g18.npz) parameters with the corresponding MAGiDiff checkpoints. The training loader selects the parameters using each HDF5 file's `satellite` attribute.

For a new training run, you can [compute new parameters](compute_norm_params.py) in a separate output directory.

```bash
python -m goes.compute_norm_params --h5_dir "$suvi/pairs" --output_dir "$suvi/params" \
    --reference_year 2022 --max_samples 750
```

The example uses a training year. Select a year with observations for the intended satellite, or add `--satellite g18` for a single instrument. Omitting `--reference_year` includes every year under the input root. The script samples up to 750 files per satellite by default and uses valid pixels from `train_mask`. Outputs are `SUVI_norm_params_log1p_g16.npz` and `SUVI_norm_params_log1p_g18.npz` with five-element `mean` and `std` arrays. Retain the corresponding normalization parameters with the model weights.
