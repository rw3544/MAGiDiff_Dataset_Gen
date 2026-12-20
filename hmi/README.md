# HMI inputs for STEREO and GOES

We use the same [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetograms for MAGiDiff-STEREO and MAGiDiff-GOES. You can find the [download, grouping and prediction commands](../README.md#4-generate-the-supersynthia-magnetograms) in the main guide. For MAGiDiff, see the [AIA input files](../aia/README.md#inputs).

## Download Stokes observations

For each observation, JSOC provides 24 FITS files in a `YYYYMMDD_HHMMSS` folder. These cover four polarization measurements (I, Q, U and V) at six wavelength positions.

- `Errors` counts the date ranges that failed to download. Look for `Failed chunks` in the summary.
- `Incomplete` counts timestamp folders with missing files. Rerunning the download skips complete observations.

## Group the files by year

[SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) reads the FITS files in the input folder you specify. We group them by year so that we can process a year at a time. Please finish any retries first. Once the files move, the downloader can no longer find them in the original timestamp folders.

## Run [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code)

Make a copy of [configs/demo.json](https://github.com/rw3544/SuperSynthIA_code/blob/main/configs/demo.json) and point `config_location` in [demo.py](https://github.com/rw3544/SuperSynthIA_code/blob/main/demo.py) to your copy. Keep the other settings appropriate for your [SuperSynthIA installation](https://github.com/rw3544/SuperSynthIA_code#inference).

| Setting | Value to use |
| --- | --- |
| `IQUV_DATA_DIR` | The full path to `$data/stokes/2022/` for the first run. Change the year to `2023` and then `2024` for the next two runs. |
| `OUTPUT_DIR` | The full path to `$data/syia/` for all three years. |
| `output_name_list` | `["spDisambig_Bp", "spDisambig_Bt", "spDisambig_Br"]` |

Please replace `$data` with the actual directory in the JSON file. You can find it by typing `echo "$data"` in the terminal where you set up MAGiDiff.

## Component layout

For example, the three files for one HMI observation should look like this.

```text
syia/
  spDisambig_Br/hmi.s_720s.20240123_040000_TAI.Br.fits
  spDisambig_Bp/hmi.s_720s.20240123_040000_TAI.Bp.fits
  spDisambig_Bt/hmi.s_720s.20240123_040000_TAI.Bt.fits
```

The automatic lookup expects the exact prefix `hmi.s_720s.` and the component name at the end. If your files use another prefix, you can create symbolic links with the names shown above. Pass `$data/syia/` to `--hmi-base-dir`. If you keep each year's output separate, you can supply multiple folders whose names end in different years, such as `SYIA_2022 SYIA_2023 SYIA_2024`.

## Pairing messages

The [STEREO](../README.md#5-reproject-the-magnetograms-onto-the-stereo-images) and [GOES](../README.md#4-reproject-the-magnetograms-onto-the-goes-images) scripts look for all three components at the hour boundaries on either side of the EUV observation. For example, an image taken at 04:09 can match a magnetogram at 04:00. A difference of exactly 15 minutes falls outside the window. STEREO uses minutes (`--max-dt`) and GOES uses seconds (`--max-dt-sec`).

| Message | What to check |
| --- | --- |
| `no match` | Check the component names, folders and times. After adding missing files, rerun the pairing step. |
| `failed` or `previously failed` | Read the corresponding `.failed` file in the output folder's `locks/` directory. After fixing the problem, add `--retry-failed` to the pairing command. |
| `locked` | Another job may be processing the same observation. The next run can reclaim a lock after 60 minutes by default. |

Use `--dry-run` to preview the selected cubes and HMI folders. For observations taken between whole hours, you can supply three explicit FITS paths with `--hmi-files` in [stereo/reproject.py](../stereo/reproject.py) or [goes/reproject.py](../goes/reproject.py). See [the HDF5 time attributes](../docs/dataset_format.md#euvi-and-suvi-fine-tuning-pairs) to check the actual match.
