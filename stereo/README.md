# STEREO-A EUVI pairs

Please see the [MAGiDiff-STEREO guide](../README.md#magidiff-stereo) for the complete commands, from downloading EUVI images to generating the file lists.

## Download EUVI triplets

For each 171 Å image, [download.py](download.py) looks for the closest 195 and 304 Å images. The three time settings in [step 1](../README.md#1-download-stereo-a-data) serve different purposes.

| Option | What it controls |
| --- | --- |
| `--search_cadence 10` | Requests observations at 10-minute intervals from the Virtual Solar Observatory (VSO). |
| `--tolerance_min 5` | Allows each of the other two images to be up to 5 minutes earlier or later than the 171 Å image. |
| `--cadence_min 240` | Selects the complete triplet closest to each 4-hour interval, within 2 hours. |

The downloader saves the images in `171_raw/`, `195_raw/` and `304_raw/`. Only complete triplets appear in `timestamp_to_file_mapping.csv`. A failed month does not stop later months. Check the log for `Error processing YYYY-MM` and rerun the download for the affected month. The script skips timestamps already listed with all three filenames.

## Calibrate Level 0.5 to Level 1

For [step 2](../README.md#2-calibrate-the-images-from-level-05-to-level-1), start IDL or GDL with SolarSoft and SECCHI configured. If your installation provides `sswgdl`, you can use it to launch GDL from the repository root.

Please keep the original CSV. [preprocess.py](preprocess.py) uses the raw filename to find the calibrated image. For example, `171_raw/20220101_080545_n4euA.fts` corresponds to `171/20220101_080545_14euA.fts`.

If a calibrated file is missing, look for `ERROR in batch` in the SolarSoft output. [batch_secchi_prep.pro](batch_secchi_prep.pro) continues with the next batch after an error, so you may still see `Done!`.

## Align the channels and pair with HMI

We align the 195 and 304 Å images to the 171 Å grid and stack the three images in one FITS file. We then enlarge the images by a factor of 2.67 using bilinear interpolation and adjust the dimensions to multiples of 32.

We reproject [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetograms from the HMI grid onto the EUVI images. STEREO and HMI can see different parts of the Sun. The [training mask](../docs/dataset_format.md#euvi-and-suvi-fine-tuning-pairs) keeps pixels on the EUVI disk that have all three magnetic field components. With `--mu-threshold 0.0`, valid pixels near the limb remain in the mask, but their sampling weights decrease toward the limb.

To inspect a single observation, use [reproject.py](reproject.py) with `--plot` and a fresh output folder. For missing pairs, see [HMI matching and retries](../hmi/README.md#pairing-messages).

## STEREO normalization

**Why does the observation date matter?** For AIA, we [correct for instrument degradation](../aia/calibration/aia_calibration.py) using the wavelength and observation date. For STEREO-A/EUVI, the Level 1 calibration provided by [`SECCHI_PREP`](https://soho.nascom.nasa.gov/solarsoft/stereo/secchi/doc/euvi_prep.html) does not fully account for changes in sensitivity over time. The same solar emission can therefore produce substantially different pixel values years apart. Using a fixed mean and standard deviation for each channel cannot correct for this change.

To reduce this effect, the MAGiDiff loader uses the [EUVI-to-AIA quantile mapping](../helpers/stereo_quantile_mapping.npz) when available. We match intensities by percentile for each channel and six-month period. For example, we map the median EUVI 195 Å intensity to the median AIA 193 Å intensity for that period. The loader then standardizes the mapped values using the [AIA parameters](../helpers/AIA_norm_params_log1p.npz).

**Can I use the model for other years?** The mapping covers 2011–2025. We trained MAGiDiff-STEREO on observations from January 2022 through June 2023. Even with the mapping, predictions may be less reliable for observations many years before or after the training period. See [Appendix C.4.1 of our paper](https://iopscience.iop.org/article/10.3847/1538-4357/aeb01a/pdf#page=30) for details.

You only need the [cross-calibration guide](cross_calibration/README.md) if you want to fit a new mapping.

For models trained without this mapping, use the STEREO parameters that match your training run. The loader defaults to the [2014 baseline](../helpers/STEREO_norm_params_log1p_2014_base.npz) in this case. We also provide the [2007 baseline](../helpers/STEREO_norm_params_log1p_2007_base.npz).
