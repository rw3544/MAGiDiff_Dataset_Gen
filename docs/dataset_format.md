# Dataset formats

## AIA training pairs

Each `<raster>.fits/<scan>/<scan>_paired.npz` is a compressed NumPy archive. H and W are the dimensions of the cropped raster.

| Key | Contents |
| --- | --- |
| `aia_data` | Float32 array of shape `(H, W, 9)` in 94, 131, 171, 193, 211, 304, 335, 1600, 1700 Å order |
| `hinode_data` | Hinode `spInversion` of shape `(H, W, 4)` in azimuth, Bp, Bt, Br order |
| `hmi_header` | HMI metadata excluding `hmiStokes`, including the coordinates and observation time |
| `hinode_header` | Hinode metadata excluding `spInversion` |
| `fits_folder`, `subfolder`, `hmi_file`, `data_type` | Raster name, scan name, HMI path suffix and disk or pole label |
| `aia_calibration_version`, `aia_calibration_table`, `aia_calibration_sha256`, `aia_aiapy_version` | Provenance for newly built observations |

The two headers are dictionaries stored as NumPy object arrays. Use `allow_pickle=True` only when reading headers from a trusted archive. Reading the numerical arrays does not require pickle.

## EUVI and SUVI fine-tuning pairs

The intermediate `*_cube_upsampled.fits` contains a `STEREO_CUBE` or `SUVI_CUBE` image extension and an `ON_DISK_MASK`. The width and height are multiples of 32. Each observation produces one `YYYYMMDD_HHMMSS_stereo_hmi.h5` or `YYYYMMDD_HHMMSS_suvi_hmi.h5`. The EUV and target arrays use channel-first order.

| Dataset | Meaning |
| --- | --- |
| `stereo_cube` or `suvi_cube` | EUVI `(3, H, W)` at 171, 195, 304 Å or SUVI `(5, H, W)` at 94, 131, 171, 195, 304 Å |
| `magnetogram` | `(3, H, W)` in Bp, Bt, Br order. The builder negates the input HMI Bt once to match the Hinode convention. |
| `latitude` | Heliographic latitude map |
| `train_mask`, `reproj_boundary`, `sample_weight` | Full-resolution training validity, reprojection boundary and sampling weights |
| `train_mask_ds`, `reproj_boundary_ds`, `sample_weight_ds` | Maps for crop selection with a default reduction factor of 4 |

Image chunks cover 256 × 256 pixels and all channels, using gzip level 1. File attributes record `ds_factor`, reference pixel coordinates, pixel scales and apparent solar radius. SUVI files also record `satellite` (`g16` or `g18`).

| Time attribute | Meaning |
| --- | --- |
| `timestamp` | EUV cube filename time in `YYYYMMDD_HHMMSS` format |
| `hmi_timestamp` | Matched HMI record time in `YYYYMMDD_HHMMSS` (TAI), from the FITS `T_REC` field or, if unavailable, the component filename |
| `time_difference_seconds` | Absolute difference between the two timestamp labels in seconds, following the matcher's convention without UTC/TAI conversion |

The HMI attributes are present on newly written pairs. If the component times differ, both attributes contain three values in `Bp, Bt, Br` order. An unknown HMI time is stored as an empty string with a `NaN` difference.

## Split manifests

Filtering produces `TRAIN_DATA.npz`, `VAL_DATA.npz` and `TEST_DATA.npz` in each dataset's `filtered/` folder. The examples below read these files. To load the [original splits](#original-splits) after the optional reproduction step, replace `filtered/` with `splits/256/`.

| Pipeline | `DATA` entries | `REGION` |
| --- | --- | --- |
| AIA | Absolute **directories** containing one `*_paired.npz` each | `(N, 4)` with row start, column start, row stop, column stop. Stops are exclusive. |
| EUVI and SUVI | Absolute **file paths** to HDF5 observations | Omitted. The HDF5 masks determine crop locations. |

The [AIA guide](../aia/README.md) lists its fixed split dates. The fine-tuning guides use explicit dates. With `--discard_gap`, months outside the selected test window in a test year are omitted. Without the flag those months enter validation. Months outside the validation window in a validation year enter training. The manifest builder also checks for a valid crop centre and tests a central EUV patch for NaNs and low signal.

```python
from pathlib import Path

import h5py
import numpy as np

with np.load("data/aia/filtered/TRAIN_DATA.npz") as split:
    folder = Path(split["DATA"][0])
    region = split["REGION"][0]
with np.load(next(folder.glob("*_paired.npz"))) as pair:
    print(pair["aia_data"].shape, pair["hinode_data"].shape, region)

with np.load("data/stereo/filtered/TRAIN_DATA.npz") as split:
    filename = split["DATA"][0]
with h5py.File(filename) as pair:
    print(pair["stereo_cube"].shape, pair["magnetogram"].shape)
```

## Original splits

The reference lists below come from the `TRAIN_DATA.npz`, `VAL_DATA.npz` and `TEST_DATA.npz` files used by the MAGiDiff V3 training runs. They contain observation IDs in the original order, with the machine-specific part of each path removed. The AIA list also includes the original crop bounds.

| Reference list | Observation ID | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| [AIA](../helpers/splits/aia.npz) | `disk/<raster>.fits/<scan>` | 20,546 | 4,495 | 6,454 |
| [AIA](../helpers/splits/aia.npz) | `pole/<raster>.fits/<scan>` | 8,566 | 1,642 | 1,853 |
| [STEREO](../helpers/splits/stereo.npz) | `<time>_stereo_hmi.h5` | 2,938 | 523 | 1,488 |
| [GOES](../helpers/splits/goes.npz) | `g16/<time>_suvi_hmi.h5` | 2,023 | 594 | 1,176 |
| [GOES](../helpers/splits/goes.npz) | `g18/<time>_suvi_hmi.h5` | 1,137 | 637 | 1,032 |

The [AIA split](../aia/README.md#build-the-manifests) uses the raster date. The last included raster is dated July 31, 2024. For STEREO and GOES, training covers January 2022 through June 2023, validation covers July through December 2023 and testing covers April through December 2024. January through March 2024 are excluded.

The [generation guide](../README.md) uses `--crop_size 256` to check that each observation contains space for a valid 256 × 256 crop. This step keeps the full observation. New downloads can pass these checks even if the original file was unavailable or damaged.

The optional [reproduction command](../common/reproduce_splits.py) reads your `filtered/` lists, drops extra observations and writes the original order using local paths in `splits/256/`. It checks all three splits before writing. If a required observation is missing, a path is duplicated or an AIA `REGION` differs, check the reported path in the pairing and filtering logs, fix the input and repeat the final step. The check compares IDs and crop bounds only. It does not compare image pixels.
