# MAGiDiff Dataset Generation Guide

[MAGiDiff](https://github.com/rw3544/MAGiDiff_code) maps UV/EUV filtergrams to photospheric vector magnetograms. This guide will walk you through how we generated the training datasets for MAGiDiff, MAGiDiff-STEREO and MAGiDiff-GOES.

**One minute walkthrough**

For each observation, we pair images of the Sun taken at different wavelengths with a magnetogram of the same region. Please click on the model name below for detailed instructions.

| Model | Input | Output | Training | Validation | Testing |
| --- | --- | --- | ---: | ---: | ---: |
| [MAGiDiff](#magidiff) | 9 UV/EUV channels from SDO/AIA | Hinode/SP magnetogram | 29,112 | 6,137 | 8,307 |
| [MAGiDiff-STEREO](#magidiff-stereo) | 3 EUV channels from STEREO-A/EUVI | [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetogram | 2,938 | 523 | 1,488 |
| [MAGiDiff-GOES](#magidiff-goes) | 5 EUV channels from GOES-16/18 SUVI | [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetogram | 3,160 | 1,231 | 2,208 |

If you are interested in co-aligning HMI magnetograms with STEREO or GOES images, you can use [stereo/reproject.py](stereo/reproject.py) or [goes/reproject.py](goes/reproject.py) directly. You can also [check the time difference between observations](docs/dataset_format.md#euvi-and-suvi-fine-tuning-pairs) or [cross-calibrate STEREO and AIA intensities](stereo/cross_calibration/README.md).

<a id="setup"></a>

**Environment Setup**

If you have [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html) installed, please go to the folder containing [environment.yml](environment.yml) and run the following commands in Bash. Change `data` to your preferred folder and replace `you@example.org` with your [JSOC-registered email](https://docs.sunpy.org/projects/drms/en/stable/tutorial.html#data-export-requests) for AIA and HMI downloads.

```bash
conda env create -f environment.yml   # Run once
conda activate MAGiDiff-preprocess
export data="$PWD/data"
mkdir -p "$data"
export JSOC_EMAIL="you@example.org"
```

**How to reproduce our training datasets**

Choose a dataset and follow its steps in order, starting at step 1. Run the Bash commands in the same terminal so you can use the folder paths you set earlier.

After filtering, you will find [three file lists](docs/dataset_format.md#split-manifests) in the dataset’s `filtered/` folder. We use `TRAIN_DATA.npz` to train the model, `VAL_DATA.npz` to check progress and `TEST_DATA.npz` to evaluate the trained model.

**[reproduce_splits.py](common/reproduce_splits.py) is optional.** Run it only if you want the same observations in the same order as our [original training, validation and test lists](docs/dataset_format.md#original-splits). It writes separate lists to `splits/256/` and leaves `filtered/` unchanged.

## MAGiDiff

For each sample in the MAGiDiff dataset, we align the nine AIA UV/EUV filtergrams (inputs) and the Hinode SOT/SP magnetogram (target) to a common HMI pixel grid.

### 1. Generate the list of AIA files to download

Start with the [Hinode/SP and HMI observations](aia/README.md#inputs) for 2011–2024. Before running this step, align each Hinode/SP magnetogram to the corresponding HMI grid. This repository does not include the code for that alignment.

- `$data/flow/` holds the aligned Hinode/SP magnetograms (`*_flowedSPDisambig.npz`). These are the training targets.
- `$data/hmi/pre2022/` and `$data/hmi/post2022/` hold the matching HMI metadata (`*_hmiObs.npz`) and reference FITS files. We use them to align and crop the AIA images in step 4.

Use `disk/` and `pole/` under each of these three folders. For each scan in `flow/`, the scripts look for [matching HMI files](aia/README.md#inputs) in `pre2022/` for scans through 2021 and in `post2022/` for scans from 2022 onward.

```bash
aia="$data/aia"
flow="$data/flow"
hmi_pre="$data/hmi/pre2022"    # Before 2022
hmi_post="$data/hmi/post2022"  # 2022 onward

for area in disk pole
do
    python -m aia.generate_download_list --flow_base_dir "$flow/$area" \
        --hmi_base_pre2022 "$hmi_pre/$area" --hmi_base_post2022 "$hmi_post/$area" \
        --years {2011..2024} --output_json "$aia/$area.json"
done
```

### 2. Download AIA data from JSOC

```bash
for area in disk pole
do
    python -m aia.download --timestamp_json "$aia/$area.json" \
        --aia_download_dir "$aia/cache/$area" --jsoc_emails "$JSOC_EMAIL" \
        --batch_size 50 --nproc 1
done
```

### 3. Check if any files are missing

```bash
for area in disk pole
do
    python -m aia.verify_download --timestamp_json "$aia/$area.json" \
        --aia_download_dir "$aia/cache/$area"
done
```

You should see `missing 0` for both disk and pole. If any files are missing, please check `disk_download_log.json` and `pole_download_log.json` under `$aia/` and repeat step 2. See [how we check each download](aia/README.md#download-and-pair).

### 4. Co-align AIA and Hinode/SP data

```bash
for area in disk pole
do
    python -m aia.build_dataset --flow_base_dir "$flow/$area" \
        --hmi_base_pre2022 "$hmi_pre/$area" --hmi_base_post2022 "$hmi_post/$area" \
        --aia_download_dir "$aia/cache/$area" \
        --output_dir "$aia/$area" --data_type "$area" --nproc 1
done
```

For each scan, [build_dataset.py](aia/build_dataset.py) saves the AIA images and the Hinode/SP magnetogram in one `*_paired.npz` file.

### 5. Split the disk and polar scans

We use 2016 and 2024 for testing. You can find the complete list of [training, validation and test dates here](aia/README.md#build-the-manifests).

```bash
aia="$data/aia"
python -m aia.split_dataset --disk_dir "$aia/disk" --pole_dir "$aia/pole" \
    --output_dir "$aia/split"
```

### 6. Filter the scans and generate the AIA file lists

We use [filter_dataset.py](aia/filter_dataset.py) to check the image quality and make sure we can crop a 256 × 256 pixel patch from each scan.

```bash
python -m aia.filter_dataset --input_dir "$aia/split" \
    --crop_size 256 --output_dir "$aia/filtered"
```

Your lists are in `$data/aia/filtered/`. We also provide the [AIA normalization parameters](aia/README.md#aia-normalization-for-magidiff-checkpoints).

**(Optional) Reproduce the original AIA splits**

```bash
python -m common.reproduce_splits --dataset aia \
    --input_dir "$aia/filtered" --output_dir "$aia/splits/256"
```

## MAGiDiff-STEREO

As inputs, we use STEREO-A/EUVI images at 171, 195 and 304 Å. As targets, we use vector magnetograms generated by [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code), which is trained to produce Hinode SOT/SP-like vector magnetograms from HMI observations.

### 1. Download STEREO-A data

We sample one set of images every 4 hours from 2022 through 2024. We [match the 195 and 304 Å images](stereo/README.md#download-euvi-triplets) within 5 minutes of the 171 Å image.

```bash
euvi="$data/stereo"
python -m stereo.download --start_date 2022-01-01 --end_date 2024-12-31 \
    --output_dir "$euvi" --cadence_min 240 --tolerance_min 5 --search_cadence 10
```

### 2. Calibrate the images from Level 0.5 to Level 1

Please start [IDL or GDL with SolarSoft and SECCHI](stereo/README.md#calibrate-level-05-to-level-1) from the same terminal. Run the following code at the IDL or GDL prompt.

```idl
.compile stereo/batch_secchi_prep
root = getenv('data') + '/stereo'
batch_secchi_prep, root + '/171_raw', root + '/171'
batch_secchi_prep, root + '/195_raw', root + '/195'
batch_secchi_prep, root + '/304_raw', root + '/304'
```

### 3. Co-align the three EUVI channels

Go back to Bash. [preprocess.py](stereo/preprocess.py) uses `timestamp_to_file_mapping.csv` from step 1 to find the three images and align them to the 171 Å image.

```bash
python -m stereo.preprocess --data_dir "$euvi" --output_dir "$euvi/cubes" \
    --scale_factor 2.67 --workers 2
```

### 4. Generate the [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetograms

Download the HMI Stokes I, Q, U and V observations from JSOC. STEREO and GOES use the same magnetograms, so you only need to complete this step once for both datasets.

```bash
python -m hmi.download_stokes --output_dir "$data/stokes" --jsoc_email "$JSOC_EMAIL" \
    --start_date 2022-01-01 --end_date 2024-12-31 --cadence 4h --chunk_days 30
```

Check that `Errors` and `Incomplete` are both zero. If needed, repeat the download before [grouping the files by year](hmi/README.md#group-the-files-by-year). The first command previews the number of files. The second **moves** them into year folders.

```bash
python -m hmi.group_by_year --output_dir "$data/stokes" --dry_run
python -m hmi.group_by_year --output_dir "$data/stokes"
```

In a separate terminal, [set up SuperSynthIA and download its model weights](https://github.com/rw3544/SuperSynthIA_code#environment-setup). Use [these settings](hmi/README.md#run-supersynthia) to generate `Bp`, `Bt` and `Br` under `$data/syia/`. Run the following command from the [SuperSynthIA repo](https://github.com/rw3544/SuperSynthIA_code) once for each year (2022, 2023 and 2024), changing `IQUV_DATA_DIR` each time.

```bash
# Run from the root of the SuperSynthIA repository (SuperSynthIA_code).
python demo.py
```

Check the [three component folders](hmi/README.md#component-layout) and return to the original terminal to continue with STEREO or [GOES](#4-reproject-the-magnetograms-onto-the-goes-images).

### 5. Reproject the magnetograms onto the STEREO images

```bash
python -m stereo.build_dataset --cube-dir "$euvi/cubes" --hmi-base-dir "$data/syia" \
    --output-dir "$euvi/pairs" --max-dt 15 --mu-threshold 0.0 \
    --algorithm interpolation --field-scale 50 --limb-margin 4 --workers 2
```

You should see one `*_stereo_hmi.h5` file for each matched observation in `$euvi/pairs/`. If any pairs are missing, check the [pairing messages](hmi/README.md#pairing-messages).

### 6. Generate the STEREO file lists

For both STEREO and GOES, we use January 2022 through June 2023 for training, July through December 2023 for validation and April through December 2024 for testing. We leave out the first three months of 2024.

```bash
euvi="$data/stereo"
python -m common.build_ft_manifest --instrument stereo --h5_dir "$euvi/pairs" \
    --output_dir "$euvi/filtered" --crop_size 256 \
    --val_years 2023 --val_months 7 8 9 10 11 12 \
    --test_years 2024 --test_months 4 5 6 7 8 9 10 11 12 --discard_gap
```

Your lists are in `$data/stereo/filtered/`. We also provide the [STEREO normalization parameters](stereo/README.md#stereo-normalization).

**(Optional) Reproduce the original STEREO splits**

```bash
python -m common.reproduce_splits --dataset stereo \
    --input_dir "$euvi/filtered" --output_dir "$euvi/splits/256"
```

## MAGiDiff-GOES

We use SUVI images at 94, 131, 171, 195 and 304 Å from both GOES-16 and GOES-18. Please keep the files from the two satellites in separate folders as they can have the same timestamp.

### 1. Download data from GOES-16 and GOES-18

```bash
suvi="$data/goes"
python -m goes.download --satellite both --start_date 2022-01-01 --end_date 2024-12-31 \
    --cadence_min 240 --tolerance_min 10 --output_dir "$suvi/raw"
```

### 2. Co-align the five SUVI channels

As with STEREO, we use the 171 Å image as the reference.

```bash
for sat in g16 g18
do
    python -m goes.preprocess --data_dir "$suvi/raw/$sat" \
        --output_dir "$suvi/cubes/$sat" --scale_factor 4.17 --workers 2
done
```

### 3. Generate the [SuperSynthIA](https://github.com/rw3544/SuperSynthIA_code) magnetograms

Follow [the shared HMI download and magnetogram instructions](#4-generate-the-supersynthia-magnetograms). For GOES, use the magnetograms in `$data/syia/` on the original HMI grid.

### 4. Reproject the magnetograms onto the GOES images

```bash
for sat in g16 g18
do
    python -m goes.build_dataset --satellite "$sat" --cube-dir "$suvi/cubes/$sat" \
        --hmi-base-dir "$data/syia" --output-dir "$suvi/pairs/$sat" \
        --max-dt-sec 900 --mu-threshold 0.0 --algorithm interpolation \
        --field-scale 50 --limb-margin 4 --workers 2
done
```

You should see `*_suvi_hmi.h5` files under both `$suvi/pairs/g16/` and `$suvi/pairs/g18/`. If any are missing, check the [SUVI download and pairing notes](goes/README.md#download-and-preprocess).

### 5. Generate the GOES file lists

We combine the observations from both satellites and use the [same dates as STEREO](#6-generate-the-stereo-file-lists).

```bash
suvi="$data/goes"
python -m common.build_ft_manifest --instrument suvi --h5_dir "$suvi/pairs" \
    --output_dir "$suvi/filtered" --crop_size 256 \
    --val_years 2023 --val_months 7 8 9 10 11 12 \
    --test_years 2024 --test_months 4 5 6 7 8 9 10 11 12 --discard_gap
```

Your lists are in `$data/goes/filtered/`. We provide separate [normalization parameters for GOES-16 and GOES-18](goes/README.md#suvi-normalization).

**(Optional) Reproduce the original GOES splits**

```bash
python -m common.reproduce_splits --dataset goes \
    --input_dir "$suvi/filtered" --output_dir "$suvi/splits/256"
```
