<div align="center">

# GraphCast Wind Globe

**Local 10-day 10m surface wind forecasting with DeepMind's `GraphCast_small`, ERA5 cosine-latitude error diagnostics, and an animated orthographic particle globe.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#environment--setup)
[![JAX](https://img.shields.io/badge/JAX-CPU%20Rollout-6E4AFF?logo=google&logoColor=white)](#architecture--wrapper-pipeline)
[![Grid](https://img.shields.io/badge/Grid-181%20%C3%97%20360%20(1%C2%B0)-0EA5E9)](#outputs--artifacts)
[![Horizon](https://img.shields.io/badge/Forecast-40%20Steps%20(10%20Days)-10B981)](#rollout--evaluation-outputs)

<br>

<img src="figures/wind_globe.gif" alt="Spinning Orthographic Wind Globe" width="460" />

<br>

<img src="figures/error_growth.png" alt="GraphCast_small 10-Day Rollout Error Growth vs ERA5" width="760" />

</div>

---

## Table of Contents

- [Overview & Project Scope](#overview--project-scope)
- [Major Features](#major-features)
- [Visual Gallery](#visual-gallery)
- [Architecture & Wrapper Pipeline](#architecture--wrapper-pipeline)
- [Repository Layout](#repository-layout)
- [Rollout & Evaluation Outputs](#rollout--evaluation-outputs)
- [Outputs & Artifacts](#outputs--artifacts)
- [Environment & Setup](#environment--setup)
- [Reproduction Commands](#reproduction-commands)
- [Engineering Notes & Compatibility Fixes](#engineering-notes--compatibility-fixes)
- [Git Workflow & Push](#git-workflow--push)
- [Next Ideas](#next-ideas)

---

## Overview & Project Scope

This project runs DeepMind's pretrained **`GraphCast_small`** (1° resolution, 13 pressure levels, 6-hour autoregressive steps) locally on Apple Silicon CPU without training or modifying model weights. It pairs a cached 40-step (10-day) rollout against ERA5 ground truth for error-growth analysis and renders a spinning orthographic globe with interpolated 10m wind-speed heatmaps and advected particle trails.

- **Copied / Adapted ML Core:** Checkpoint loading, normalization stats, and the 4-layer wrapper chain (`GraphCast -> Bfloat16Cast -> InputsAndResiduals -> autoregressive.Predictor`) adapted from DeepMind's official demo pipeline for local execution.
- **Original Engineering:** CLI rollout caching (`--steps`), cosine-latitude weighted ERA5 error evaluation, temporal interpolation between 6-hour steps, orthographic projection, and particle trail rendering.

---

## Major Features

- **Zero-Training Local Inference:** Loads `GraphCast_small` weights and 3 normalization NetCDF files from `data/` and compiles the Haiku forward pass with `jax.jit`.
- **Leakage-Free Autoregressive Rollout:** Uses `data_utils.extract_inputs_targets_forcings` with 2 initial input time steps and a `NaN`-masked `targets_template` so the model only ever sees its own prior predictions during `rollout.chunked_prediction`.
- **Cached Rollout CLI:** Supports fast smoke tests (`--steps 2`) and full 10-day rollouts (`--steps 40`), saving predicted and ERA5 reference `10m_u_component_of_wind` and `10m_v_component_of_wind` (`181 × 360` per step) to `outputs/`.
- **Area-Weighted Error Diagnostics:** Applies cosine-latitude weights ($w_i = \cos(\text{lat}_i) / \sum \cos(\text{lat})$) to compute 6-hourly and daily vector MAE, vector RMSE, and wind-speed MAE against ERA5, exporting `figures/error_growth.png`.
- **Orthographic Wind-Particle Globe:** Linearly interpolates consecutive 6-hour `(u, v)` grids, renders a wind-speed heatmap on a spinning globe (`figures/globe_static.png`), and advects particles with short fading white trails (`figures/wind_globe.gif` and optional H.264 `figures/wind_globe.mp4`).

---

## Visual Gallery

| Animated Particle Globe | Static Speed Heatmap | Error Growth Curve |
| :---: | :---: | :---: |
| ![Wind Globe GIF](figures/wind_globe.gif) | ![Static Globe](figures/globe_static.png) | ![Error Growth](figures/error_growth.png) |
| Interpolated 6h advection (`figures/wind_globe.gif`) | Initial `181 × 360` speed field (`figures/globe_static.png`) | Cos-lat weighted errors vs. ERA5 (`figures/error_growth.png`) |

---

## Architecture & Wrapper Pipeline

```text
ERA5 Sample (data/*res-1.0_levels-13_steps-40*.nc)
        │
        ▼
  data_utils.extract_inputs_targets_forcings
    ├── inputs: 2 initial time steps (batch=1, time=2, lat=181, lon=360, level=13)
    ├── targets_template: targets * np.nan (prevents ground-truth leakage)
    └── forcings: exogenous forcing fields
        │
        ▼
  GraphCast ──▶ Bfloat16Cast ──▶ InputsAndResiduals ──▶ autoregressive.Predictor
        │
        ├──▶ outputs/pred_wind_40steps.nc   ──▶ src/evaluate.py ──▶ figures/error_growth.png
        └──▶ 10m u/v (181 × 360 × 40)       ──▶ src/globe.py    ──▶ figures/wind_globe.gif (+ optional .mp4)
```

| File | Role |
| :--- | :--- |
| `src/download_data.py` | Anonymously downloads `GraphCast_small` weights, 3 normalization `.nc` files, and the ERA5 sample from `gs://dm_graphcast` into `data/`. |
| `src/model.py` | Loads checkpoint and normalization stats from `data/`, stacks `GraphCast -> Bfloat16Cast -> InputsAndResiduals -> autoregressive.Predictor`, transforms with Haiku, and JIT-compiles inference. |
| `src/rollout.py` | CLI (`--steps`) running `rollout.chunked_prediction` with `predict_fn`; validates shapes/NaNs and caches predicted + ground-truth `10m` wind datasets in `outputs/`. |
| `src/evaluate.py` | Computes cosine-latitude weighted 6-hourly and daily vector MAE, vector RMSE, and speed MAE against ERA5; exports `figures/error_growth.png` and prints a Markdown summary table. |
| `src/globe.py` | Interpolates 6-hour `(u, v)` grids, renders `figures/globe_static.png`, advects particles with short fading trails, and saves `figures/wind_globe.gif` (plus optional H.264 `figures/wind_globe.mp4` via `--mp4`). |

---

## Repository Layout

```text
graphcast-wind-globe/
├── .gitignore                 # Ignores data/, outputs/, .venv/, .venv313/, __pycache__/, *.pyc, .DS_Store
├── README.md
├── requirements.txt
├── figures/
│   ├── error_growth.png       # Committed: 10-day cos-lat weighted error growth plot
│   ├── globe_static.png       # Committed: static orthographic 10m wind-speed preview
│   ├── wind_globe.gif         # Committed: animated spinning wind-particle globe
│   └── wind_globe.mp4         # Optional (--mp4): H.264 export if ffmpeg is installed
├── outputs/                   # Gitignored large caches
│   ├── pred_wind_2steps.nc
│   ├── true_wind_2steps.nc
│   ├── pred_wind_40steps.nc
│   └── true_wind_40steps.nc
├── data/                      # Gitignored source weights, stats, and ERA5 sample
│   ├── *GraphCast_small*.npz
│   ├── diffs_stddev_by_level.nc
│   ├── mean_by_level.nc
│   ├── stddev_by_level.nc
│   └── *res-1.0_levels-13_steps-40*.nc
└── src/
    ├── download_data.py
    ├── model.py
    ├── rollout.py
    ├── evaluate.py
    └── globe.py
```

---

## Rollout & Evaluation Outputs

### 2-Step Smoke Test (`outputs/pred_wind_2steps.nc` vs. `true_wind_2steps.nc`)

- **Grid dimensions:** `batch=1, time=2, lat=181, lon=360, level=13` (surface wind grid: `181 × 360`)
- **Data integrity:** No `NaN` values in predictions or ERA5 ground truth
- **Observed mean vector wind error:** `0.727 m/s` at Step 1 (`+6h`) and `0.825 m/s` at Step 2 (`+12h`)

### 40-Step Rollout (`outputs/pred_wind_40steps.nc` vs. `true_wind_40steps.nc`)

- **Horizon:** 40 steps × 6 hours = 240 hours (10 days)
- **Observed error trend:** Starts below **1 m/s** and compounds smoothly to roughly **5.3–5.5 m/s** mean vector error and **6.4–6.5 m/s** vector RMSE by Day 10.
- **Daily Summary Table:** Regenerate the exact cosine-latitude weighted table directly from `outputs/pred_wind_40steps.nc` and `outputs/true_wind_40steps.nc` by running `python src/evaluate.py` (paste the printed rows below):

| Day | Lead (h) | Vector MAE (m/s) | Vector RMSE (m/s) | Speed MAE (m/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 24h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 2 | 48h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 3 | 72h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 4 | 96h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 5 | 120h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 6 | 144h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 7 | 168h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 8 | 192h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 9 | 216h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |
| 10 | 240h | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* | *run `python src/evaluate.py`* |

---

## Outputs & Artifacts

- **Gitignored large caches (`outputs/`):** `pred_wind_2steps.nc`, `true_wind_2steps.nc`, `pred_wind_40steps.nc`, `true_wind_40steps.nc`
- **Gitignored source weights (`data/`):** `GraphCast_small` checkpoint (`.npz`), `diffs_stddev_by_level.nc`, `mean_by_level.nc`, `stddev_by_level.nc`, ERA5 `res-1.0_levels-13_steps-40` sample (`.nc`)
- **Committed visuals (`figures/`):** `wind_globe.gif`, `globe_static.png`, `error_growth.png` (plus `wind_globe.mp4` if generated and tracked)

---

## Environment & Setup

- **Environment:** `.venv313` (Python 3.13)
- **Key packages:** `weathernext` (`0.3.1.dev0`), `xarray_jax`, `xarray<=2026.2.0`, `jax`, `dm-haiku`, `dm-tree`, `jraph`, `optax`, `chex`, `dask`, `h5netcdf`, `netCDF4`, `scipy`, `trimesh`, `rtree`, `pyproj`, `google-cloud-storage`, `matplotlib`
- **Optional MP4 encoder:** `ffmpeg` (`brew install ffmpeg`) for `--mp4` H.264 export

---

## Reproduction Commands

```zsh
source .venv313/bin/activate
python src/download_data.py
PYTHONPATH=src python src/rollout.py --steps 2
caffeinate -i env PYTHONPATH=src python src/rollout.py --steps 40
python src/evaluate.py
python src/globe.py --steps 40 --frames 120 --particles 6000 --trail 10 --mp4
```

---

## Engineering Notes & Compatibility Fixes

- **`xarray_jax` Python gate:** `gdm-xarray-jax` requires Python `>=3.13`, so the working rollout environment uses `.venv313` rather than the initial `.venv` (Python 3.11).
- **Selective `weathernext` dependencies:** Installed core runtime dependencies (`chex`, `dm-haiku`, `dm-tree`, `jraph`, `optax`, `dask`, `h5netcdf`, `trimesh`, `rtree`, `pyproj`, `matplotlib`) and pinned `xarray<=2026.2.0` to satisfy `weathernext` imports.
- **Keyword arguments in `chunked_prediction`:** Passed `predict_fn` directly to `rollout.chunked_prediction` instead of a positional lambda so `rng`, `inputs`, `targets_template`, and `forcings` match the expected keyword signature.
- **Coordinate normalization in `src/globe.py`:** Sorts latitude ascending and wraps longitudes into `[0, 360)` before bilinear sampling and orthographic projection.

---

## Git Workflow & Push

```zsh
git add README.md src/evaluate.py src/globe.py figures/error_growth.png figures/globe_static.png figures/wind_globe.gif
git status
git commit -m "feat: add cos-lat evaluation, higher-density wind globe, and final README"
git push
```

---

## Next Ideas

- Add cosine-latitude area weighting to `src/evaluate.py` and print a Markdown summary table directly from the NetCDF files *(implemented)*.
- Increase particle count/trail segments and export an H.264 `.mp4` alongside `wind_globe.gif` *(implemented via `--particles`, `--trail`, and `--mp4`)*.
- Add a wind-speed colorbar and timestamp/lead-day HUD overlay directly inside `src/globe.py` frames.
