<div align="center">

# GraphCast Wind Globe

**Local 10-day 10m surface wind forecasting with DeepMind's `GraphCast_small`, ERA5 error diagnostics, and an animated orthographic particle globe.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#environment--setup)
[![JAX](https://img.shields.io/badge/JAX-CPU%20Rollout-6E4AFF?logo=google&logoColor=white)](#architecture)
[![Grid](https://img.shields.io/badge/Grid-181%20%C3%97%20360%20(1%C2%B0)-0EA5E9)](#outputs--artifacts)
[![Horizon](https://img.shields.io/badge/Forecast-40%20Steps%20(10%20Days)-10B981)](#outputs--artifacts)

<br>

<img src="figures/wind_globe.gif" alt="Spinning Orthographic Wind Globe" width="460" />

<br>

<img src="figures/error_growth.png" alt="GraphCast_small 10-Day Rollout Error Growth vs ERA5" width="760" />

</div>

---

## Highlights

- **Zero-training local rollout:** Runs pretrained `GraphCast_small` weights on Apple Silicon CPU using a `NaN`-masked `targets_template` so the model only sees the initial two ERA5 time steps.
- **Cached forecast artifacts:** Saves both 2-step (12h) smoke tests and 40-step (10-day) `10m_u_component_of_wind` / `10m_v_component_of_wind` grids alongside matching ERA5 ground truth in `outputs/`.
- **Error-growth verification:** Tracks compounding vector wind error and RMSE across 6-hour steps up to Day 10 (starting under **1 m/s** and growing to roughly **5.3–5.5 m/s** mean error / **6.4–6.5 m/s** RMSE).
- **Custom orthographic renderer:** Linearly interpolates between 6-hour steps, projects wind speed onto a spinning globe, and advects particles with short fading trails.

---

## Visual Gallery

| Animated Particle Globe | Static Speed Heatmap | Error Growth Curve |
| :---: | :---: | :---: |
| ![Wind Globe GIF](figures/wind_globe.gif) | ![Static Globe](figures/globe_static.png) | ![Error Growth](figures/error_growth.png) |
| Interpolated 6h advection | Initial `181 × 360` speed field | Vector error & RMSE vs. ERA5 |

---

## Architecture

```text
ERA5 Sample (res-1.0_levels-13_steps-40.nc)
        │
        ▼
  data_utils.extract_inputs_targets_forcings  (2 input steps, NaN target template)
        │
        ▼
  GraphCast ──▶ Bfloat16Cast ──▶ InputsAndResiduals ──▶ autoregressive.Predictor
        │
        ├──▶ outputs/pred_wind_40steps.nc   ──▶ src/evaluate.py ──▶ figures/error_growth.png
        └──▶ 10m u/v (181 × 360 × 40)       ──▶ src/globe.py    ──▶ figures/wind_globe.gif

