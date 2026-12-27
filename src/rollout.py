
import argparse
import time
from pathlib import Path

import jax
import numpy as np
import xarray as xr

from weathernext.utils import data_utils
from weathernext.utils import rollout
from model import build_predictor

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def load_era5(data_dir: Path = DATA_DIR) -> xr.Dataset:
    matches = list(data_dir.glob("*res-1.0_levels-13_steps-40*.nc"))
    if not matches:
        raise FileNotFoundError(f"No ERA5 sample .nc file found in {data_dir}")
    print(f"Loading ERA5 data: {matches[0].name}")
    return xr.open_dataset(matches[0]).load()


def main():
    parser = argparse.ArgumentParser(description="Run GraphCast autoregressive rollout.")
    parser.add_argument("--steps", type=int, default=2, help="Number of 6h forecast steps (default: 2)")
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    era5 = load_era5()
    predict_fn, _, task_config = build_predictor()

    # Slice 2 input steps (t=-6h, t=0h) + `steps` target steps
    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        era5,
        target_lead_times=slice("6h", f"{args.steps * 6}h"),
        **vars(task_config),
    )

    print(f"Inputs  sizes: {dict(inputs.sizes)}")
    print(f"Targets sizes: {dict(targets.sizes)}")
    print(f"Running {args.steps}-step ({args.steps * 6}h) rollout on CPU...")

    t0 = time.time()
    predictions = rollout.chunked_prediction(
        lambda rng, inp, tgt_tmpl, frc: predict_fn(rng, inp, tgt_tmpl, frc),
        rng=jax.random.PRNGKey(0),
        inputs=inputs,
        targets_template=targets * np.nan,  # mask ground truth so model only sees 2 input steps
        forcings=forcings,
    )
    elapsed = time.time() - t0
    print(f"Rollout finished in {elapsed:.1f}s")

    # Pull out 10m surface wind components (u = east-west, v = north-south)
    wind_vars = ["10m_u_component_of_wind", "10m_v_component_of_wind"]
    pred_wind = predictions[wind_vars].squeeze("batch", drop=True)
    true_wind = targets[wind_vars].squeeze("batch", drop=True)

    # Save both prediction and matching ERA5 truth to outputs/
    out_pred = OUT_DIR / f"pred_wind_{args.steps}steps.nc"
    out_true = OUT_DIR / f"true_wind_{args.steps}steps.nc"
    pred_wind.to_netcdf(out_pred)
    true_wind.to_netcdf(out_true)

    # Quick sanity check
    u = pred_wind["10m_u_component_of_wind"].values
    v = pred_wind["10m_v_component_of_wind"].values
    u_true = true_wind["10m_u_component_of_wind"].values
    v_true = true_wind["10m_v_component_of_wind"].values

    speed_err = np.sqrt((u - u_true) ** 2 + (v - v_true) ** 2)
    print(f"\nSaved: {out_pred} & {out_true}")
    print(f"Wind grid shape per step: {u.shape[1:]}  (expected: (181, 360))")
    print(f"Contains NaNs? Pred: {np.isnan(u).any()} | True: {np.isnan(u_true).any()}")
    print(f"Mean vector wind error per step (m/s):")
    for i in range(args.steps):
        print(f"  Step {i + 1:2d} (+{(i + 1) * 6:3d}h): {speed_err[i].mean():.3f} m/s")


if __name__ == "__main__":
    main()

