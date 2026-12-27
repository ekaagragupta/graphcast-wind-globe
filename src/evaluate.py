from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

OUT_DIR = Path("outputs")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def main():
    pred = xr.open_dataset(OUT_DIR / "pred_wind_40steps.nc")
    true = xr.open_dataset(OUT_DIR / "true_wind_40steps.nc")

    lat = pred["lat"].values.astype(np.float64)
    u_p = pred["10m_u_component_of_wind"].values.astype(np.float64)
    v_p = pred["10m_v_component_of_wind"].values.astype(np.float64)
    u_t = true["10m_u_component_of_wind"].values.astype(np.float64)
    v_t = true["10m_v_component_of_wind"].values.astype(np.float64)

    # Cosine-latitude area weights: shape (1, lat, 1)
    weights_1d = np.clip(np.cos(np.deg2rad(lat)), 0.0, None)
    weights_1d /= weights_1d.sum()
    w = weights_1d[None, :, None]

    sq_err = (u_p - u_t) ** 2 + (v_p - v_t) ** 2
    vec_err = np.sqrt(sq_err)
    spd_err = np.abs(np.hypot(u_p, v_p) - np.hypot(u_t, v_t))

    # Area-weighted averages across (lat, lon) per 6h step
    step_vec_mae = (vec_err * w).sum(axis=(1, 2))
    step_rmse = np.sqrt((sq_err * w).sum(axis=(1, 2)))
    step_spd_mae = (spd_err * w).sum(axis=(1, 2))

    n_steps = vec_err.shape[0]
    n_days = n_steps // 4

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    hours = np.arange(1, n_steps + 1) * 6
    ax.plot(hours / 24, step_vec_mae, label="Area-weighted vector MAE (m/s)", linewidth=2)
    ax.plot(hours / 24, step_rmse, label="Area-weighted vector RMSE (m/s)", linewidth=1.8, linestyle="--")
    ax.plot(hours / 24, step_spd_mae, label="Area-weighted |speed| MAE (m/s)", linewidth=1.5, linestyle=":")
    ax.set_xlabel("Forecast lead time (days)")
    ax.set_ylabel("10m wind error (m/s)")
    ax.set_title("GraphCast_small 10-Day Rollout Error Growth vs. ERA5 (cos-lat weighted)")
    ax.set_xticks(range(0, n_days + 1))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_fig = FIG_DIR / "error_growth.png"
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)

    print("\n| Day | Lead (h) | Vector MAE (m/s) | Vector RMSE (m/s) | Speed MAE (m/s) |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for d in range(1, n_days + 1):
        sl = slice((d - 1) * 4, d * 4)
        print(
            f"| {d:2d} | {d * 24:3d}h | "
            f"{step_vec_mae[sl].mean():.3f} | "
            f"{step_rmse[sl].mean():.3f} | "
            f"{step_spd_mae[sl].mean():.3f} |"
        )
    print(f"\nSaved plot: {out_fig}")


if __name__ == "__main__":
    main()
