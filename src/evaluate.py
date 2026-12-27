from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

OUT_DIR = Path("outputs")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

pred = xr.open_dataset(OUT_DIR / "pred_wind_40steps.nc")
true = xr.open_dataset(OUT_DIR / "true_wind_40steps.nc")

u_p = pred["10m_u_component_of_wind"].values
v_p = pred["10m_v_component_of_wind"].values
u_t = true["10m_u_component_of_wind"].values
v_t = true["10m_v_component_of_wind"].values

# Vector wind error magnitude per step: (steps, lat, lon)
vec_err = np.sqrt((u_p - u_t) ** 2 + (v_p - v_t) ** 2)
n_steps = vec_err.shape[0]
n_days = n_steps // 4

step_mean = vec_err.mean(axis=(1, 2))
step_rmse = np.sqrt(((u_p - u_t) ** 2 + (v_p - v_t) ** 2).mean(axis=(1, 2)))

days = np.arange(1, n_days + 1)
daily_mean = np.array([step_mean[(d - 1) * 4 : d * 4].mean() for d in days])
daily_rmse = np.array([step_rmse[(d - 1) * 4 : d * 4].mean() for d in days])

for d, m, r in zip(days, daily_mean, daily_rmse):
    print(f"Day {d:2d}: mean_vec_err={m:.3f} m/s | rmse={r:.3f} m/s")

fig, ax = plt.subplots(figsize=(8, 4.5))
hours = np.arange(1, n_steps + 1) * 6
ax.plot(hours / 24, step_mean, label="Mean vector error (m/s)", linewidth=2)
ax.plot(hours / 24, step_rmse, label="Vector RMSE (m/s)", linewidth=1.8, linestyle="--")
ax.set_xlabel("Forecast lead time (days)")
ax.set_ylabel("10m wind error (m/s)")
ax.set_title("GraphCast_small 10-Day Rollout Error Growth vs. ERA5")
ax.set_xticks(range(0, n_days + 1))
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

out_fig = FIG_DIR / "error_growth.png"
fig.savefig(out_fig, dpi=160)
print(f"Saved plot: {out_fig}")
