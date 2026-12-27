import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import shutil
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import numpy as np
import xarray as xr

OUT_DIR = Path("outputs")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def load_wind(steps: int):
    path = OUT_DIR / f"pred_wind_{steps}steps.nc"
    if not path.exists():
        fallback = OUT_DIR / "pred_wind_2steps.nc"
        if not fallback.exists():
            raise FileNotFoundError("No pred_wind_*.nc found in outputs/. Run rollout.py first.")
        print(f"{path.name} not found; using {fallback.name} for preview.")
        path = fallback

    ds = xr.open_dataset(path)
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    u = ds["10m_u_component_of_wind"].values.astype(np.float64)
    v = ds["10m_v_component_of_wind"].values.astype(np.float64)

    # Ensure ascending latitude for interpolation lookups
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        u = u[:, ::-1, :]
        v = v[:, ::-1, :]

    # Normalize longitudes to [0, 360) and sort
    lon_mod = np.mod(lon, 360.0)
    order = np.argsort(lon_mod)
    lon_mod = lon_mod[order]
    u = u[:, :, order]
    v = v[:, :, order]
    return lat, lon_mod, u, v


def interp_wind_at_step(u_steps, v_steps, t_float: float):
    """Linearly interpolate between consecutive 6-hour forecast steps."""
    n = u_steps.shape[0]
    t_clamped = np.clip(t_float, 0.0, max(n - 1, 0))
    i0 = int(np.floor(t_clamped))
    i1 = min(i0 + 1, n - 1)
    alpha = t_clamped - i0
    u = (1.0 - alpha) * u_steps[i0] + alpha * u_steps[i1]
    v = (1.0 - alpha) * v_steps[i0] + alpha * v_steps[i1]
    return u, v


def sample_bilinear(field, lat, lon, p_lat, p_lon):
    """Sample a (lat, lon) grid at particle coordinates."""
    p_lon_mod = np.mod(p_lon, 360.0)
    p_lat_clamped = np.clip(p_lat, lat[0], lat[-1])

    iy = np.searchsorted(lat, p_lat_clamped) - 1
    iy = np.clip(iy, 0, len(lat) - 2)
    y0, y1 = lat[iy], lat[iy + 1]
    wy = np.where(y1 > y0, (p_lat_clamped - y0) / (y1 - y0), 0.0)

    ix = np.searchsorted(lon, p_lon_mod) - 1
    ix = np.clip(ix, 0, len(lon) - 1)
    ix_next = (ix + 1) % len(lon)
    x0, x1 = lon[ix], lon[ix_next]
    span = np.where(x1 >= x0, x1 - x0, (360.0 - x0) + x1)
    wx = np.where(span > 0, np.mod(p_lon_mod - x0, 360.0) / span, 0.0)

    f00 = field[iy, ix]
    f01 = field[iy, ix_next]
    f10 = field[iy + 1, ix]
    f11 = field[iy + 1, ix_next]

    return (
        (1 - wy) * ((1 - wx) * f00 + wx * f01)
        + wy * ((1 - wx) * f10 + wx * f11)
    )


def ortho_project(p_lat, p_lon, lon0_deg: float, lat0_deg: float = 20.0):
    """Orthographic projection; returns (x, y, visible_mask)."""
    phi = np.deg2rad(p_lat)
    lam = np.deg2rad(p_lon)
    lam0 = np.deg2rad(lon0_deg)
    phi0 = np.deg2rad(lat0_deg)

    cos_c = (
        np.sin(phi0) * np.sin(phi)
        + np.cos(phi0) * np.cos(phi) * np.cos(lam - lam0)
    )
    x = np.cos(phi) * np.sin(lam - lam0)
    y = np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam - lam0)
    return x, y, cos_c > 0.0


def render_static_preview(lat, lon, u0, v0, out_path: Path):
    speed = np.hypot(u0, v0)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    x, y, vis = ortho_project(lat_grid, lon_grid, lon0_deg=0.0)
    speed_vis = np.where(vis, speed, np.nan)

    fig, ax = plt.subplots(figsize=(6, 6), facecolor="#050811")
    ax.set_facecolor("#050811")
    im = ax.pcolormesh(x, y, speed_vis, cmap="inferno", vmin=0, vmax=18, shading="auto")
    circle = plt.Circle((0, 0), 1.0, color="#3b4d6b", fill=False, linewidth=1.5)
    ax.add_patch(circle)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("10m Wind Speed (m/s)", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved static globe preview: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--mp4", action="store_true", help="Also export figures/wind_globe.mp4 (H.264)")
    parser.add_argument("--particles", type=int, default=6000)
    parser.add_argument("--trail", type=int, default=10)
    args = parser.parse_args()

    lat, lon, u_steps, v_steps = load_wind(args.steps)
    render_static_preview(lat, lon, u_steps[0], v_steps[0], FIG_DIR / "globe_static.png")

    rng = np.random.default_rng(42)
    p_lat = np.rad2deg(np.arcsin(rng.uniform(-0.85, 0.85, size=args.particles)))
    p_lon = rng.uniform(0.0, 360.0, size=args.particles)
    age = rng.integers(0, 35, size=args.particles)

    # Ring buffer of recent (lat, lon) positions for short trails
    trail_lat = np.repeat(p_lat[None, :], args.trail, axis=0)
    trail_lon = np.repeat(p_lon[None, :], args.trail, axis=0)

    # Precompute background speed grid on a coarse orthographic mesh
    res = 160
    gx = np.linspace(-1.0, 1.0, res)
    gy = np.linspace(-1.0, 1.0, res)
    GX, GY = np.meshgrid(gx, gy)
    R2 = GX**2 + GY**2
    mask = R2 <= 1.0
    rho = np.sqrt(np.clip(R2, 0.0, 1.0))
    c = np.arcsin(np.clip(rho, 0.0, 1.0))
    phi0 = np.deg2rad(20.0)
    g_lat = np.rad2deg(
        np.arcsin(
            np.clip(
                np.cos(c) * np.sin(phi0)
                + np.where(rho > 1e-6, GY * np.sin(c) * np.cos(phi0) / np.maximum(rho, 1e-6), 0.0),
                -1.0,
                1.0,
            )
        )
    )

    fig, ax = plt.subplots(figsize=(6.5, 6.5), facecolor="#050811")
    ax.set_facecolor("#050811")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")

    bg = ax.imshow(
        np.zeros((res, res)),
        extent=(-1, 1, -1, 1),
        origin="lower",
        cmap="magma",
        vmin=0,
        vmax=18,
        alpha=0.85,
    )
    ax.add_patch(plt.Circle((0, 0), 1.0, color="#49658a", fill=False, linewidth=1.4))
    trail_lines = [
        ax.plot([], [], color="white", alpha=(k + 1) / (args.trail + 1) * 0.75, linewidth=0.9)[0]
        for k in range(args.trail - 1)
    ]

    max_t = max(args.steps - 1, 1)
    dt_deg_per_ms = 0.25

    def update(frame):
        nonlocal p_lat, p_lon, age, trail_lat, trail_lon

        lon0 = (frame * 360.0 / args.frames) % 360.0
        t_sim = (frame / max(args.frames - 1, 1)) * max_t
        u_grid, v_grid = interp_wind_at_step(u_steps, v_steps, t_sim)

        # Background heatmap
        lam0 = np.deg2rad(lon0)
        sin_c = np.sin(c)
        cos_c = np.cos(c)
        denom = cos_c * np.cos(phi0) - GY * sin_c * np.sin(phi0)
        g_lon = np.rad2deg(lam0 + np.arctan2(GX * sin_c, denom))
        speed_bg = sample_bilinear(np.hypot(u_grid, v_grid), lat, lon, g_lat, g_lon)
        speed_bg = np.where(mask, speed_bg, np.nan)
        bg.set_data(speed_bg)

        # Advect particles
        u_p = sample_bilinear(u_grid, lat, lon, p_lat, p_lon)
        v_p = sample_bilinear(v_grid, lat, lon, p_lat, p_lon)
        dlat = (v_p * dt_deg_per_ms)
        dlon = (u_p * dt_deg_per_ms) / np.maximum(np.cos(np.deg2rad(p_lat)), 0.2)

        p_lat = np.clip(p_lat + dlat, -85.0, 85.0)
        p_lon = np.mod(p_lon + dlon, 360.0)

        # Respawn aged particles
        age += 1
        respawn = age > 35
        if np.any(respawn):
            cnt = int(respawn.sum())
            p_lat[respawn] = np.rad2deg(np.arcsin(rng.uniform(-0.85, 0.85, size=cnt)))
            p_lon[respawn] = rng.uniform(0.0, 360.0, size=cnt)
            age[respawn] = 0
            trail_lat[:, respawn] = p_lat[respawn]
            trail_lon[:, respawn] = p_lon[respawn]

        trail_lat = np.roll(trail_lat, -1, axis=0)
        trail_lon = np.roll(trail_lon, -1, axis=0)
        trail_lat[-1] = p_lat
        trail_lon[-1] = p_lon

        # Draw short white trail segments only on visible hemisphere
        for k in range(args.trail - 1):
            x0, y0, v0 = ortho_project(trail_lat[k], trail_lon[k], lon0)
            x1, y1, v1 = ortho_project(trail_lat[k + 1], trail_lon[k + 1], lon0)
            keep = v0 & v1 & (np.abs(x1 - x0) < 0.25) & (np.abs(y1 - y0) < 0.25)
            xs = np.empty(keep.sum() * 3)
            ys = np.empty(keep.sum() * 3)
            if keep.any():
                idx = np.flatnonzero(keep)
                xs[0::3] = x0[idx]
                xs[1::3] = x1[idx]
                xs[2::3] = np.nan
                ys[0::3] = y0[idx]
                ys[1::3] = y1[idx]
                ys[2::3] = np.nan
            trail_lines[k].set_data(xs, ys)

        return [bg, *trail_lines]

    anim = FuncAnimation(fig, update, frames=args.frames, interval=60, blit=False)
    out_gif = FIG_DIR / "wind_globe.gif"
    anim.save(out_gif, writer=PillowWriter(fps=15))
    print(f"Saved animated globe: {out_gif}")

    if args.mp4:
        if shutil.which("ffmpeg"):
            out_mp4 = FIG_DIR / "wind_globe.mp4"
            writer = FFMpegWriter(fps=24, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
            anim.save(out_mp4, writer=writer)
            print(f"Saved H.264 MP4: {out_mp4}")
        else:
            print("Skipping MP4 export: ffmpeg not found (install via: brew install ffmpeg)")
    plt.close(fig)


if __name__ == "__main__":
    main()
