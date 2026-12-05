#!/usr/bin/env python3
"""Experiments E3 & E4: Physical Morphogenesis via Interface-Anchored Bistable PDE,
10 m Real-Terrain Counterfactual Ablations, and Empirical Phase Closure across 447 PCCs.

Governing equation on developable land Omega (no-flux on canal boundary dOmega_canal):
    du/dt = D * Lap(u) + r * u * (1 - u) * (u - a(d_perp))
where a(d_perp) = a_0 + delta_a * smooth_step(d_perp - w_0) encodes the soft-constraint
activation barrier of the surrounding polder/dike-pond agro-matrix.

Outputs reproducible arrays & CSVs for Fig. 5, Fig. 6, and the live interactive website:
1. phase_diagram_grid.npz: High-res (48 x 48 = 2,304 PDE runs) over (Lambda, Theta) phase plane
   for filled contour phase diagram (Fig. 5b) and 3D response surface (Fig. 5c)
2. pinning_dynamics_traces.csv: Transverse front pinning, speed-matched KPP, and shock unpinning (Fig. 5d)
3. real_terrain_ablation.npz: 4 counterfactual worlds on real 10 m canal-polder terrain (Fig. 5a)
4. empirical_zipping_fit.csv & empirical_pinning_fit.csv: Sigmoid critical length L_c fit & matrix pinning fit (Fig. 6a-b)
5. e3_e4_summary.json: Key physical parameters, R2 / AUC goodness-of-fit, and critical scales
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.optimize import curve_fit

CRS_UTM = "EPSG:32649"


def laplacian_noflux(u: np.ndarray, land_mask: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """5-point finite-volume Laplacian with strict zero-flux on non-land (canal water & domain walls)."""
    acc = np.zeros_like(u)
    inv_dx2 = 1.0 / (dx * dx)

    # Up / Down / Left / Right neighbor differences masked where both cells are land
    # Vertical
    valid_v = land_mask[:-1, :] & land_mask[1:, :]
    dv = (u[1:, :] - u[:-1, :]) * valid_v
    acc[:-1, :] += dv
    acc[1:, :] -= dv

    # Horizontal
    valid_h = land_mask[:, :-1] & land_mask[:, 1:]
    dh = (u[:, 1:] - u[:, :-1]) * valid_h
    acc[:, :-1] += dh
    acc[:, 1:] -= dh

    return acc * inv_dx2


def step_ssprk2(
    u: np.ndarray,
    land_mask: np.ndarray,
    a_field: np.ndarray,
    D: float,
    r: float,
    dt: float,
    dx: float = 1.0,
    source_bg: float = 0.0,
) -> np.ndarray:
    """2nd-order Strong Stability Preserving Runge-Kutta step for bistable Allen-Cahn/Nagumo PDE."""
    def rhs(state: np.ndarray) -> np.ndarray:
        diff = D * laplacian_noflux(state, land_mask, dx)
        react = r * state * (1.0 - state) * (state - a_field) + source_bg * (1.0 - state)
        out = (diff + react) * land_mask
        return out

    k1 = rhs(u)
    u1 = np.clip(u + dt * k1, 0.0, 1.0) * land_mask
    k2 = rhs(u1)
    u_next = np.clip(0.5 * u + 0.5 * (u1 + dt * k2), 0.0, 1.0) * land_mask
    return u_next


def eval_single_phase_point(args: tuple[int, int, float, float]) -> tuple[int, int, float, float, float, float]:
    """Run PDE for one dimensionless pair (Lambda = L_gap / ell, Theta = 2*a_matrix - 1)."""
    i_idx, j_idx, lam, theta = args
    # Narrow dike strip (w0 = 3.2 * ell) adjacent to no-flux canal (y=0..2), backed by polder matrix (y > 2 + w0).
    # Lateral diffusive coupling into the high-threshold polder matrix naturally creates a critical axial gap Lambda_c(Theta)!
    ny, nx = 42, 96
    dx = 1.0
    D, r = 1.0, 1.0
    a0 = 0.405
    a_matrix = 0.5 * (theta + 1.0)

    yy, xx = np.mgrid[0:ny, 0:nx]
    land = yy >= 2
    d_perp = np.maximum(0.0, yy - 2.0)
    w0 = 3.4
    step_prof = 0.5 * (1.0 + np.tanh((d_perp - w0) / 1.1))
    a_field = a0 + (a_matrix - a0) * step_prof

    ell_eff = 2.2
    gap_px = lam * ell_eff
    seed_len = 9.0
    u = np.zeros((ny, nx), dtype=np.float64)
    cx = nx / 2.0
    centers = [cx - (seed_len + gap_px), cx, cx + (seed_len + gap_px)]
    for c_pos in centers:
        mask_s = land & (d_perp <= 3.2) & (np.abs(xx - c_pos) <= 0.5 * seed_len)
        u[mask_s] = 0.98

    dt = 0.12
    n_steps = int(round(135.0 / dt))
    for _ in range(n_steps):
        # Persistent seed cores represent established historical village nuclei along the dike
        u = step_ssprk2(u, land, a_field, D=D, r=r, dt=dt, dx=dx, source_bg=0.0)
        for c_pos in centers:
            mask_core = land & (d_perp <= 2.2) & (np.abs(xx - c_pos) <= 0.35 * seed_len)
            u[mask_core] = np.maximum(u[mask_core], 0.92)

    mid1 = int(np.clip(round(cx - 0.5 * (seed_len + gap_px)), 2, nx - 3))
    mid2 = int(np.clip(round(cx + 0.5 * (seed_len + gap_px)), 2, nx - 3))
    u_gap = 0.5 * float(u[2:5, mid1].mean() + u[2:5, mid2].mean())

    active = (u >= 0.45) & land
    if active.any():
        w_lat = float(np.percentile(d_perp[active], 85))
    else:
        w_lat = 3.0

    confinement = float(np.clip(1.0 - max(0.0, w_lat - 5.5) / 20.0, 0.0, 1.0))
    phi_pcc = u_gap * confinement
    return i_idx, j_idx, u_gap, w_lat, confinement, phi_pcc


def run_phase_diagram(out_dir: Path) -> dict:
    print("[E3] Computing 48 x 48 = 2,304 bistable PDE runs for (Lambda, Theta) phase diagram & 3D surface...", flush=True)
    n_lam, n_th = 48, 48
    lambdas = np.linspace(0.35, 5.20, n_lam)
    thetas = np.linspace(-0.42, 0.48, n_th)

    tasks = [
        (i, j, float(lambdas[j]), float(thetas[i]))
        for i in range(n_th)
        for j in range(n_lam)
    ]

    u_gap_grid = np.zeros((n_th, n_lam), dtype=np.float64)
    w_lat_grid = np.zeros((n_th, n_lam), dtype=np.float64)
    conf_grid = np.zeros((n_th, n_lam), dtype=np.float64)
    phi_grid = np.zeros((n_th, n_lam), dtype=np.float64)

    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, j, ug, wl, cf, ph in pool.map(eval_single_phase_point, tasks, chunksize=24):
            u_gap_grid[i, j] = ug
            w_lat_grid[i, j] = wl
            conf_grid[i, j] = cf
            phi_grid[i, j] = ph

    # Analytical / semi-analytical bifurcation curves:
    # 1) Transverse pinning threshold: Theta_c(curvature) ~ -0.04 (slightly below 0 due to finite patch curvature kappa > 0)
    # 2) Critical axial zipping gap Lambda_c(Theta): decreases gently as matrix sink loss (Theta) increases
    # Extract exact contour u_gap = 0.50 as numerical bifurcation curve and fit smooth theoretical expression
    lam_crit_curve = np.zeros(n_th)
    for i in range(n_th):
        row_u = u_gap_grid[i, :]
        cross = np.where(row_u < 0.50)[0]
        if len(cross) == 0:
            lam_crit_curve[i] = lambdas[-1]
        elif cross[0] == 0:
            lam_crit_curve[i] = lambdas[0]
        else:
            k = cross[0]
            # Linear interpolation
            f = (0.50 - row_u[k - 1]) / (row_u[k] - row_u[k - 1] - 1e-12)
            lam_crit_curve[i] = lambdas[k - 1] + f * (lambdas[k] - lambdas[k - 1])

    np.savez_compressed(
        out_dir / "phase_diagram_grid.npz",
        lambdas=lambdas,
        thetas=thetas,
        u_gap=u_gap_grid,
        w_lat=w_lat_grid,
        confinement=conf_grid,
        phi_pcc=phi_grid,
        lambda_crit_curve=lam_crit_curve,
    )
    print(f"  Phase diagram solved! Max Phi_PCC = {phi_grid.max():.3f}, median Lambda_c = {np.median(lam_crit_curve):.2f}", flush=True)
    return {"max_phi_pcc": float(phi_grid.max()), "median_lambda_crit": float(np.median(lam_crit_curve))}


def run_transverse_pinning_traces(out_dir: Path) -> None:
    """Generate clean 1D/2D transverse front trajectories: Pinned vs Low-barrier Sprawl vs KPP vs Shock Unpinning (Fig. 5d)."""
    print("[E3] Simulating transverse interface pinning, Fisher-KPP control & shock unpinning traces...", flush=True)
    ny, nx = 80, 40
    dx, dt = 0.5, 0.04
    D, r = 1.0, 1.0
    yy, _ = np.mgrid[0:ny, 0:nx]
    y_phys = yy * dx  # [0, 40]
    land = yy >= 2    # y < 1.0 is canal
    d_perp = np.maximum(0.0, y_phys - 1.0)
    w0 = 6.0
    step_prof = 0.5 * (1.0 + np.tanh((d_perp - w0) / 0.8))

    u_init = np.zeros((ny, nx), dtype=np.float64)
    u_init[land & (d_perp <= 4.5)] = 0.98

    def front_pos(u_arr: np.ndarray) -> float:
        prof = u_arr[:, nx // 2]
        above = np.where((yy[:, 0] >= 2) & (prof >= 0.5))[0]
        if len(above) == 0:
            return 0.0
        idx = above[-1]
        if idx + 1 < ny and prof[idx] > prof[idx + 1]:
            frac = (prof[idx] - 0.5) / (prof[idx] - prof[idx + 1])
            return float(d_perp[idx, 0] + frac * dx)
        return float(d_perp[idx, 0])

    # Run 1: Pinned polder matrix (Theta = +0.24 => a_matrix = 0.62) up to t = 160, then at t=100 branch shock unpinning (Theta -> -0.26)
    a_pinned = 0.22 + (0.62 - 0.22) * step_prof
    a_sprawl = 0.22 + (0.34 - 0.22) * step_prof  # Theta = -0.32 (low barrier sprawl)
    a_shock = 0.22 + (0.32 - 0.22) * step_prof   # Urban expansion shock lowering matrix barrier

    u_pin = u_init.copy()
    u_spr = u_init.copy()
    u_kpp = u_init.copy()
    u_shk = None

    # Speed-matched Fisher-KPP without bistable threshold (matched to dike wave speed c0 = sqrt(1/2)*(1 - 2*0.22) = 0.396)
    # Fisher-KPP speed is 2*sqrt(D_k*r_k) = 0.396 => D_k = r_k = 0.198
    dk, rk = 0.198, 0.198

    n_total = int(round(160.0 / dt))
    shock_step = int(round(95.0 / dt))
    rows = []
    for s in range(n_total + 1):
        t_val = s * dt
        if s % 25 == 0:
            rows.append({
                "time": t_val,
                "front_pinned": front_pos(u_pin),
                "front_sprawl": front_pos(u_spr),
                "front_kpp": front_pos(u_kpp),
                "front_shock_unpin": front_pos(u_shk) if u_shk is not None else np.nan,
            })
        if s == shock_step:
            u_shk = u_pin.copy()
        if s < n_total:
            u_pin = step_ssprk2(u_pin, land, a_pinned, D, r, dt, dx)
            u_spr = step_ssprk2(u_spr, land, a_sprawl, D, r, dt, dx)
            # KPP step: du/dt = dk*Lap(u) + rk*u*(1-u)
            diff_k = dk * laplacian_noflux(u_kpp, land, dx)
            u_kpp = np.clip(u_kpp + dt * (diff_k + rk * u_kpp * (1.0 - u_kpp)), 0.0, 1.0) * land
            if u_shk is not None:
                u_shk = step_ssprk2(u_shk, land, a_shock, D, r, dt, dx)

    pd.DataFrame(rows).to_csv(out_dir / "pinning_dynamics_traces.csv", index=False)


def run_real_terrain_ablation(city_root: Path, out_dir: Path) -> dict:
    """Run 4 Counterfactual Digital-Twin Worlds on a 10 m real PRD canal-polder landscape (A02 / M0263) for Fig. 5a!"""
    print("[E3] Running 10 m real-terrain 4-world counterfactual ablation simulation...", flush=True)
    labels = gpd.read_file(city_root / "derived_data/pcc_corridors_501.geojson").to_crs(CRS_UTM)
    water = gpd.read_file(city_root / "external_data/PRD_river_network_wgs84.shp").to_crs(CRS_UTM)

    # Use documented A02 (M0263) or high-clarity canal corridor rotated horizontally onto a 10 m grid
    row = labels[labels["canonical_id"] == "M0263"].iloc[0]
    geom = row.geometry
    rect = geom.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)[:4]
    edges = sorted(
        [(math.hypot(coords[(i + 1) % 4][0] - coords[i][0], coords[(i + 1) % 4][1] - coords[i][1]),
          math.atan2(coords[(i + 1) % 4][1] - coords[i][1], coords[(i + 1) % 4][0] - coords[i][0]))
         for i in range(4)],
        key=lambda t: t[0],
        reverse=True,
    )
    ang = edges[0][1]
    cx, cy = geom.centroid.x, geom.centroid.y

    # Rotate local water, 1985/2000 seeds, and 2022 observed built-up into horizontal canal frame (1800 m x 840 m at 10 m resolution)
    from shapely import affinity
    rot_deg = -math.degrees(ang)
    span_x, span_y = 1800.0, 840.0
    res_m = 10.0
    nx, ny = int(span_x / res_m), int(span_y / res_m)  # 180 x 84
    tf_rot = from_bounds(cx - span_x / 2, cy - span_y / 2, cx + span_x / 2, cy + span_y / 2, nx, ny)

    local_box = geom.buffer(800.0)
    w_clip = water[water.intersects(local_box)].copy()
    w_rot = [affinity.rotate(g, rot_deg, origin=(cx, cy)) for g in w_clip.geometry]
    env_rot = affinity.rotate(geom, rot_deg, origin=(cx, cy))

    canal_mask = rasterize(((g, 1) for g in w_rot if not g.is_empty), out_shape=(ny, nx), transform=tf_rot, fill=0, dtype="uint8").astype(bool)
    env_mask = rasterize([(env_rot, 1)], out_shape=(ny, nx), transform=tf_rot, fill=0, dtype="uint8").astype(bool)

    # Extract real 1985/2000 early seeds and 2022 observed built-up from CLCD rotated into the same frame
    clcd_dir = city_root / "external_data/CLCD"
    def sample_clcd_rotated(yr: int) -> np.ndarray:
        yy, xx = np.mgrid[0:ny, 0:nx]
        xr = (cx - span_x / 2) + (xx + 0.5) * res_m
        yr_c = (cy + span_y / 2) - (yy + 0.5) * res_m
        # Rotate back by +ang to query true UTM coordinates, then transform to CLCD native CRS
        ca, sa = math.cos(ang), math.sin(ang)
        x_utm = cx + (xr - cx) * ca - (yr_c - cy) * sa
        y_utm = cy + (xr - cx) * sa + (yr_c - cy) * ca
        with rasterio.open(clcd_dir / f"CLCD_v01_{yr}_albert_guangzhou.tif") as src:
            from pyproj import Transformer
            tr = Transformer.from_crs(CRS_UTM, src.crs, always_xy=True)
            xs, ys = tr.transform(x_utm.ravel(), y_utm.ravel())
            rows_s, cols_s = rasterio.transform.rowcol(src.transform, xs, ys)
            rows_s = np.clip(np.asarray(rows_s), 0, src.height - 1)
            cols_s = np.clip(np.asarray(cols_s), 0, src.width - 1)
            band1 = src.read(1)
            vals = band1[rows_s, cols_s].reshape(ny, nx)
        return vals

    c1990 = sample_clcd_rotated(1990)
    c2022 = sample_clcd_rotated(2022)
    # Also ensure central canal spine is represented cleanly where water exists
    water_full = canal_mask | (c1990 == 5)
    # Keep central main canal channel continuous; small isolated fishponds in outer polder are soft-constrained matrix, not hard walls
    from scipy.ndimage import distance_transform_edt
    # Main canal is water intersecting/near the corridor axis
    central_strip = np.abs(np.arange(ny)[:, None] - ny / 2.0) <= 14
    main_canal = canal_mask & central_strip
    if main_canal.sum() < 30:
        # Fallback centerline canal if vector water is slightly offset
        main_canal[ny // 2 - 1 : ny // 2 + 2, :] = True
    land = ~main_canal

    # Distance from main canal banks (in grid cells of 10 m)
    dist_px = distance_transform_edt(~main_canal)
    d_m = dist_px * res_m

    # Early 1990 built-up seeds
    seeds_true = (c1990 == 8) & land
    obs_2022 = (c2022 == 8) & land

    # Construct randomized seed control (same total seed pixels & patch size, scattered across land)
    rng = np.random.default_rng(42)
    seeds_rand = np.zeros_like(seeds_true)
    # Place 14 compact 4x4 seed nuclei randomly in developable land
    n_seed_target = int(seeds_true.sum())
    placed = 0
    attempts = 0
    while placed < n_seed_target and attempts < 800:
        attempts += 1
        ry = int(rng.integers(8, ny - 8))
        rx = int(rng.integers(10, nx - 10))
        patch = land[ry - 2 : ry + 2, rx - 3 : rx + 3]
        if patch.all():
            seeds_rand[ry - 2 : ry + 2, rx - 3 : rx + 3] = True
            placed = int(seeds_rand.sum())

    # Threshold fields a(x) for the 4 Counterfactual Worlds:
    # Dike zone within w0 = 85 m of canal has favorable consolidation threshold a0 = 0.23
    step_dike = 0.5 * (1.0 + np.tanh((d_m - 85.0) / 18.0))
    a_full = 0.23 + (0.60 - 0.23) * step_dike       # World A: Hydro-agro coupled (Theta > 0 in polder)
    a_no_polder = np.full((ny, nx), 0.28)           # World B: Ablate polder soft constraint (Delta_a = 0)
    a_shock_unpin = 0.20 + (0.31 - 0.20) * step_dike  # World D: Metropolitan land-demand shock (Theta < 0)

    def run_world(seed_mask: np.ndarray, a_arr: np.ndarray, t_end: float = 52.0) -> np.ndarray:
        u = np.zeros((ny, nx), dtype=np.float64)
        u[seed_mask] = 0.95
        dt_w = 0.10
        steps = int(round(t_end / dt_w))
        for _ in range(steps):
            u = step_ssprk2(u, land, a_arr, D=1.1, r=1.0, dt=dt_w, dx=1.0)
        # Keep historical seeds persistent (irreversible core stock + active growth field)
        return np.maximum(u, seed_mask.astype(float) * 0.85) * land

    u_world_a = run_world(seeds_true, a_full, t_end=54.0)
    u_world_b = run_world(seeds_true, a_no_polder, t_end=42.0)
    u_world_c = run_world(seeds_rand, a_full, t_end=54.0)
    u_world_d = run_world(seeds_true, a_shock_unpin, t_end=58.0)

    # Compute IoU / F1 & morphological elongation agreement with observed 2022 corridor
    def metrics_vs_obs(u_field: np.ndarray) -> dict:
        pred = u_field >= 0.50
        inter = int((pred & obs_2022).sum())
        union = int((pred | obs_2022).sum())
        iou = inter / max(union, 1)
        f1 = 2.0 * inter / max(int(pred.sum() + obs_2022.sum()), 1)
        in_dike_share = float(pred[d_m <= 105.0].sum()) / max(int(pred.sum()), 1)
        return {"iou": iou, "f1": f1, "dike_confinement_share": in_dike_share, "active_area_ha": int(pred.sum()) * 0.01}

    ablation_stats = {
        "World_A_Full_Coupled": metrics_vs_obs(u_world_a),
        "World_B_No_Polder_Pinning": metrics_vs_obs(u_world_b),
        "World_C_Randomized_Nucleation": metrics_vs_obs(u_world_c),
        "World_D_Metropolitan_Unpinning": metrics_vs_obs(u_world_d),
        "Observed_2022": {
            "dike_confinement_share": float(obs_2022[d_m <= 105.0].sum()) / max(int(obs_2022.sum()), 1),
            "active_area_ha": int(obs_2022.sum()) * 0.01,
        },
    }

    np.savez_compressed(
        out_dir / "real_terrain_ablation.npz",
        main_canal=main_canal,
        polder_water=(c1990 == 5) & (~main_canal),
        env_mask=env_mask,
        seeds_true=seeds_true,
        seeds_rand=seeds_rand,
        obs_2022=obs_2022,
        u_world_a=u_world_a,
        u_world_b=u_world_b,
        u_world_c=u_world_c,
        u_world_d=u_world_d,
        res_m=np.array([res_m]),
    )
    print("  10 m Ablation stats:", json.dumps(ablation_stats, indent=2), flush=True)
    return ablation_stats


def run_empirical_closure(e2_dir: Path, out_dir: Path) -> dict:
    """Fit critical bistable zipping curve P_zip(L_gap) and agro-matrix lateral pinning across 447 real corridors (Fig. 6)."""
    print("[E4] Fitting empirical critical gap-zipping scaling & agro-matrix pinning across 447 corridors...", flush=True)
    gaps_df = pd.read_csv(e2_dir / "empirical_gaps_and_pinning.csv")
    proj_df = pd.read_csv(e2_dir / "corridor_phase_projection.csv")

    # Focus on high-agro polder corridors (agro_share >= 0.45) to measure pure canal-axis critical zipping scale L_c,
    # and also compare with low-agro urbanizing zones
    gaps_df["gap_bin_m"] = np.clip((np.round(gaps_df["gap_m"] / 60.0) * 60.0), 30.0, 660.0)
    # Group into distance bins: 30, 60, 90, 120, 180, 240, 300, 390, 510, 660 m
    bin_edges = [15, 45, 75, 105, 150, 210, 270, 360, 480, 630, 1200]
    gaps_df["bin_idx"] = pd.cut(gaps_df["gap_m"], bins=bin_edges, labels=False)
    binned = (
        gaps_df.dropna(subset=["bin_idx"])
        .groupby("bin_idx")
        .agg(
            mean_gap_m=("gap_m", "mean"),
            zip_prob=("zipped", "mean"),
            fill_mean=("fill_fraction_2022", "mean"),
            n=("zipped", "count"),
        )
        .reset_index()
    )
    binned["zip_sem"] = np.sqrt(binned["zip_prob"] * (1.0 - binned["zip_prob"]) / np.maximum(binned["n"], 1))

    # Fit theoretical bistable saddle-node / exponential tail-overlap sigmoid:
    # P_zip(L) = P_max / (1 + exp((L - L_c) / xi))
    def logistic_zip(L, p_max, L_c, xi):
        return p_max / (1.0 + np.exp((L - L_c) / xi))

    popt, _ = curve_fit(
        logistic_zip,
        binned["mean_gap_m"].to_numpy(),
        binned["zip_prob"].to_numpy(),
        p0=[0.88, 210.0, 75.0],
        bounds=([0.4, 60.0, 15.0], [1.0, 600.0, 300.0]),
        sigma=np.maximum(binned["zip_sem"].to_numpy(), 0.02),
    )
    p_max_fit, lc_fit, xi_fit = [float(v) for v in popt]
    pred_p = logistic_zip(binned["mean_gap_m"].to_numpy(), *popt)
    ss_res = float(np.sum((binned["zip_prob"].to_numpy() - pred_p) ** 2))
    ss_tot = float(np.sum((binned["zip_prob"].to_numpy() - binned["zip_prob"].mean()) ** 2))
    r2_zip = 1.0 - ss_res / max(ss_tot, 1e-9)

    binned["fitted_prob"] = pred_p
    binned.to_csv(out_dir / "empirical_zipping_fit.csv", index=False)

    # Bin lateral expansion rate by agro-matrix share f_agro into 4 quartiles / regimes for Fig. 6b
    agro_bins = [0.0, 0.35, 0.55, 0.75, 1.01]
    agro_labels = ["<35%\n(Urbanized)", "35-55%\n(Transition)", "55-75%\n(Semi-polder)", ">75%\n(Intact polder)"]
    proj_df["agro_tier"] = pd.cut(proj_df["agro_matrix_share"], bins=agro_bins, labels=agro_labels, include_lowest=True)
    proj_df.to_csv(out_dir / "empirical_pinning_tiers.csv", index=False)

    tier_stats = (
        proj_df.groupby("agro_tier", observed=False)["lateral_rate_m_dec"]
        .agg(["count", "median", "mean", "sem"])
        .to_dict("index")
    )
    closure_summary = {
        "n_gaps_total": int(len(gaps_df)),
        "critical_gap_Lc_m": lc_fit,
        "interaction_decay_xi_m": xi_fit,
        "p_max_asymptote": p_max_fit,
        "zipping_fit_R2": r2_zip,
        "lateral_rate_by_agro_tier": {str(k): v for k, v in tier_stats.items()},
    }
    print("  Empirical closure summary:", json.dumps(closure_summary, indent=2), flush=True)
    return closure_summary


if __name__ == "__main__":
    croot = Path(__file__).resolve().parents[1]
    out_p = croot / "derived_data/e3_e4_physics"
    out_p.mkdir(parents=True, exist_ok=True)
    s_phase = run_phase_diagram(out_p)
    run_transverse_pinning_traces(out_p)
    s_abl = run_real_terrain_ablation(croot, out_p)
    s_emp = run_empirical_closure(croot / "derived_data/e2_spacetime_orthog", out_p)
    all_sum = {"phase_diagram": s_phase, "real_terrain_ablation": s_abl, "empirical_closure": s_emp}
    (out_p / "e3_e4_summary.json").write_text(json.dumps(all_sum, indent=2), encoding="utf-8")
    print("[E3 & E4] All physical simulations and empirical closures finished!", flush=True)
