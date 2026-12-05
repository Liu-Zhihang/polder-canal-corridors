#!/usr/bin/env python3
"""Render Figure 3 (2x2 Sub-Meter Satellite + High-Contrast 3D Consolidation & Four-Source Validation)
and Figure 4 (Full-Width Dual-Deck Intrinsic Canal Anatomy, 3D Zipping Bridges & Longitudinal Percolation)
(400 dpi PNG output).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np
import pandas as pd
from pyproj import Transformer
import pyogrio
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import binary_dilation, gaussian_filter, label as nd_label
from scipy.stats import gaussian_kde
from shapely import affinity
from shapely.geometry import box

from style_pcc import (
    CMAP_DIVERGING_SLATE,
    PALETTE as P,
    add_scale_bar,
    configure_matplotlib,
    draw_extruded_prisms,
    fig_label_mm,
    project_oblique_xy,
    save_publication_png,
    style_map_axis,
    warp_ground_image_oblique,
)

CRS_UTM = "EPSG:32649"


def compute_corridor_frame(geom) -> tuple[float, float, float]:
    """Return (cx, cy, angle_rad_principal) in [-pi/2, pi/2) for a corridor polygon."""
    rect = geom.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)[:4]
    edges = sorted(
        [
            (
                math.hypot(coords[(i + 1) % 4][0] - coords[i][0], coords[(i + 1) % 4][1] - coords[i][1]),
                math.atan2(coords[(i + 1) % 4][1] - coords[i][1], coords[(i + 1) % 4][0] - coords[i][0]),
            )
            for i in range(4)
        ],
        key=lambda t: t[0],
        reverse=True,
    )
    ang = edges[0][1]
    if ang >= math.pi / 2:
        ang -= math.pi
    elif ang < -math.pi / 2:
        ang += math.pi
    return geom.centroid.x, geom.centroid.y, ang


def sample_corridor_epoch_frame(
    city_root: Path,
    geom,
    span_x_m: float = 1360.0,
    span_y_m: float = 320.0,
    res_m: float = 4.0,
) -> tuple[dict[int, np.ndarray], np.ndarray, object, tuple[float, float, float]]:
    """Sample CLCD epochs (1985, 2000, 2011, 2022) + fine canal vector onto a crisp rotated frame."""
    cx, cy, ang = compute_corridor_frame(geom)
    nx, ny = int(round(span_x_m / res_m)), int(round(span_y_m / res_m))
    tf_rot = from_bounds(-0.5 * span_x_m, -0.5 * span_y_m, 0.5 * span_x_m, 0.5 * span_y_m, nx, ny)

    water = gpd.read_file(city_root / "external_data/PRD_river_network_wgs84.shp").to_crs(CRS_UTM)
    w_sub = water[water.intersects(geom.buffer(650.0))].copy()
    w_rot = [
        affinity.translate(affinity.rotate(g, -math.degrees(ang), origin=(cx, cy)), xoff=-cx, yoff=-cy)
        for g in w_sub.geometry
    ]
    env_rot = affinity.translate(affinity.rotate(geom, -math.degrees(ang), origin=(cx, cy)), xoff=-cx, yoff=-cy)
    canal_fine = rasterize(
        ((g, 1) for g in w_rot if not g.is_empty), out_shape=(ny, nx), transform=tf_rot, fill=0, dtype="uint8"
    ).astype(bool)

    yy, xx = np.mgrid[0:ny, 0:nx]
    xr = -0.5 * span_x_m + (xx + 0.5) * res_m
    yr_c = 0.5 * span_y_m - (yy + 0.5) * res_m
    ca, sa = math.cos(ang), math.sin(ang)
    x_utm = cx + xr * ca - yr_c * sa
    y_utm = cy + xr * sa + yr_c * ca

    clcd_dir = city_root / "external_data/CLCD"
    frames = {}
    for yr in (1985, 2000, 2011, 2022):
        with rasterio.open(clcd_dir / f"CLCD_v01_{yr}_albert_guangzhou.tif") as src:
            tr = Transformer.from_crs(CRS_UTM, src.crs, always_xy=True)
            xs, ys = tr.transform(x_utm.ravel(), y_utm.ravel())
            rs, cs = rasterio.transform.rowcol(src.transform, xs, ys)
            rs = np.clip(np.asarray(rs), 0, src.height - 1)
            cs = np.clip(np.asarray(cs), 0, src.width - 1)
            band = src.read(1)
            frames[yr] = band[rs, cs].reshape(ny, nx)

    return frames, canal_fine, env_rot, (cx, cy, math.degrees(ang))


def sample_rotated_satellite(
    tif_path: Path,
    cx: float,
    cy: float,
    ang_deg: float,
    span_x_m: float,
    span_y_m: float,
    res_m: float = 0.5,
    mood: str = "cool_slate",
) -> np.ndarray:
    """Sample a rotated Zoom-18 satellite RGB strip and apply subtle atmospheric color grading
    so extruded 3D prisms and phase contours pop with dramatic contrast while keeping real pond/canal textures.
    """
    nx = int(round(span_x_m / res_m))
    ny = int(round(span_y_m / res_m))
    yy, xx = np.mgrid[0:ny, 0:nx]
    x_loc = -0.5 * span_x_m + (xx + 0.5) * res_m
    y_loc = 0.5 * span_y_m - (yy + 0.5) * res_m

    rad = math.radians(ang_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    x_utm = cx + x_loc * ca - y_loc * sa
    y_utm = cy + x_loc * sa + y_loc * ca

    with rasterio.open(tif_path) as src:
        inv_tf = ~src.transform
        col_f, row_f = inv_tf * (x_utm, y_utm)
        cols = np.clip(np.round(col_f).astype(int), 0, src.width - 1)
        rows = np.clip(np.round(row_f).astype(int), 0, src.height - 1)
        rgb = src.read([1, 2, 3])[:, rows, cols].transpose(1, 2, 0).astype(np.float32) / 255.0

    if mood == "cool_slate":
        # Slate grading for satellite backgroundg warm 3D buildings
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        desat = 0.52 * rgb + 0.48 * lum[..., None]
        graded = np.empty_like(desat)
        graded[..., 0] = np.clip(desat[..., 0] * 0.86 + 0.03, 0.0, 1.0)
        graded[..., 1] = np.clip(desat[..., 1] * 0.92 + 0.05, 0.0, 1.0)
        graded[..., 2] = np.clip(desat[..., 2] * 0.98 + 0.08, 0.0, 1.0)
        return (graded * 255.0).astype(np.uint8)
    if mood == "light_silver":
        # Brighter silver-teal cartographic ortho-relief for intrinsic coordinate grids
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        desat = 0.35 * rgb + 0.65 * lum[..., None]
        graded = np.empty_like(desat)
        graded[..., 0] = np.clip(desat[..., 0] * 0.72 + 0.24, 0.0, 1.0)
        graded[..., 1] = np.clip(desat[..., 1] * 0.78 + 0.23, 0.0, 1.0)
        graded[..., 2] = np.clip(desat[..., 2] * 0.82 + 0.24, 0.0, 1.0)
        return (graded * 255.0).astype(np.uint8)
    return (rgb * 255.0).astype(np.uint8)


def load_local_sinobf_rotated(city_root: Path, geom_utm, cx: float, cy: float, ang_deg: float, span_x: float, span_y: float):
    """Load real SinoBF-1 building polygons inside the rotated showcase corridor frame."""
    view_loc = box(-0.5 * span_x, -0.5 * span_y, 0.5 * span_x, 0.5 * span_y)
    clip_utm = affinity.translate(affinity.rotate(view_loc, ang_deg, origin=(0, 0)), cx, cy)
    clip_wgs = tuple(gpd.GeoSeries([clip_utm], crs=CRS_UTM).to_crs("EPSG:4326").total_bounds)

    parts = []
    for cname in ("Guangzhou", "Zhongshan", "Foshan", "Zhuhai"):
        shps = sorted((city_root / "external_data/SinoBF-1/extracted" / cname).glob("*.shp"))
        if shps:
            bdf = pyogrio.read_dataframe(shps[0], bbox=clip_wgs)
            if not bdf.empty:
                bdf = bdf.to_crs(CRS_UTM)
                bdf = bdf[bdf.intersects(clip_utm)]
                if not bdf.empty:
                    parts.append(bdf)
    if not parts:
        return gpd.GeoDataFrame(columns=["Function", "geometry"], geometry="geometry", crs=CRS_UTM)
    all_b = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS_UTM)
    all_b["geometry"] = all_b.geometry.map(
        lambda g: affinity.rotate(affinity.translate(g, -cx, -cy), -ang_deg, origin=(0, 0))
    )
    return all_b


def draw_figure3(city_root: Path, out_dir: Path, dpi: int = 400) -> dict:
    configure_matplotlib()
    e2_dir = city_root / "derived_data/e2_spacetime_orthog"
    mb_dir = city_root / "external_data/imagery_cache"
    ridge_df = pd.read_csv(e2_dir / "six_epoch_ridgeline.csv")
    traj_df = pd.read_csv(e2_dir / "four_source_trajectories.csv")
    conc_df = pd.read_csv(e2_dir / "multi_source_concordance.csv")
    manifest = json.loads((mb_dir / "mapbox_manifest.json").read_text(encoding="utf-8"))

    # Use M0033 (`scene_M0033`): dramatic 17 -> 156 -> 219 -> 271 building consolidation on Zoom-18 satellite!
    labels = gpd.read_file(city_root / "derived_data/pcc_corridors_501.geojson").to_crs(CRS_UTM)
    scene_info = manifest["scene_M0033"]
    hero_geom = labels[labels["canonical_id"] == scene_info["canonical_id"]].iloc[0].geometry
    span_x, span_y = 980.0, 285.0
    ext = (-0.5 * span_x, 0.5 * span_x, -0.5 * span_y, 0.5 * span_y)

    frames, _, env_rot, (cx, cy, ang_deg) = sample_corridor_epoch_frame(
        city_root, hero_geom, span_x_m=span_x, span_y_m=span_y, res_m=4.0
    )
    bldgs_rot = load_local_sinobf_rotated(city_root, hero_geom, cx, cy, ang_deg, span_x, span_y)
    sat_base = sample_rotated_satellite(
        mb_dir / Path(scene_info["path"]).name, cx, cy, ang_deg, span_x, span_y, res_m=0.48, mood="cool_slate"
    )

    W_MM, H_MM = 180.0, 158.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    # --- Panel a: 2x2 Large-Format Oblique Zoom-18 Satellite + High-Contrast Cohort 3D Consolidation ---
    epochs_map = (1985, 2000, 2011, 2022)
    ny, nx = frames[1985].shape
    b_masks_yr = {yr: binary_dilation(frames[yr] == 8, iterations=2) for yr in epochs_map}

    shear_a, yscale_a = 0.25, 0.64
    warped_sat, ob_ext = warp_ground_image_oblique(sat_base, ext, shear=shear_a, yscale=yscale_a, out_w=1600)

    pw, ph = 83.5, 27.5
    col_x = [4.5, 92.0]
    row_y = [123.5, 93.5]

    for idx_e, yr in enumerate(epochs_map):
        ci = idx_e % 2
        ri = idx_e // 2
        ax_m = fig.add_axes([col_x[ci] / W_MM, row_y[ri] / H_MM, pw / W_MM, ph / H_MM])
        ax_m.imshow(warped_sat, extent=ob_ext, aspect="equal", interpolation="lanczos", zorder=1)

        # Crisp corridor envelope trace on satellite ground plane
        for sub_env in (list(env_rot.geoms) if hasattr(env_rot, "geoms") else [env_rot]):
            env_xy = np.asarray(sub_env.exterior.coords, dtype=float)
            ex_s, ey_s = project_oblique_xy(env_xy[:, 0], env_xy[:, 1], 0.0, shear=shear_a, yscale=yscale_a)
            ax_m.plot(ex_s, ey_s, color="white", lw=0.85, ls="--", alpha=0.88, zorder=3)

        # High-contrast 3-cohort 3D building extrusion:
        # 1985 nuclei (#2E8BC0 vivid ice-cyan blue), 1985-2000 emergence (#F59E6C warm amber-peach), 2000-2022 consolidation (#E04846 radiant coral-crimson)
        prisms = []
        n_active = 0
        if not bldgs_rot.empty:
            for _, brow in bldgs_rot.iterrows():
                bg = brow.geometry
                bx_c, by_c = bg.centroid.x, bg.centroid.y
                if abs(bx_c) > 0.5 * span_x - 18.0:
                    continue
                col_i = int(np.clip((bx_c - ext[0]) / (ext[1] - ext[0]) * nx, 0, nx - 1))
                row_i = int(np.clip((ext[3] - by_c) / (ext[3] - ext[2]) * ny, 0, ny - 1))
                if b_masks_yr[yr][row_i, col_i]:
                    n_active += 1
                    if b_masks_yr[1985][row_i, col_i]:
                        h_vis, c_vis = 24.0, "#3892C6"
                    elif b_masks_yr[2000][row_i, col_i]:
                        h_vis, c_vis = 30.0, "#F49D6E"
                    else:
                        h_vis, c_vis = 36.0, "#E04A48"
                    prisms.append((bg, h_vis, c_vis))

        draw_extruded_prisms(
            ax_m, prisms, shear=shear_a, yscale=yscale_a, alpha_roof=0.86, alpha_wall=0.90, edge_lw=0.22, zorder_base=5.0
        )

        ax_m.set_xlim(ob_ext[0] + 10.0, ob_ext[1] - 10.0)
        ax_m.set_ylim(ob_ext[2] - 4.0, ob_ext[3] + 32.0)
        style_map_axis(ax_m, border=False)

        # Sleek dark pill badge for epoch year + active building count
        ax_m.text(
            0.03, 0.92, f"{yr}  (n = {n_active})",
            transform=ax_m.transAxes, fontsize=6.4, fontweight="bold", ha="left", va="top", color="white",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": (0.10, 0.15, 0.21, 0.84), "edgecolor": "none"},
            zorder=10,
        )
        if idx_e == 0:
            add_scale_bar(ax_m, 200.0, "200 m", loc=(0.73, 0.08), color="white", backdrop=True)

    fig_label_mm(fig, 3.0, 154.2, W_MM, H_MM, "a")

    leg_a = [
        Patch(facecolor="#3892C6", edgecolor="#1B4F72", lw=0.4, label="1985 baseline nuclei"),
        Patch(facecolor="#F49D6E", edgecolor="#A85732", lw=0.4, label="1985–2000 emergence"),
        Patch(facecolor="#E04A48", edgecolor="#8E201E", lw=0.4, label="2000–2022 consolidation"),
        Line2D([0], [0], color="#475868", lw=0.9, ls="--", label="Corridor envelope"),
    ]
    fig.legend(
        handles=leg_a, loc="upper center", bbox_to_anchor=(0.5, 91.8 / H_MM),
        ncol=4, fontsize=5.9, columnspacing=1.4, handlelength=1.1,
    )

    # --- Bottom Row (b, c, d): Strictly Matched Height & Baseline ---
    ROW_Y = 11.5
    ROW_H = 66.5
    LBL_Y = 82.8

    # --- Panel b: Six-Layer Ridgeline Density Plot (Rich Ocean-Slate -> Radiant Coral Progression) ---
    ax_b = fig.add_axes([12.0 / W_MM, ROW_Y / H_MM, 47.0 / W_MM, ROW_H / H_MM])
    ridge_years = [1985, 1993, 2000, 2008, 2015, 2022]
    ridge_fills = ["#1E4E79", "#4B86B4", "#98C6DF", "#F4C2B8", "#E26D6A", "#B63634"]
    ridge_strokes = ["#102C46", "#275375", "#4D7E9C", "#BA7065", "#9E3533", "#731918"]

    xs_r = np.linspace(0.0, 100.0, 200)
    spacing = 1.0
    for idx_y, yr in enumerate(ridge_years):
        vals = ridge_df[ridge_df["year"] == yr]["inside_built_pct"].dropna().to_numpy()
        kde = gaussian_kde(vals, bw_method=0.28)
        dens = kde(xs_r)
        dens_scaled = dens / max(dens.max(), 1e-9) * 0.84
        base_y = idx_y * spacing
        ax_b.fill_between(
            xs_r, base_y, base_y + dens_scaled,
            facecolor=to_rgba(ridge_fills[idx_y], 0.85), edgecolor="none", zorder=10 - idx_y,
        )
        ax_b.plot(xs_r, base_y + dens_scaled, color=ridge_strokes[idx_y], lw=1.1, zorder=10 - idx_y + 0.1)
        ax_b.axhline(base_y, color="#D5DEE6", lw=0.48, zorder=1)
        med_v = float(np.median(vals))
        ax_b.plot(
            [med_v, med_v], [base_y, base_y + float(kde(med_v)[0] / dens.max() * 0.84)],
            color="white" if idx_y in (0, 1, 4, 5) else P["ink"], lw=0.95, ls=":", zorder=12,
        )

    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-0.05, len(ridge_years) * spacing + 0.08)
    ax_b.set_yticks([i * spacing + 0.16 for i in range(len(ridge_years))])
    ax_b.set_yticklabels([str(y) for y in ridge_years], fontsize=6.4)
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_xlabel("Corridor built-up cover (%)")
    fig_label_mm(fig, 3.0, LBL_Y, W_MM, H_MM, "b")

    # --- Panel c: Multi-Source Trajectories with Ultra-Concise Legend ---
    ax_c = fig.add_axes([70.5 / W_MM, ROW_Y / H_MM, 50.0 / W_MM, ROW_H / H_MM])
    ds_specs = [
        ("WSF Evolution", "WSF", "#D65452", "o"),
        ("GLC", "GLC", "#2E6B96", "s"),
        ("CLCD", "CLCD", "#558B59", "^"),
        ("WorldPop Index", "WorldPop", "#7EB3D0", "D"),
    ]
    sample_yrs = {1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2022}
    for ds_key, ds_lbl, col, mk in ds_specs:
        sub_t = traj_df[traj_df["dataset"] == ds_key].sort_values("year")
        if sub_t.empty:
            continue
        ax_c.plot(sub_t["year"], sub_t["core_mean"], color=col, lw=1.35, zorder=4)
        pts_t = sub_t[sub_t["year"].isin(sample_yrs)]
        ax_c.errorbar(
            pts_t["year"], pts_t["core_mean"], yerr=pts_t["core_sem"] * 1.96,
            fmt=mk, markersize=3.4, color=col, ecolor=col, elinewidth=0.68, capsize=1.6,
            label=ds_lbl, zorder=5,
        )
        if ds_key != "WorldPop Index":
            ax_c.plot(sub_t["year"], sub_t["ring_mean"], color=col, lw=0.95, ls="--", alpha=0.82, zorder=3)

    ax_c.text(2019.2, 85.0, "PCC core\n(solid)", fontsize=5.6, fontweight="bold", ha="center", va="center", color="#9E2F2D")
    ax_c.text(2002.5, 6.2, "300 m ring (dashed)", fontsize=5.5, color=P["muted"])
    ax_c.set_xlim(1984, 2023)
    ax_c.set_ylim(0, 90)
    ax_c.set_xlabel("Year")
    ax_c.set_ylabel("Built-up cover / density index (%)")
    ax_c.yaxis.grid(True, color=P["grid"], lw=0.5)
    ax_c.legend(loc="upper left", ncol=2, fontsize=5.6, handlelength=1.2, columnspacing=0.8, labelspacing=0.25)
    fig_label_mm(fig, 61.5, LBL_Y, W_MM, H_MM, "c")

    # --- Panel d: Three-Source Concordance Scatter ---
    ax_d = fig.add_axes([134.0 / W_MM, ROW_Y / H_MM, 40.5 / W_MM, ROW_H / H_MM])
    ax_d.axvspan(0, 75, ymin=28.0 / 103.0, ymax=1.0, facecolor=to_rgba(P["peach_light"], 0.22), zorder=1)
    ax_d.axhline(0, ls="--", lw=0.58, color=P["muted"], zorder=2)
    ax_d.axvline(0, ls="--", lw=0.58, color=P["muted"], zorder=2)
    ax_d.plot([-25, 70], [-25, 70], lw=0.5, color="#CBD5DF", zorder=2)

    sc = ax_d.scatter(
        conc_df["clcd_excess_pp"],
        conc_df["glc_excess_pp"],
        c=np.clip(conc_df["wsf_excess_pp"], -10, 75),
        cmap=CMAP_DIVERGING_SLATE,
        s=11,
        edgecolor=P["ink"],
        linewidth=0.24,
        alpha=0.88,
        zorder=4,
    )
    both_pos = int(((conc_df["clcd_excess_pp"] > 0) & (conc_df["glc_excess_pp"] > 0)).sum())
    tri_pos = int(((conc_df["clcd_excess_pp"] > 0) & (conc_df["glc_excess_pp"] > 0) & (conc_df["wsf_excess_pp"] > 0)).sum())
    ax_d.text(
        0.05, 0.95,
        f"Core > ring: {both_pos}/447\n+WSF: {tri_pos}/447",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=5.7, fontweight="bold", color=P["ink"],
        bbox={"facecolor": (1, 1, 1, 0.86), "edgecolor": "none", "pad": 1.2}, zorder=6,
    )
    ax_d.add_patch(
        plt.Rectangle((0.14, 0.01), 0.83, 0.19, transform=ax_d.transAxes, facecolor=(1, 1, 1, 0.90), edgecolor="none", zorder=5)
    )
    cax_d = fig.add_axes([142.0 / W_MM, (ROW_Y + 7.2) / H_MM, 27.5 / W_MM, 2.0 / H_MM])
    cb_d = fig.colorbar(sc, cax=cax_d, orientation="horizontal")
    cb_d.set_label("WSF excess (pp)", fontsize=5.4, labelpad=1)
    cb_d.ax.tick_params(labelsize=5.0, pad=1)
    cb_d.outline.set_linewidth(0.45)

    ax_d.set_xlim(-28, 72)
    ax_d.set_ylim(-28, 75)
    ax_d.set_xlabel("CLCD excess gain (pp)")
    ax_d.set_ylabel("GLC excess gain (pp)")
    fig_label_mm(fig, 125.0, LBL_Y, W_MM, H_MM, "d")

    return save_publication_png(fig, out_dir / "Fig3_emergence_across_corridors.png", dpi=dpi)


def draw_figure4(city_root: Path, out_dir: Path, dpi: int = 400) -> dict:
    configure_matplotlib()
    e2_dir = city_root / "derived_data/e2_spacetime_orthog"
    mb_dir = city_root / "external_data/imagery_cache"
    df_orth = pd.read_csv(e2_dir / "orthogonal_growth_shares.csv")
    df_perc = pd.read_csv(e2_dir / "axial_percolation_curves.csv")
    manifest = json.loads((mb_dir / "mapbox_manifest.json").read_text(encoding="utf-8"))

    # Full-width dramatic showcase on M0263 (`case_dual_bank_A02`) with Zoom-18 satellite + 3D buildings + 3D zipping arcs!
    labels = gpd.read_file(city_root / "derived_data/pcc_corridors_501.geojson").to_crs(CRS_UTM)
    a02_info = manifest["case_dual_bank_A02"]
    case_geom = labels[labels["canonical_id"] == a02_info["canonical_id"]].iloc[0].geometry
    span_x, span_y = 1360.0, 315.0
    ext = (-0.5 * span_x, 0.5 * span_x, -0.5 * span_y, 0.5 * span_y)

    frames, canal_fine, env_rot, (cx, cy, ang_deg) = sample_corridor_epoch_frame(
        city_root, case_geom, span_x_m=span_x, span_y_m=span_y, res_m=4.0
    )
    bldgs_rot = load_local_sinobf_rotated(city_root, case_geom, cx, cy, ang_deg, span_x, span_y)
    tif_a02 = mb_dir / Path(a02_info["path"]).name
    sat_ortho = sample_rotated_satellite(tif_a02, cx, cy, ang_deg, span_x, span_y, res_m=0.5, mood="light_silver")
    sat_oblique_src = sample_rotated_satellite(tif_a02, cx, cy, ang_deg, span_x, span_y, res_m=0.5, mood="cool_slate")

    W_MM, H_MM = 180.0, 164.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    ny, nx = frames[1985].shape
    env_px = rasterize(
        [(env_rot, 1)], out_shape=(ny, nx), transform=from_bounds(ext[0], ext[2], ext[1], ext[3], nx, ny), fill=0, dtype="uint8"
    ).astype(bool)

    b_base = frames[1985] == 8
    b_end = frames[2022] == 8
    retained = b_base & b_end
    added = (~b_base) & b_end

    base_lbl, n_base = nd_label(retained, structure=np.ones((3, 3), dtype=int))
    add_lbl, n_add_c = nd_label(added, structure=np.ones((3, 3), dtype=int))
    zip_mask = np.zeros_like(added)
    infill_mask = np.zeros_like(added)
    lat_mask = np.zeros_like(added)

    xx_grid = np.linspace(ext[0], ext[1], nx)[None, :] * np.ones((ny, 1))
    yy_grid = np.linspace(ext[3], ext[2], ny)[:, None] * np.ones((1, nx))

    # Store centroids of baseline clusters & bridged pairs for 3D zipping force arcs!
    base_centroids = {}
    for b_id in range(1, n_base + 1):
        bm = base_lbl == b_id
        if bm.sum() >= 6:
            base_centroids[b_id] = (float(xx_grid[bm].mean()), float(yy_grid[bm].mean()))

    zip_bridges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for cid_i in range(1, n_add_c + 1):
        cm = add_lbl == cid_i
        if env_px[cm].mean() < 0.35:
            lat_mask |= cm
            continue
        cm_dil = binary_dilation(cm, iterations=4)
        touched = sorted([b for b in (set(base_lbl[cm_dil].tolist()) - {0}) if b in base_centroids], key=lambda b: base_centroids[b][0])
        if len(touched) >= 2 and (base_centroids[touched[-1]][0] - base_centroids[touched[0]][0]) >= 65.0:
            zip_mask |= cm
            for k_t in range(len(touched) - 1):
                p1, p2 = base_centroids[touched[k_t]], base_centroids[touched[k_t + 1]]
                if 65.0 <= abs(p2[0] - p1[0]) <= 460.0:
                    zip_bridges.append((p1, p2))
        else:
            infill_mask |= cm

    yg = np.linspace(ext[3], ext[2], ny)
    xg = np.linspace(ext[0], ext[1], nx)

    # --- Panel a: Full-Width Ortho-Satellite Intrinsic Coordinate Frame (s_||, d_perp) + 1985 Nuclei & Axial Gaps ---
    FULL_W = 170.0
    A_H = FULL_W * (span_y / span_x)  # ~39.4 mm tall across full 170 mm width -> nearly 3x larger than before!
    A_Y = 120.5
    ax_a = fig.add_axes([5.0 / W_MM, A_Y / H_MM, FULL_W / W_MM, A_H / H_MM])
    ax_a.imshow(sat_ortho, extent=ext, aspect="equal", interpolation="lanczos", zorder=1)

    # Highlight main canal spine in translucent sapphire blue
    spine_mask = canal_fine & (np.abs(np.arange(ny)[:, None] - ny / 2.0) <= 18)
    spine_sm = gaussian_filter(spine_mask.astype(float), sigma=1.0)
    ax_a.contourf(xg, yg, spine_sm, levels=[0.35, 2.0], colors=[to_rgba("#2B72A6", 0.58)], zorder=2.0)

    # Precision intrinsic orthogonal grid (s_||, d_perp)
    for sx in np.arange(-600, 601, 200):
        ax_a.axvline(sx, color="#2D5270", lw=0.45, ls=":", alpha=0.52, zorder=2.5)
    for dy in (-100, 0, 100):
        ax_a.axhline(dy, color="#2D5270", lw=0.55 if dy == 0 else 0.45, ls="-." if dy == 0 else ":", alpha=0.58, zorder=2.5)

    # 1985 ancestral nuclei as crisp deep-ocean patches with luminous white halo + real 1985 building footprints
    ret_sm = gaussian_filter(retained.astype(float), sigma=1.15)
    ax_a.contourf(xg, yg, ret_sm, levels=[0.42, 2.0], colors=[to_rgba("#1C496B", 0.86)], zorder=3.5)
    ax_a.contour(xg, yg, ret_sm, levels=[0.42], colors=["white"], linewidths=0.95, zorder=3.6)
    ax_a.contour(xg, yg, ret_sm, levels=[0.42], colors=["#0E293E"], linewidths=0.48, zorder=3.7)

    for sub_env in (list(env_rot.geoms) if hasattr(env_rot, "geoms") else [env_rot]):
        exy = np.asarray(sub_env.exterior.coords, dtype=float)
        ax_a.plot(exy[:, 0], exy[:, 1], color="#1E2A36", lw=0.85, ls="--", alpha=0.88, zorder=4.2)

    # Annotate representative inter-nucleus axial gap L_gap cleanly in upper-left margin (zero clash with basis triad!)
    shown_gaps = []
    for (p1, p2) in sorted(zip_bridges, key=lambda pair: abs(pair[1][0] - pair[0][0]), reverse=True):
        mid_x = 0.5 * (p1[0] + p2[0])
        if len(shown_gaps) < 1 and mid_x < 250.0:
            shown_gaps.append(mid_x)
            x_left, x_right = min(p1[0], p2[0]) + 28.0, max(p1[0], p2[0]) - 28.0
            if x_right - x_left > 55.0:
                y_cal = 118.0
                ax_a.annotate(
                    "", xy=(x_right, y_cal), xytext=(x_left, y_cal),
                    arrowprops={"arrowstyle": "<->", "color": "#C83E3C", "lw": 1.2, "shrinkA": 0, "shrinkB": 0}, zorder=6,
                )
                ax_a.text(
                    0.5 * (x_left + x_right), y_cal + 19.0,
                    rf"$L_{{\mathrm{{gap}}}} \approx {abs(p2[0] - p1[0]):.0f}\ \mathrm{{m}}$",
                    ha="center", va="center", fontsize=5.9, fontweight="bold", color="#9E2422",
                    bbox={"facecolor": (1, 1, 1, 0.88), "edgecolor": "#E2A6A4", "lw": 0.4, "pad": 1.1}, zorder=7,
                )

    # Orthogonal basis Triad in bottom-right corner
    ax_a.annotate("", xy=(635, -125), xytext=(495, -125), arrowprops={"arrowstyle": "->", "color": P["ink"], "lw": 1.0}, zorder=7)
    ax_a.annotate("", xy=(495, -45), xytext=(495, -125), arrowprops={"arrowstyle": "->", "color": P["ink"], "lw": 1.0}, zorder=7)
    ax_a.text(575, -142, r"$s_\parallel$", fontsize=6.2, fontweight="bold", ha="center", va="top", color=P["ink"],
              path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=7)
    ax_a.text(478, -82, r"$d_\perp$", fontsize=6.2, fontweight="bold", ha="right", va="center", color=P["ink"],
              path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=7)

    ax_a.set_xlim(ext[0], ext[1])
    ax_a.set_ylim(ext[2], ext[3])
    add_scale_bar(ax_a, 250.0, "250 m", loc=(0.025, 0.08), color=P["ink"], backdrop=True)
    style_map_axis(ax_a, border=True)
    fig_label_mm(fig, 3.0, A_Y + A_H + 1.8, W_MM, H_MM, "a")

    # --- Panel b: Full-Width 3D Oblique Satellite + Mode-Colored 3D Buildings + Luminous 3D Zipping Bridges ---
    B_Y, B_H = 74.5, 42.5
    ax_b = fig.add_axes([5.0 / W_MM, B_Y / H_MM, FULL_W / W_MM, B_H / H_MM])
    shear_b, yscale_b = 0.23, 0.62

    # Tint ground satellite subtly with smooth orthogonal mode halos before warping so ground & 3D buildings harmonize
    ground_b = sat_oblique_src.astype(np.float32)
    sh_h, sh_w = ground_b.shape[:2]

    def upsample_mask(m_small: np.ndarray, sig: float = 1.2) -> np.ndarray:
        sm = gaussian_filter(m_small.astype(float), sigma=sig)
        yy_i = np.linspace(0, ny - 1, sh_h).astype(int)
        xx_i = np.linspace(0, nx - 1, sh_w).astype(int)
        return sm[yy_i[:, None], xx_i[None, :]] >= 0.38

    for m_up, rgb_tint, alpha_t in [
        (upsample_mask(lat_mask), (118, 175, 124), 0.38),
        (upsample_mask(infill_mask), (244, 172, 154), 0.40),
        (upsample_mask(zip_mask), (228, 82, 80), 0.46),
        (upsample_mask(retained), (38, 98, 145), 0.44),
    ]:
        ground_b[m_up] = (1.0 - alpha_t) * ground_b[m_up] + alpha_t * np.array(rgb_tint, dtype=np.float32)

    warped_b, ob_ext_b = warp_ground_image_oblique(np.clip(ground_b, 0, 255).astype(np.uint8), ext, shear=shear_b, yscale=yscale_b, out_w=2400)
    ax_b.imshow(warped_b, extent=ob_ext_b, aspect="equal", interpolation="lanczos", zorder=1)

    for sub_env in (list(env_rot.geoms) if hasattr(env_rot, "geoms") else [env_rot]):
        exy = np.asarray(sub_env.exterior.coords, dtype=float)
        ex_s, ey_s = project_oblique_xy(exy[:, 0], exy[:, 1], 0.0, shear=shear_b, yscale=yscale_b)
        ax_b.plot(ex_s, ey_s, color="white", lw=0.95, ls="--", alpha=0.88, zorder=3)

    # Extrude every real SinoBF-1 building colored by its exact orthogonal assembly role!
    ret_dil = binary_dilation(retained, iterations=2)
    zip_dil = binary_dilation(zip_mask, iterations=2)
    lat_dil = binary_dilation(lat_mask, iterations=2)

    prisms_b = []
    if not bldgs_rot.empty:
        for _, brow in bldgs_rot.iterrows():
            bg = brow.geometry
            bx_c, by_c = bg.centroid.x, bg.centroid.y
            if abs(bx_c) > 0.5 * span_x - 18.0:
                continue
            ci = int(np.clip((bx_c - ext[0]) / span_x * nx, 0, nx - 1))
            ri = int(np.clip((ext[3] - by_c) / span_y * ny, 0, ny - 1))
            if ret_dil[ri, ci]:
                prisms_b.append((bg, 24.0, "#29699C"))
            elif zip_dil[ri, ci]:
                prisms_b.append((bg, 35.0, "#E04A48"))
            elif lat_dil[ri, ci] or (not env_px[ri, ci]):
                prisms_b.append((bg, 20.0, "#6DA974"))
            else:
                prisms_b.append((bg, 28.0, "#F2A088"))

    draw_extruded_prisms(
        ax_b, prisms_b, shear=shear_b, yscale=yscale_b, alpha_roof=0.86, alpha_wall=0.90, edge_lw=0.22, zorder_base=5.0
    )

    # Luminous 3D parabolic zipping arcs arching above the welded canal gaps!
    ts = np.linspace(0.0, 1.0, 48)
    drawn_pairs = set()
    for (p1, p2) in zip_bridges:
        key_p = (round(p1[0], -1), round(p2[0], -1))
        if key_p in drawn_pairs:
            continue
        drawn_pairs.add(key_p)
        xs_arc = p1[0] + (p2[0] - p1[0]) * ts
        ys_arc = p1[1] + (p2[1] - p1[1]) * ts
        arch_h = 24.0 + 38.0 * 4.0 * ts * (1.0 - ts)
        ax_s, ay_s = project_oblique_xy(xs_arc, ys_arc, arch_h, shear=shear_b, yscale=yscale_b)
        ax_b.plot(ax_s, ay_s, color="#FF6B68", lw=2.8, alpha=0.34, zorder=8.2)
        ax_b.plot(ax_s, ay_s, color="#E03E3C", lw=1.25, alpha=0.95, zorder=8.4)
        ax_b.plot(ax_s, ay_s, color="white", lw=0.65, ls="--", alpha=0.92, zorder=8.5)

    ax_b.set_xlim(ob_ext_b[0] + 12.0, ob_ext_b[1] - 12.0)
    ax_b.set_ylim(ob_ext_b[2] - 3.0, ob_ext_b[3] + 34.0)
    style_map_axis(ax_b, border=False)
    fig_label_mm(fig, 3.0, B_Y + B_H + 1.5, W_MM, H_MM, "b")

    leg_b = [
        Patch(facecolor="#29699C", edgecolor="#163C5B", lw=0.4, label="1985 nuclei (3D)"),
        Patch(facecolor="#E04A48", edgecolor="#8E201E", lw=0.4, label="Longitudinal zipping (3D)"),
        Patch(facecolor="#F2A088", edgecolor="#A65E4A", lw=0.4, label="Axial infill (3D)"),
        Patch(facecolor="#6DA974", edgecolor="#3E6B44", lw=0.4, label="Flank spillover (3D)"),
        Line2D([0], [0], color="#E03E3C", lw=1.4, label="3D zipping bridge"),
    ]
    fig.legend(
        handles=leg_b, loc="upper center", bbox_to_anchor=(0.5, (B_Y - 0.8) / H_MM),
        ncol=5, fontsize=5.8, columnspacing=1.15, handlelength=1.1,
    )

    # --- Bottom Row (c & d): Matched Height & Baseline ---
    BOT_Y = 11.0
    BOT_H = 52.5
    BOT_LBL_Y = 67.5

    ax_c = fig.add_axes([13.0 / W_MM, BOT_Y / H_MM, 72.0 / W_MM, BOT_H / H_MM])
    stages = ["Early (1985-2000)", "Middle (2000-2011)", "Late (2011-2022)"]
    stage_lbls = ["1985–2000", "2000–2011", "2011–2022"]

    df_in_modes = df_orth[df_orth["period"].isin(stages)].copy()
    df_in_modes["corridor_add_px"] = df_in_modes["zip_px"] + df_in_modes["infill_px"] + df_in_modes["nucleation_px"]
    df_in_modes = df_in_modes[df_in_modes["corridor_add_px"] >= 2].copy()
    df_in_modes["m_zip"] = 100.0 * df_in_modes["zip_px"] / df_in_modes["corridor_add_px"]
    df_in_modes["m_inf"] = 100.0 * df_in_modes["infill_px"] / df_in_modes["corridor_add_px"]
    df_in_modes["m_nuc"] = 100.0 * df_in_modes["nucleation_px"] / df_in_modes["corridor_add_px"]

    mode_specs = [
        ("m_zip", "Zipping", "#DE5B59", P["peach_stroke"]),
        ("m_inf", "Axial infill", "#4C84AC", P["blue_stroke"]),
        ("m_nuc", "Nucleation", "#7FAF83", P["sage_stroke"]),
    ]
    x_st = np.arange(len(stages))
    bw = 0.24
    for idx_m, (col_m, lbl_m, fc_m, ec_m) in enumerate(mode_specs):
        means, cis = [], []
        for st in stages:
            s_vals = df_in_modes[df_in_modes["period"] == st][col_m]
            means.append(float(s_vals.mean()))
            cis.append(float(1.96 * s_vals.sem()))
        ax_c.bar(
            x_st + (idx_m - 1) * (bw + 0.02), means, width=bw,
            facecolor=to_rgba(fc_m, 0.88), edgecolor=ec_m, lw=0.72,
            yerr=cis, capsize=2.0, error_kw={"elinewidth": 0.65, "ecolor": P["ink"], "capthick": 0.65},
            label=lbl_m, zorder=3,
        )

    ax_c.set_xticks(x_st)
    ax_c.set_xticklabels(stage_lbls, fontsize=6.4)
    ax_c.set_ylim(0, 78)
    ax_c.set_ylabel("Share of corridor-band additions (%)")
    ax_c.yaxis.grid(True, color=P["grid"], lw=0.5)
    ax_c.legend(loc="upper left", fontsize=5.9, handlelength=1.1)
    fig_label_mm(fig, 3.0, BOT_LBL_Y, W_MM, H_MM, "c")

    # --- Panel d: 1D Longitudinal Percolation Curve ---
    ax_d = fig.add_axes([100.0 / W_MM, BOT_Y / H_MM, 74.0 / W_MM, BOT_H / H_MM])
    yr_cols = {1985: P["blue_light"], 2000: P["sage"], 2011: P["peach_light"], 2022: P["peach_deep"]}
    for yr_p, c_p in yr_cols.items():
        sub_p = df_perc[df_perc["year"] == yr_p]
        ax_d.scatter(
            sub_p["axial_density"] * 100.0,
            sub_p["giant_axial_span_ratio"] * 100.0,
            s=7, facecolor=c_p, edgecolor="none", alpha=0.35, zorder=2,
        )

    df_perc["occ_bin"] = np.clip(np.round(df_perc["axial_density"] * 10.0) / 10.0, 0.05, 0.95)
    perc_bin = df_perc.groupby("occ_bin")["giant_axial_span_ratio"].agg(["mean", "sem", "count"]).reset_index()
    perc_bin = perc_bin[perc_bin["count"] >= 8]
    xb = perc_bin["occ_bin"].to_numpy() * 100.0
    yb = perc_bin["mean"].to_numpy() * 100.0
    eb = perc_bin["sem"].to_numpy() * 196.0
    ax_d.fill_between(xb, yb - eb, yb + eb, color=to_rgba("#E05A58", 0.24), zorder=4)
    ax_d.plot(xb, yb, "-o", color="#B83230", markersize=3.4, lw=1.45, label="Observed PCCs", zorder=5)

    rng_p = np.random.default_rng(99)
    ps = np.linspace(0.05, 0.98, 25)
    rand_span = []
    for pv in ps:
        trials = rng_p.random((400, 35)) < pv
        max_runs = []
        for row_t in trials:
            mr, cur = 0, 0
            for bit in row_t:
                cur = cur + 1 if bit else 0
                if cur > mr:
                    mr = cur
            max_runs.append(mr / 35.0)
        rand_span.append(100.0 * float(np.mean(max_runs)))
    ax_d.plot(ps * 100.0, rand_span, "--", color=P["blue_stroke"], lw=1.15, label="1D random null", zorder=4)

    ax_d.set_xlim(0, 100)
    ax_d.set_ylim(0, 103)
    ax_d.set_xlabel("Axial spine occupation (%)")
    ax_d.set_ylabel("Largest contiguous span (%)")
    ax_d.yaxis.grid(True, color=P["grid"], lw=0.5)
    ax_d.legend(loc="lower right", fontsize=5.9, frameon=True, facecolor=(1, 1, 1, 0.88), edgecolor="none")
    fig_label_mm(fig, 89.5, BOT_LBL_Y, W_MM, H_MM, "d")

    return save_publication_png(fig, out_dir / "Fig4_emergence_through_connection.png", dpi=dpi)


if __name__ == "__main__":
    croot = Path(__file__).resolve().parents[1]
    out_main = croot / "figures"
    print(draw_figure3(croot, out_main))
    print(draw_figure4(croot, out_main))
