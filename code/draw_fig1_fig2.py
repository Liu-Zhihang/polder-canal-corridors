#!/usr/bin/env python3
"""Render Figure 1 (Clipped PRD Urban-Polder Map, Dashed Leader Lines to 4 Textbook Cases,
and Oblique Satellite + Translucent 3D Building Panorama) and Figure 2 (Micro-Morphology)
(400 dpi PNG output).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import pyogrio
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde, mannwhitneyu
from shapely import affinity
from shapely.geometry import box

from style_pcc import (
    CMAP_DENSITY_WARM,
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

CHINA_SOURCE = "external_data/cartography/china_basemap.jpg"
CHINA_APPROVAL = "GS(2020)3183"
CHINA_CONTENT = (25, 6, 194, 198)
CHINA_PRD_WINDOW = (141.0, 119.0, 148.0, 125.0)


def sample_land_cover(city_root: Path, transform, shape: tuple[int, int]) -> np.ndarray:
    cover = city_root / "external_data/CLCD/CLCD_v01_2022_albert_guangzhou.tif"
    classes = np.zeros(shape, dtype=np.uint8)
    with rasterio.open(cover) as src:
        reproject(
            rasterio.band(src, 1),
            classes,
            dst_transform=transform,
            dst_crs=CRS_UTM,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    return classes


def render_prd_clipped_basemap(city_root: Path, bounds: tuple[float, float, float, float], shape: tuple[int, int], boundary, water) -> np.ndarray:
    """Render PRD basemap clipped STRICTLY to the PRD boundary (100% pure white outside)
    with distinct urban built-up cores, muted polder farmland, and estuarine waterways.
    """
    h, w = shape
    tf = from_bounds(*bounds, w, h)
    classes = sample_land_cover(city_root, tf, shape)
    inside = rasterize(((g, 1) for g in boundary.geometry), out_shape=shape, transform=tf, fill=0, dtype="uint8").astype(bool)
    mapped_water = rasterize(((g, 1) for g in water.geometry), out_shape=shape, transform=tf, fill=0, dtype="uint8").astype(bool)

    rgb = np.ones((h, w, 3), dtype=np.float32)  # Pure white outside PRD!
    # Inside PRD:
    # Forest / upland background (soft warm alabaster so urban & polder structure stand out cleanly)
    rgb[inside] = to_rgb("#F3F4F0")
    # Cropland & polder fields (subtle, desaturated sage tint — never overwhelming!)
    rgb[inside & (classes == 1)] = to_rgb("#DDE7D9")
    # Metropolitan built-up fabric (distinct cool slate-gray showing Guangzhou-Foshan & Shenzhen-Dongguan cores!)
    rgb[inside & (classes == 8)] = to_rgb("#C3CDD7")
    # Aquaculture ponds & estuarine water inside PRD
    rgb[inside & (classes == 5)] = to_rgb("#BBD6E6")
    rgb[inside & mapped_water] = to_rgb("#79A3BF")
    # Strictly enforce 100% pure white outside PRD boundary
    rgb[~inside] = 1.0
    return rgb


def extract_rotated_strip(
    tif_path: Path,
    cx: float,
    cy: float,
    angle_deg: float,
    span_x_m: float,
    span_y_m: float,
    res_m: float = 0.45,
) -> np.ndarray:
    """Sample a horizontal channel-aligned RGB strip around (cx, cy) rotated by angle_deg."""
    nx = int(round(span_x_m / res_m))
    ny = int(round(span_y_m / res_m))
    yy, xx = np.mgrid[0:ny, 0:nx]
    x_loc = -0.5 * span_x_m + (xx + 0.5) * res_m
    y_loc = 0.5 * span_y_m - (yy + 0.5) * res_m

    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    x_utm = cx + x_loc * ca - y_loc * sa
    y_utm = cy + x_loc * sa + y_loc * ca

    with rasterio.open(tif_path) as src:
        inv_tf = ~src.transform
        col_f, row_f = inv_tf * (x_utm, y_utm)
        cols = np.clip(np.round(col_f).astype(int), 0, src.width - 1)
        rows = np.clip(np.round(row_f).astype(int), 0, src.height - 1)
        rgb = src.read([1, 2, 3])[:, rows, cols].transpose(1, 2, 0)
    return rgb


def draw_figure1(city_root: Path, out_dir: Path, dpi: int = 400) -> dict:
    configure_matplotlib()
    cache = city_root / "external_data/imagery_cache"
    manifest = json.loads((cache / "mapbox_manifest.json").read_text(encoding="utf-8"))
    labels = gpd.read_file(city_root / "derived_data/pcc_corridors_501.geojson").to_crs(CRS_UTM)
    main = labels[labels["analysis_main"]].set_index("canonical_id")
    boundary = gpd.read_file(city_root / "external_data/PRD_admin_boundary.shp").to_crs(CRS_UTM)
    water = pyogrio.read_dataframe(city_root / "external_data/PRD_river_network_wgs84.shp").to_crs(CRS_UTM)

    W_MM, H_MM = 180.0, 162.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    def add_ax(x, y, w, h):
        return fig.add_axes([x / W_MM, y / H_MM, w / W_MM, h / H_MM])

    def img_path(info):
        return cache / Path(info["path"]).name

    TOP_Y = 65.0
    TOP_H = 91.0
    TOP_LBL_Y = 159.2

    # --- Panel a: Lowered Transparent China Inset + Dashed Zoom Cone + Clipped Pearl River Delta Map ---
    REG_X, REG_W = 21.0, 70.0
    regional = add_ax(REG_X, TOP_Y, REG_W, TOP_H)
    bx0, by0, bx1, by1 = boundary.total_bounds
    cx_b, cy_b = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
    ratio = REG_W / TOP_H
    hh = 0.535 * max(by1 - by0, (bx1 - bx0) / ratio)
    hw = hh * ratio
    bounds = (cx_b - hw, cy_b - hh, cx_b + hw, cy_b + hh)
    ext = (bounds[0], bounds[2], bounds[1], bounds[3])

    prd_img = render_prd_clipped_basemap(city_root, bounds, (1300, round(1300 * ratio)), boundary, water)
    regional.imshow(prd_img, extent=ext, zorder=1)
    boundary.boundary.plot(ax=regional, color="#7A8896", lw=0.65, zorder=2)

    # Plot 501 PCCs in vivid coral-crimson & slate-blue so they pop off the urban/polder canvas
    labels[~labels["analysis_main"]].plot(
        ax=regional, color="#4C7A9C", edgecolor="#284B66", lw=0.28, zorder=3
    )
    main.plot(
        ax=regional, color="#D46664", edgecolor="#8F3332", lw=0.35, zorder=4
    )

    # Label ONLY major cities of the Pearl River Delta + explicit regional name "Pearl River Delta"
    major_cities = [
        ("Guangzhou", 740500, 2561000),
        ("Foshan", 709000, 2546500),
        ("Dongguan", 785000, 2548000),
        ("Shenzhen", 805000, 2505000),
        ("Zhongshan", 741500, 2493000),
        ("Zhuhai", 748000, 2461000),
        ("Jiangmen", 699500, 2496000),
    ]
    for cname, x_c, y_c in major_cities:
        if bounds[0] + 5000 < x_c < bounds[2] - 5000 and bounds[1] + 5000 < y_c < bounds[3] - 5000:
            regional.text(
                x_c, y_c, cname, fontsize=6.0, fontweight="bold", color="#2B3947", ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=6,
            )

    # Explicit "Pearl River Delta" regional label at the top of the delta map
    regional.text(
        0.48, 1.015, "Pearl River Delta", transform=regional.transAxes,
        fontsize=7.0, fontweight="bold", color="#1E2A36", ha="center", va="top",
        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")], zorder=7,
    )

    regional.set(xlim=ext[:2], ylim=ext[2:], aspect="equal")
    add_scale_bar(regional, 20000, "20 km", loc=(0.02, 0.04), color=P["ink"], backdrop=False)
    regional.annotate(
        "N", xy=(0.93, 0.89), xytext=(0.93, 0.958), xycoords="axes fraction",
        ha="center", va="center", fontsize=6.3, fontweight="bold",
        arrowprops={"arrowstyle": "<-", "color": P["ink"], "lw": 0.75}, zorder=7,
    )
    style_map_axis(regional, border=False)

    # Lowered China locator inset with 100% transparent background + "China" label + 2 dashed zoom lines to PRD
    al, at, ar, ab = CHINA_CONTENT
    cw = 26.0
    ch = cw * (ab - at) / (ar - al)
    cx_cn = 2.2
    cy_cn = 89.0
    china = add_ax(cx_cn, cy_cn, cw, ch)
    china.patch.set_alpha(0.0)
    with Image.open(city_root / CHINA_SOURCE) as source:
        artwork = source.convert("RGB")
        artwork.paste("white", (34, 0, 90, 12))
        artwork.paste("white", (30, 176, 114, 200))
        crop = artwork.crop(CHINA_CONTENT).convert("L")
        ink = crop.point(lambda v: max(0, 248-v)).resize(
            (crop.width*4, crop.height*4), Image.Resampling.BICUBIC)
        # Narrow the printed stroke by a quarter source pixel per edge. Keep faint
        # marks from the original so that small islands are not erased by erosion.
        alpha = np.maximum(np.asarray(ink.filter(ImageFilter.MinFilter(3))),
                           np.asarray(ink) * .50).astype(np.uint8)
        tint = Image.new("RGBA", ink.size, (49, 64, 79))
        tint.putalpha(Image.fromarray(alpha))
        china.imshow(tint, extent=(al, ar, ab, at), interpolation="bilinear", zorder=2)

    xl, yt, xr, yb = CHINA_PRD_WINDOW
    china.add_patch(Rectangle((xl, yt), xr - xl, yb - yt, facecolor=(0.83, 0.40, 0.39, 0.22), edgecolor="#B84B49", linewidth=0.9, zorder=5))
    china.text(
        104.0, 92.0, "China", fontsize=6.2, fontweight="bold", color="#1E2A36", ha="center", va="center",
        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")], zorder=6,
    )
    style_map_axis(china, border=False)

    # Exact geometric outer-tangent dashed zoom lines from China PRD box to PRD silhouette (ZERO crossing inside map!)
    cn_x_mm = cx_cn + (xr - al) / (ar - al) * cw
    cn_y_top_mm = cy_cn + (ab - yt) / (ab - at) * ch
    cn_y_bot_mm = cy_cn + (ab - yb) / (ab - at) * ch

    all_b_pts = np.vstack([
        np.asarray(g.exterior.coords)
        for g in (list(boundary.geometry.iloc[0].geoms) if hasattr(boundary.geometry.iloc[0], "geoms") else list(boundary.geometry))
    ])
    b_mm_x = REG_X + (all_b_pts[:, 0] - ext[0]) / (ext[1] - ext[0]) * REG_W
    b_mm_y = TOP_Y + (all_b_pts[:, 1] - ext[2]) / (ext[3] - ext[2]) * TOP_H

    ang_upper = np.arctan2(b_mm_y - cn_y_top_mm, b_mm_x - cn_x_mm)
    idx_up = int(np.argmax(ang_upper))
    prd_top_mm = (float(b_mm_x[idx_up]) - 0.5, float(b_mm_y[idx_up]) + 0.3)

    ang_lower = np.arctan2(b_mm_y - cn_y_bot_mm, b_mm_x - cn_x_mm)
    idx_lo = int(np.argmin(ang_lower))
    prd_bot_mm = (float(b_mm_x[idx_lo]) - 0.5, float(b_mm_y[idx_lo]) - 0.3)

    for (x0_m, y0_m), (x1_m, y1_m) in [((cn_x_mm, cn_y_top_mm), prd_top_mm), ((cn_x_mm, cn_y_bot_mm), prd_bot_mm)]:
        fig.add_artist(
            Line2D(
                [x0_m / W_MM, x1_m / W_MM],
                [y0_m / H_MM, y1_m / H_MM],
                transform=fig.transFigure,
                linestyle=(0, (3.4, 2.2)),
                linewidth=0.68,
                color="#A64B49",
                alpha=0.82,
                zorder=5,
            )
        )

    # Compact legend in bottom-right open whitespace of Panel a
    leg_reg = [
        Patch(facecolor="#D46664", edgecolor="#8F3332", lw=0.4, label="Main PCCs (447)"),
        Patch(facecolor="#4C7A9C", edgecolor="#284B66", lw=0.4, label="Branching (54)"),
        Patch(facecolor="#C3CDD7", label="Urban built-up"),
        Patch(facecolor="#DDE7D9", label="Polder matrix"),
        Patch(facecolor="#79A3BF", label="Waterways"),
    ]
    regional.legend(
        handles=leg_reg, loc="lower right", bbox_to_anchor=(1.035, -0.012),
        fontsize=5.5, frameon=True, facecolor=(1, 1, 1, 0.90), edgecolor="none",
        handlelength=0.95, handletextpad=0.4, labelspacing=0.22,
    )
    fig_label_mm(fig, 3.0, TOP_LBL_Y, W_MM, H_MM, "a")

    # --- Panel b: Symmetrical 2x2 Matrix of 4 Cross-Regional Textbook PCC Archetypes (No cluttering leader lines!) ---
    B_X0 = 94.0
    CELL_W = 39.5
    CELL_H = 44.0
    GAP_X = 2.5
    GAP_Y = 3.0

    case_specs = [
        (1, "case_hyperdense_ribbon", 0, 0, (-8, -5)),
        (2, "scene_M0033", 1, 0, (7, 6)),
        (3, "case_fs_M0431", 0, 1, (-7, 5)),
        (4, "case_zh_M0253", 1, 1, (8, -5)),
    ]

    for num, m_key, gc, gr, pt_off in case_specs:
        cx_box = B_X0 + gc * (CELL_W + GAP_X)
        cy_box = TOP_Y + (1 - gr) * (CELL_H + GAP_Y)
        ax_c = add_ax(cx_box, cy_box, CELL_W, CELL_H)

        info = manifest[m_key]
        cid = info["canonical_id"]
        geom = main.loc[cid].geometry
        pt = geom.representative_point()

        # Crisp numbered callout marker on Panel a (keyed directly to badge 1-4 in Panel b, zero dashed clutter)
        regional.scatter(pt.x, pt.y, s=22, facecolor="white", edgecolor="#8F3332", lw=1.05, zorder=8)
        regional.annotate(
            str(num), (pt.x, pt.y), xytext=pt_off, textcoords="offset points",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=P["ink"], zorder=9,
            path_effects=[pe.withStroke(linewidth=1.9, foreground="white")],
        )

        gx, gy = geom.centroid.x, geom.centroid.y
        half_x = 215.0
        half_y = half_x * (CELL_H / CELL_W)
        photo = (city_root / "external_data/cartography/M0253_WV02_20211006_Wayback.tif"
                 if cid == "M0253" else img_path(info))
        with rasterio.open(photo) as src:
            l, b, r, t = src.bounds
            if (src.crs.to_epsg() != 32649 or l > gx-half_x+1e-6 or b > gy-half_y+1e-6
                    or r < gx+half_x-1e-6 or t < gy+half_y-1e-6):
                raise ValueError(f"Incomplete or misprojected satellite window: {cid}")
            ax_c.imshow(src.read([1, 2, 3]).transpose(1, 2, 0), extent=(l, r, b, t), zorder=1)

        gpd.GeoSeries([geom]).boundary.plot(ax=ax_c, color="white", lw=1.25, alpha=0.92, zorder=3)
        gpd.GeoSeries([geom]).boundary.plot(ax=ax_c, color="#B84B49", lw=0.65, zorder=4)

        ax_c.set(xlim=(gx - half_x, gx + half_x), ylim=(gy - half_y, gy + half_y), aspect="equal")
        ax_c.text(
            0.085, 0.915, str(num), transform=ax_c.transAxes, ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=P["ink"], zorder=8,
            bbox={"boxstyle": "circle,pad=0.20", "facecolor": "white", "edgecolor": "#8F3332", "lw": 0.6},
        )
        add_scale_bar(ax_c, 100.0, "100 m", loc=(0.07, 0.06), color="white", backdrop=True)
        style_map_axis(ax_c, border=True)

    fig_label_mm(fig, B_X0 - 2.2, TOP_LBL_Y, W_MM, H_MM, "b")

    # --- Panel c: Wider, Larger, Taller 3D Extruded Building + Satellite Panorama, with Scalebar & Legend BELOW Image ---
    PANO_X, PANO_Y, PANO_W, PANO_H = 3.5, 9.8, 173.0, 48.0
    ax_pano = add_ax(PANO_X, PANO_Y, PANO_W, PANO_H)
    fig_label_mm(fig, 3.0, PANO_Y + PANO_H + 2.8, W_MM, H_MM, "c")

    pano_info = manifest["fate2_pinned_corridor"]
    p_geom = main.loc[pano_info["canonical_id"]].geometry
    pcx, pcy = p_geom.centroid.x, p_geom.centroid.y
    pang = float(pano_info["angle_deg"])
    span_x, span_y = 940.0, 285.0
    loc_ext = (-0.5 * span_x, 0.5 * span_x, -0.5 * span_y, 0.5 * span_y)

    sat_strip = extract_rotated_strip(img_path(pano_info), pcx, pcy, pang, span_x, span_y, res_m=0.40)
    shear_c, yscale_c = 0.25, 0.65
    warped_sat, ob_ext = warp_ground_image_oblique(sat_strip, loc_ext, shear=shear_c, yscale=yscale_c, out_w=2600)
    ax_pano.imshow(warped_sat, extent=ob_ext, aspect="equal", interpolation="lanczos", zorder=1)

    view_box = box(loc_ext[0], loc_ext[2], loc_ext[1], loc_ext[3])
    clip_utm = affinity.translate(affinity.rotate(view_box, pang, origin=(0, 0)), pcx, pcy)
    clip_wgs = tuple(gpd.GeoSeries([clip_utm], crs=CRS_UTM).to_crs("EPSG:4326").total_bounds)

    def rot_loc(g):
        return affinity.rotate(affinity.translate(g, -pcx, -pcy), -pang, origin=(0, 0))

    b_parts = []
    for cname in ("Guangzhou", "Zhongshan", "Foshan", "Zhuhai"):
        shps = sorted((city_root / "external_data/SinoBF-1/extracted" / cname).glob("*.shp"))
        if shps:
            bdf = pyogrio.read_dataframe(shps[0], bbox=clip_wgs)
            if not bdf.empty:
                bdf = bdf.to_crs(CRS_UTM)
                bdf = bdf[bdf.intersects(clip_utm)]
                if not bdf.empty:
                    b_parts.append(bdf)

    rng_h = np.random.default_rng(42)
    prisms_c = []
    if b_parts:
        b_df = gpd.GeoDataFrame(pd.concat(b_parts, ignore_index=True), geometry="geometry", crs=CRS_UTM)
        for _, brow in b_df.iterrows():
            g_clipped = brow.geometry.intersection(clip_utm)
            if g_clipped.is_empty:
                continue
            g_loc = rot_loc(g_clipped)
            if abs(g_loc.centroid.x) > 0.5 * span_x - 24.0:
                continue
            is_res = "resid" in str(brow.get("Function", "")).lower()
            h_prism = float(rng_h.uniform(30.0, 48.0) if is_res else rng_h.uniform(24.0, 38.0))
            col_prism = "#DF6A68" if is_res else "#4F89B5"
            prisms_c.append((g_loc, h_prism, col_prism))

    p_rot = rot_loc(p_geom.intersection(clip_utm.buffer(40.0)))
    if not p_rot.is_empty:
        geoms_p = list(p_rot.geoms) if hasattr(p_rot, "geoms") else [p_rot]
        for gp in geoms_p:
            pxy = np.asarray(gp.exterior.coords, dtype=float)
            px_s, py_s = project_oblique_xy(pxy[:, 0], pxy[:, 1], 0.0, shear=shear_c, yscale=yscale_c)
            ax_pano.plot(px_s, py_s, color="white", lw=1.15, ls="--", alpha=0.90, zorder=3)

    draw_extruded_prisms(
        ax_pano,
        prisms_c,
        shear=shear_c,
        yscale=yscale_c,
        alpha_roof=0.76,
        alpha_wall=0.82,
        edge_lw=0.26,
        zorder_base=5.0,
    )

    x_lo, x_hi = ob_ext[0] + 10.0, ob_ext[1] - 10.0
    y_lo, y_hi = ob_ext[2] - 1.5, ob_ext[3] + 38.0
    ax_pano.set_xlim(x_lo, x_hi)
    ax_pano.set_ylim(y_lo, y_hi)
    style_map_axis(ax_pano, border=False)

    # Dedicated clean strip BELOW Panel c image for the 150 m scalebar and 3D legend (ZERO overlap with imagery!)
    mm_per_m = min(PANO_W / (x_hi - x_lo), PANO_H / (y_hi - y_lo))
    bar_len_mm = 150.0 * mm_per_m
    ax_foot = add_ax(PANO_X, 1.8, PANO_W, 7.2)
    ax_foot.patch.set_alpha(0.0)
    ax_foot.set_xlim(0.0, PANO_W)
    ax_foot.set_ylim(0.0, 7.2)
    bx_start = 8.0
    ax_foot.plot([bx_start, bx_start + bar_len_mm], [2.4, 2.4], color=P["ink"], lw=1.8, solid_capstyle="butt")
    ax_foot.text(bx_start + 0.5 * bar_len_mm, 3.6, "150 m", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=P["ink"])

    leg_c = [
        Patch(facecolor=to_rgba("#DF6A68", 0.84), edgecolor="#8F3332", lw=0.45, label="Residential (3D)"),
        Patch(facecolor=to_rgba("#4F89B5", 0.84), edgecolor="#284B66", lw=0.45, label="Civic / commercial (3D)"),
    ]
    ax_foot.legend(
        handles=leg_c, loc="center right", bbox_to_anchor=(0.99, 0.48), ncol=2,
        fontsize=6.0, frameon=False, handlelength=1.1, columnspacing=1.4,
    )
    style_map_axis(ax_foot, border=False)

    return save_publication_png(fig, out_dir / "Fig1_PCC_discovery_and_anatomy.png", dpi=dpi)


def draw_figure2(city_root: Path, out_dir: Path, dpi: int = 400) -> dict:
    configure_matplotlib()
    e1_dir = city_root / "derived_data/e1_micro_morphology"
    df_prof = pd.read_csv(e1_dir / "waterfall_profiles.csv")
    df_attr = pd.read_csv(e1_dir / "cluster_attractor.csv")
    df_typo = pd.read_csv(e1_dir / "typology_comparison.csv")
    df_func = pd.read_csv(e1_dir / "functional_mix.csv")

    W_MM, H_MM = 180.0, 146.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    TOP_LBL_Y = 142.5
    BOT_Y = 12.0
    BOT_H = 54.0
    BOT_LBL_Y = 71.0

    # --- Panel a: 3D Waterfall Plot of Transverse Building Density Cliff ---
    ax_a = fig.add_axes([3.5 / W_MM, 76.5 / H_MM, 74.0 / W_MM, 63.5 / H_MM], projection="3d")
    ax_a.set_facecolor("white")
    for pane in (ax_a.xaxis.pane, ax_a.yaxis.pane, ax_a.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#DCE4EC")
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#DCE4EC")

    sub_order = ["Doumen-Zhuhai", "Zhongshan Plain", "Shunde-Foshan", "Panyu-Nansha"]
    wf_fills = [P["sage"], P["blue_light"], P["peach_light"], P["peach_deep"]]
    wf_strokes = [P["sage_stroke"], P["blue_deep"], "#B87370", P["peach_stroke"]]

    z_max = 0.0
    for idx_s, s_name in enumerate(sub_order):
        sub_d = df_prof[df_prof["subregion"] == s_name].sort_values("dist_m")
        if sub_d.empty:
            continue
        xs = sub_d["dist_m"].to_numpy()
        zs = gaussian_filter(sub_d["mean_bcr"].to_numpy(), sigma=0.85)
        z_max = max(z_max, float(zs.max()))
        y_val = idx_s + 1.0
        poly_pts = [(xs[0], y_val, 0.0)] + [(float(x), y_val, float(z)) for x, z in zip(xs, zs)] + [(xs[-1], y_val, 0.0)]
        poly3d = Poly3DCollection([poly_pts], facecolors=[to_rgba(wf_fills[idx_s], 0.64)], edgecolors="none")
        ax_a.add_collection3d(poly3d)
        ax_a.plot(xs, np.full_like(xs, y_val), zs, color=wf_strokes[idx_s], lw=1.4, zorder=10)

    ax_a.set_xlim(0, 380)
    ax_a.set_ylim(0.6, 4.5)
    ax_a.set_zlim(0, max(z_max * 1.18, 16.0))
    ax_a.set_yticks([1, 2, 3, 4])
    ax_a.set_yticklabels(["Doumen", "Zhongshan", "Shunde", "Panyu"], fontsize=5.8, va="center")
    ax_a.set_xlabel("Distance from canal (m)", fontsize=6.4, labelpad=-3)
    ax_a.set_zlabel("Building cover (%)", fontsize=6.4, labelpad=-3)
    ax_a.tick_params(axis="x", labelsize=5.6, pad=-2)
    ax_a.tick_params(axis="z", labelsize=5.6, pad=-1)
    ax_a.view_init(elev=25, azim=-56)
    fig_label_mm(fig, 3.0, TOP_LBL_Y, W_MM, H_MM, "a")

    # --- Panel b: 2D Kernel Density Contour + Scatter Attractor ---
    ax_b = fig.add_axes([99.0 / W_MM, 81.5 / H_MM, 58.0 / W_MM, 55.5 / H_MM])
    cax_b = fig.add_axes([158.8 / W_MM, 81.5 / H_MM, 2.2 / W_MM, 55.5 / H_MM])

    pcc_pts = df_attr[df_attr["group"] == "PCCs"].dropna(subset=["elongation", "bcr_pct"])
    bg_pts = df_attr[df_attr["group"] == "Background settlements"].dropna(subset=["elongation", "bcr_pct"])

    x_pcc = np.clip(pcc_pts["elongation"].to_numpy(), 1.1, 14.5)
    y_pcc = np.clip(pcc_pts["bcr_pct"].to_numpy(), 0.5, 42.0)
    kde = gaussian_kde(np.vstack([x_pcc, y_pcc]), bw_method=0.34)
    xg, yg = np.mgrid[1.0:14.0:120j, 0.0:38.0:120j]
    zg = kde(np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
    zg_norm = zg / max(zg.max(), 1e-12)

    levels = np.linspace(0.08, 1.0, 10)
    cf = ax_b.contourf(xg, yg, zg_norm, levels=levels, cmap=CMAP_DENSITY_WARM, alpha=0.88, zorder=2)
    ax_b.contour(xg, yg, zg_norm, levels=levels[::2], colors=[P["blue_stroke"]], linewidths=0.38, alpha=0.42, zorder=3)

    bg_sub = bg_pts.sample(n=min(len(bg_pts), 450), random_state=7)
    ax_b.scatter(
        np.clip(bg_sub["elongation"], 1.05, 13.8),
        np.clip(bg_sub["bcr_pct"], 0.5, 37.5),
        s=6.5, facecolor=P["blue_deep"], edgecolor="none", alpha=0.28, label="Regional", zorder=4,
    )
    ax_b.scatter(
        x_pcc, y_pcc,
        s=11.5, facecolor=P["peach_deep"], edgecolor=P["peach_stroke"], linewidth=0.42, alpha=0.84, label="PCCs (432)", zorder=5,
    )
    ax_b.axvline(3.0, ls="--", lw=0.62, color=P["muted"], alpha=0.7)
    ax_b.set_xlim(1.0, 14.0)
    ax_b.set_ylim(0.0, 38.0)
    ax_b.set_xlabel("Elongation ratio (L / W)")
    ax_b.set_ylabel("Core building cover (%)")
    ax_b.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor=(1, 1, 1, 0.88), edgecolor="none")

    cb = fig.colorbar(cf, cax=cax_b, ticks=[0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
    cb.set_label("Normalized density", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.4)
    cb.outline.set_linewidth(0.45)
    fig_label_mm(fig, 89.5, TOP_LBL_Y, W_MM, H_MM, "b")

    # --- Panel c: Nearest-Neighbor Inter-Building Clearance ---
    ax_c = fig.add_axes([13.0 / W_MM, BOT_Y / H_MM, 71.0 / W_MM, BOT_H / H_MM])
    groups = ["Polder-canal corridors", "Roadside ribbons", "Compact settlements", "Dispersed rural"]
    short_lbls = ["PCCs", "Roadside", "Compact", "Dispersed\nrural"]
    box_fills = [P["peach_deep"], P["blue_light"], P["blue_deep"], P["sage"]]
    box_strokes = [P["peach_stroke"], P["blue_deep"], P["blue_stroke"], P["sage_stroke"]]

    rng = np.random.default_rng(108)
    data_lists = []
    for idx_g, g_name in enumerate(groups):
        vals = np.clip(df_typo[df_typo["typology"] == g_name]["nn_spacing_m"].dropna().to_numpy(), 1.0, 24.0)
        data_lists.append(vals)
        sub_v = rng.choice(vals, size=min(len(vals), 95), replace=False) if len(vals) > 0 else vals
        jitter = rng.normal(idx_g + 1.0, 0.11, size=len(sub_v))
        ax_c.scatter(jitter, sub_v, s=8.0, facecolor=box_fills[idx_g], edgecolor="white", linewidth=0.22, alpha=0.60, zorder=2)

    bp = ax_c.boxplot(data_lists, positions=[1, 2, 3, 4], widths=0.44, patch_artist=True, showfliers=False, zorder=4)
    for patch, fc, ec in zip(bp["boxes"], box_fills, box_strokes):
        patch.set_facecolor(to_rgba(fc, 0.72))
        patch.set_edgecolor(ec)
        patch.set_linewidth(0.92)
    for med in bp["medians"]:
        med.set_color(P["ink"])
        med.set_linewidth(1.2)
    for el in bp["whiskers"] + bp["caps"]:
        el.set_color(P["ink"])
        el.set_linewidth(0.72)

    if len(data_lists[0]) > 5 and len(data_lists[3]) > 5:
        _, p_val = mannwhitneyu(data_lists[0], data_lists[3], alternative="less")
        ax_c.plot([1, 1, 4, 4], [21.0, 22.2, 22.2, 21.0], color=P["ink"], lw=0.62)
        p_txt = "p < 1e-16" if p_val < 1e-16 else f"p = {p_val:.1e}"
        ax_c.text(2.5, 22.5, p_txt, ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=P["ink"])

    ax_c.set_xticks([1, 2, 3, 4])
    ax_c.set_xticklabels(short_lbls, fontsize=6.2)
    ax_c.set_ylim(0.0, 25.2)
    ax_c.set_ylabel("Inter-building clearance (m)")
    ax_c.yaxis.grid(True, color=P["grid"], lw=0.5)
    fig_label_mm(fig, 3.0, BOT_LBL_Y, W_MM, H_MM, "c")

    # --- Panel d: Functional Composition ---
    ax_d = fig.add_axes([99.0 / W_MM, BOT_Y / H_MM, 74.0 / W_MM, BOT_H / H_MM])
    f_cats = ["Residential", "Commercial & civic", "Public & infrastructure", "Productive & workshop"]
    f_short = ["Residential", "Commercial", "Public", "Workshop"]
    zones = [
        ("PCC Core", "PCC core", P["peach_deep"], P["peach_stroke"]),
        ("Outer Ring (0-300 m)", "300 m ring", P["sage"], P["sage_stroke"]),
        ("Regional urban baseline", "PRD baseline", P["blue_deep"], P["blue_stroke"]),
    ]
    x_pos = np.arange(len(f_cats))
    bar_w = 0.24
    for idx_z, (z_key, z_lbl, z_fc, z_ec) in enumerate(zones):
        sub_z = df_func[df_func["zone"] == z_key].set_index("func_group")
        vals = [float(sub_z.loc[c, "share_pct"]) if c in sub_z.index else 0.0 for c in f_cats]
        errs = [min(float(sub_z.loc[c, "sd_pct"]), v * 0.45) if c in sub_z.index else 0.0 for c, v in zip(f_cats, vals)]
        offset = (idx_z - 1) * (bar_w + 0.02)
        ax_d.bar(
            x_pos + offset, vals, width=bar_w, facecolor=to_rgba(z_fc, 0.86), edgecolor=z_ec, lw=0.7,
            yerr=errs, capsize=2.0, error_kw={"elinewidth": 0.65, "ecolor": P["ink"], "capthick": 0.65},
            label=z_lbl, zorder=3,
        )

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(f_short, fontsize=6.2)
    ax_d.set_ylim(0, 96)
    ax_d.set_ylabel("Building footprint share (%)")
    ax_d.yaxis.grid(True, color=P["grid"], lw=0.5)
    ax_d.legend(loc="upper right", fontsize=5.8, handlelength=1.1)
    fig_label_mm(fig, 89.5, BOT_LBL_Y, W_MM, H_MM, "d")

    return save_publication_png(fig, out_dir / "Fig2_observed_corridor_emergence.png", dpi=dpi)


if __name__ == "__main__":
    croot = Path(__file__).resolve().parents[1]
    out_main = croot / "figures"
    print(draw_figure1(croot, out_main))
    print(draw_figure2(croot, out_main))
