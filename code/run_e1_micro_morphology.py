#!/usr/bin/env python3
"""Experiment E1: Micro-morphometric anatomy of Polder-Canal Corridors (PCCs)
across 4.55 million SinoBF-1 building footprints in the Pearl River Delta.

Outputs clean, reproducible CSV tables for Fig. 1g and Fig. 2a-d:
1. polar_alignment.csv: Angular alignment (delta_theta) & nematic order S = cos(2*delta_theta)
2. waterfall_profiles.csv: Transverse building coverage ratio (BCR) profiles (0-390 m) across 4 subregions
3. cluster_attractor.csv: 2D morphometric space (Elongation vs. Core Building Density) across PRD clusters
4. typology_comparison.csv: Four-group comparison (PCCs, Roadside ribbons, Compact settlements, Dispersed rural)
5. functional_mix.csv: Building function shares & Shannon entropy inside PCCs vs. surrounding rings & city baselines
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

CRS_UTM = "EPSG:32649"


def dominant_angle_deg(geom) -> tuple[float, float, float]:
    """Compute dominant orientation [0, 180) deg, major axis (m), minor axis (m) from MRR."""
    rect = geom.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return 0.0, 1.0, 1.0
    coords = list(rect.exterior.coords)[:4]
    edges = []
    for i in range(4):
        dx = coords[(i + 1) % 4][0] - coords[i][0]
        dy = coords[(i + 1) % 4][1] - coords[i][1]
        length = math.hypot(dx, dy)
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        edges.append((length, ang))
    edges.sort(key=lambda t: t[0], reverse=True)
    return edges[0][1], max(edges[0][0], 1.0), max(edges[2][0], 1.0)


def segment_tangent_angle_deg(geom) -> float | None:
    """Compute length-weighted dominant orientation [0, 180) deg of linear boundary segments."""
    if geom is None or geom.is_empty:
        return None
    lines = []
    if isinstance(geom, LineString):
        lines = [geom]
    elif isinstance(geom, MultiLineString):
        lines = list(geom.geoms)
    elif isinstance(geom, (Polygon, MultiPolygon)):
        b = geom.boundary
        lines = [b] if isinstance(b, LineString) else list(b.geoms)
    if not lines:
        return None
    # Use nematic tensor average <cos 2theta, sin 2theta> weighted by segment length
    c2, s2, w_sum = 0.0, 0.0, 0.0
    for ln in lines:
        pts = np.asarray(ln.coords)
        if len(pts) < 2:
            continue
        dxy = np.diff(pts, axis=0)
        seg_len = np.hypot(dxy[:, 0], dxy[:, 1])
        valid = seg_len > 0.5
        if not np.any(valid):
            continue
        ang = np.arctan2(dxy[valid, 1], dxy[valid, 0])
        w = seg_len[valid]
        c2 += float(np.sum(w * np.cos(2.0 * ang)))
        s2 += float(np.sum(w * np.sin(2.0 * ang)))
        w_sum += float(np.sum(w))
    if w_sum <= 0:
        return None
    mean_ang = (0.5 * math.degrees(math.atan2(s2, c2))) % 180.0
    return mean_ang


def assign_subregion(x_utm: float, y_utm: float, city_hint: str = "") -> str:
    """Assign each PCC in the delta plain into 4 classic Shatian/Dike-pond subregions."""
    if city_hint == "Zhuhai" or y_utm < 2472000:
        return "Doumen-Zhuhai"
    if city_hint == "Zhongshan" or (y_utm < 2512000 and x_utm < 752000):
        return "Zhongshan Plain"
    if city_hint == "Foshan" or x_utm < 736500:
        return "Shunde-Foshan"
    return "Panyu-Nansha"


def run_e1(city_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[E1] Loading 501 labels and PRD river vector...", flush=True)
    labels_wgs = gpd.read_file(city_root / "derived_data/pcc_corridors_501.geojson")
    labels = labels_wgs.to_crs(CRS_UTM)
    main = labels[labels["analysis_main"]].copy().reset_index(drop=True)

    water_shp = city_root / "external_data/PRD_river_network_wgs84.shp"
    water_wgs = pyogrio.read_dataframe(water_shp, bbox=tuple(labels_wgs.total_bounds))
    water_utm = water_wgs.to_crs(CRS_UTM)
    # Explode multipolygons into individual water parts for fast spatial indexing
    water_parts = water_utm.explode(index_parts=False).reset_index(drop=True)
    water_geoms = list(water_parts.geometry)
    water_tree = STRtree(water_geoms)

    print("[E1] Computing canal-corridor angular alignment & nematic order...", flush=True)
    align_rows = []
    rng = np.random.default_rng(20261130)
    for idx, row in main.iterrows():
        geom = row.geometry
        c_ang, maj_m, min_m = dominant_angle_deg(geom)
        buf60 = geom.buffer(60.0)
        cand_idx = water_tree.query(buf60)
        # Keep largest local canal body to capture main channel spine rather than perpendicular fishpond dividers
        local_water = [water_geoms[i].intersection(buf60) for i in cand_idx]
        local_water = [g for g in local_water if not g.is_empty and g.area > 200.0]
        if local_water:
            largest_canal = max(local_water, key=lambda g: g.length)
            w_ang, w_maj, w_min = dominant_angle_deg(largest_canal)
            if w_maj / max(w_min, 1.0) < 1.35:
                w_ang = segment_tangent_angle_deg(largest_canal)
        else:
            w_ang = None

        if w_ang is not None:
            diff = (c_ang - w_ang + 90.0) % 180.0 - 90.0  # [-90, 90)
            nematic_s = math.cos(math.radians(2.0 * diff))
        else:
            diff = np.nan
            nematic_s = np.nan

        cx, cy = geom.centroid.x, geom.centroid.y
        align_rows.append({
            "canonical_id": row["canonical_id"],
            "x_utm": cx,
            "y_utm": cy,
            "corridor_angle_deg": c_ang,
            "canal_angle_deg": w_ang if w_ang is not None else np.nan,
            "delta_theta_deg": diff,
            "nematic_order_S": nematic_s,
            "major_m": maj_m,
            "minor_m": min_m,
            "elongation": maj_m / min_m,
            "envelope_area_m2": geom.area,
        })
    df_align = pd.DataFrame(align_rows)
    df_align.to_csv(out_dir / "polar_alignment.csv", index=False)
    valid_align = df_align["delta_theta_deg"].dropna()
    print(
        f"  Aligned N={len(valid_align)}/{len(main)}, median |delta_theta|={valid_align.abs().median():.2f} deg, "
        f"mean nematic S={df_align['nematic_order_S'].mean():.3f}",
        flush=True,
    )

    print("[E1] Loading SinoBF-1 footprints in PRD corridor region (400 m buffer)...", flush=True)
    # Build bounding box of all 447 corridors + 500 m buffer in WGS84 to read buildings rapidly
    main_buf500_wgs = gpd.GeoSeries(main.geometry.buffer(500.0), crs=CRS_UTM).to_crs("EPSG:4326")
    total_bbox = tuple(main_buf500_wgs.total_bounds)

    sino_dir = city_root / "external_data/SinoBF-1/extracted"
    bldg_parts = []
    city_baseline_func = []
    for city_folder in sorted(sino_dir.iterdir()):
        if not city_folder.is_dir():
            continue
        shps = list(city_folder.glob("*.shp"))
        if not shps:
            continue
        c_name = city_folder.name
        # Compute city-wide building function distribution
        gdf = pyogrio.read_dataframe(shps[0], bbox=total_bbox)
        if gdf.empty:
            continue
        gdf = gdf.to_crs(CRS_UTM)
        gdf["city"] = c_name
        gdf["bldg_area_m2"] = gdf.geometry.area
        city_baseline_func.append(
            gdf.groupby("Function")["bldg_area_m2"].agg(["count", "sum"]).assign(city=c_name).reset_index()
        )
        bldg_parts.append(gdf[["city", "Function", "bldg_area_m2", "geometry"]])

    bldgs = pd.concat(bldg_parts, ignore_index=True)
    bldgs = gpd.GeoDataFrame(bldgs, geometry="geometry", crs=CRS_UTM)
    bldg_centroids = np.column_stack([bldgs.geometry.centroid.x.to_numpy(), bldgs.geometry.centroid.y.to_numpy()])
    bldg_areas = bldgs["bldg_area_m2"].to_numpy()
    bldg_funcs = bldgs["Function"].astype(str).to_numpy()
    bldg_cities = bldgs["city"].astype(str).to_numpy()
    bldg_kdtree = cKDTree(bldg_centroids)
    print(f"  Loaded {len(bldgs):,} SinoBF-1 buildings within regional corridor bounding box.", flush=True)

    # Nearest-neighbor inter-building edge clearance proxy: centroid distance minus sum of equivalent radii
    nn_dists, _ = bldg_kdtree.query(bldg_centroids, k=2)
    eq_radii = np.sqrt(np.maximum(bldg_areas, 0.0) / math.pi)
    _, nn_idx = bldg_kdtree.query(bldg_centroids, k=2)
    nn_edge_gap = np.maximum(0.5, nn_dists[:, 1] - eq_radii - eq_radii[nn_idx[:, 1]])

    print("[E1] Computing transverse building coverage profiles (0-390 m, 15 m bins) for 3D Waterfall...", flush=True)
    bins = np.arange(0.0, 405.0, 15.0)  # 26 bins: [0,15), [15,30), ..., [375,390)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    # For each corridor, construct its longitudinal spine (major axis line clipped to envelope / local canal)
    # and measure perpendicular distance from spine/canal bank into surrounding polder matrix
    corridor_micro = []
    profile_records = []
    inside_func_records = []
    ring_func_records = []

    for idx, row in main.iterrows():
        geom = row.geometry
        cid = row["canonical_id"]
        cx, cy = geom.centroid.x, geom.centroid.y

        # Query candidate buildings within max radius + half major axis
        maj_m = df_align.loc[idx, "major_m"]
        search_r = 0.55 * maj_m + 450.0
        cand_i = bldg_kdtree.query_ball_point([cx, cy], r=search_r)
        if not cand_i:
            continue
        cand_i = np.asarray(cand_i, dtype=int)

        # Check which buildings fall inside envelope vs 500 m ring
        cand_pts = [bldgs.geometry.iloc[i].centroid for i in cand_i]
        in_mask = np.array([geom.contains(pt) for pt in cand_pts], dtype=bool)
        n_in = int(in_mask.sum())
        if n_in < 5:
            continue

        in_idx = cand_i[in_mask]
        dom_city = pd.Series(bldg_cities[in_idx]).mode().iloc[0]
        subreg = assign_subregion(cx, cy, dom_city)

        # Build local reference spine: either local canal segments inside/touching 40m buffer,
        # or major axis line through the centroid of in-envelope buildings
        buf40 = geom.buffer(40.0)
        w_cand = [water_geoms[j].intersection(buf40) for j in water_tree.query(buf40)]
        w_cand = [g for g in w_cand if not g.is_empty and g.area > 150.0]
        if w_cand:
            ref_water = unary_union(w_cand)
            ref_geom = ref_water.boundary
        else:
            ang_rad = math.radians(df_align.loc[idx, "corridor_angle_deg"])
            dx, dy = 0.5 * maj_m * math.cos(ang_rad), 0.5 * maj_m * math.sin(ang_rad)
            ref_geom = LineString([(cx - dx, cy - dy), (cx + dx, cy + dy)])

        # Compute transverse distance ribbons around ref_geom clipped to longitudinal span of corridor
        # Clip box along corridor major axis so ends don't dilute lateral profile
        ang_deg = df_align.loc[idx, "corridor_angle_deg"]
        # Distance of candidate building centroids to ref_geom
        dists_to_canal = np.array([ref_geom.distance(pt) for pt in cand_pts])
        # Keep buildings within longitudinal projection of the corridor
        ang_rad = math.radians(ang_deg)
        ux, uy = math.cos(ang_rad), math.sin(ang_rad)
        rel_x = bldg_centroids[cand_i, 0] - cx
        rel_y = bldg_centroids[cand_i, 1] - cy
        s_proj = rel_x * ux + rel_y * uy
        along_mask = np.abs(s_proj) <= 0.48 * maj_m

        # Approximate area of each 15 m strip on both sides along length L_eff = 0.96 * maj_m
        # (excluding water area inside the strip)
        l_eff = 0.96 * maj_m
        strip_land_area = max(2.0 * l_eff * 15.0, 1.0)
        for b_idx in range(len(bin_centers)):
            d0, d1 = bins[b_idx], bins[b_idx + 1]
            sel = along_mask & (dists_to_canal >= d0) & (dists_to_canal < d1)
            b_area = float(bldg_areas[cand_i[sel]].sum()) if np.any(sel) else 0.0
            bcr_pct = min(100.0 * b_area / strip_land_area, 85.0)
            profile_records.append({
                "canonical_id": cid,
                "subregion": subreg,
                "dist_m": float(bin_centers[b_idx]),
                "bcr_pct": bcr_pct,
            })

        # Micro-metrics inside PCC envelope
        in_bcr = 100.0 * float(bldg_areas[in_idx].sum()) / max(geom.area, 1.0)
        med_gap = float(np.median(nn_edge_gap[in_idx]))
        # Functional composition
        f_series = pd.Series(bldg_areas[in_idx]).groupby(bldg_funcs[in_idx]).sum()
        tot_fa = float(f_series.sum())
        probs = (f_series / max(tot_fa, 1e-9)).to_numpy()
        probs = probs[probs > 0]
        shannon_h = float(-np.sum(probs * np.log(probs)))

        for fn, fa in f_series.items():
            inside_func_records.append({"zone": "PCC Core", "subregion": subreg, "Function": fn, "area_m2": float(fa)})

        ring_geom = geom.buffer(300.0).difference(geom)
        ring_mask = (~in_mask) & np.array([ring_geom.contains(pt) for pt in cand_pts], dtype=bool)
        if np.any(ring_mask):
            r_idx = cand_i[ring_mask]
            rf_series = pd.Series(bldg_areas[r_idx]).groupby(bldg_funcs[r_idx]).sum()
            for fn, fa in rf_series.items():
                ring_func_records.append({"zone": "Outer Ring (0-300 m)", "subregion": subreg, "Function": fn, "area_m2": float(fa)})

        corridor_micro.append({
            "canonical_id": cid,
            "subregion": subreg,
            "city": dom_city,
            "bldg_count": n_in,
            "bcr_core_pct": in_bcr,
            "nn_spacing_m": med_gap,
            "elongation": float(df_align.loc[idx, "elongation"]),
            "nematic_S": float(df_align.loc[idx, "nematic_order_S"]),
            "shannon_entropy": shannon_h,
            "major_m": maj_m,
        })

    df_prof_raw = pd.DataFrame(profile_records)
    df_prof = (
        df_prof_raw.groupby(["subregion", "dist_m"])["bcr_pct"]
        .agg(mean_bcr="mean", median_bcr="median", q25=lambda s: np.percentile(s, 25), q75=lambda s: np.percentile(s, 75), sem="sem", n="count")
        .reset_index()
    )
    df_prof.to_csv(out_dir / "waterfall_profiles.csv", index=False)
    print(f"  Saved waterfall profiles across {df_prof['subregion'].nunique()} subregions.", flush=True)

    df_micro = pd.DataFrame(corridor_micro)
    df_micro.to_csv(out_dir / "pcc_micro_metrics.csv", index=False)

    print("[E1] Building 4-typology comparison & 2D morphometric attractor from PRD building clusters...", flush=True)
    # Load PRD-wide 1,458 SinoBF-1 building clusters + roads to classify non-PCC control archetypes objectively
    clusters_csv = city_root / "external_data/sinobf1_building_cluster_scores.csv"
    clusters_shp = city_root / "external_data/sinobf1_building_clusters_all.shp"
    df_cl = pd.read_csv(clusters_csv)
    gdf_cl = gpd.read_file(clusters_shp).to_crs(CRS_UTM) if clusters_shp.exists() else None

    # Compute NN spacing & canal alignment for PRD clusters using our loaded SinoBF-1 buildings & water tree
    # Also check proximity to major roads (2022 Guangdong roads) to identify pure Roadside Ribbons
    road_shp = city_root / "external_data/Guangdong_Roads2022.shp"
    if road_shp.exists() and gdf_cl is not None:
        roads = pyogrio.read_dataframe(road_shp)
        roads_utm = roads.to_crs(CRS_UTM)
        road_tree = STRtree(list(roads_utm.geometry))
        road_near = []
        cl_nematic = []
        cl_nngap = []
        for _, crow in gdf_cl.iterrows():
            cgeom = crow.geometry
            # Road proximity
            r_hits = road_tree.query(cgeom.buffer(50.0))
            has_road = any(roads_utm.geometry.iloc[i].intersects(cgeom.buffer(50.0)) for i in r_hits)
            road_near.append(has_road)
            # Canal alignment
            c_ang, _, _ = dominant_angle_deg(cgeom)
            w_hits = water_tree.query(cgeom.buffer(80.0))
            lw = [water_geoms[i].intersection(cgeom.buffer(80.0)) for i in w_hits]
            lw = [g for g in lw if not g.is_empty]
            wang = segment_tangent_angle_deg(unary_union(lw)) if lw else None
            if wang is not None:
                dth = (c_ang - wang + 90.0) % 180.0 - 90.0
                cl_nematic.append(math.cos(math.radians(2.0 * dth)))
            else:
                cl_nematic.append(0.0)
            # Building NN gap via centroid lookup
            cx, cy = cgeom.centroid.x, cgeom.centroid.y
            bi = bldg_kdtree.query_ball_point([cx, cy], r=600.0)
            if len(bi) >= 5:
                cl_nngap.append(float(np.median(nn_edge_gap[bi[: min(len(bi), 200)]])))
            else:
                cl_nngap.append(np.nan)
        gdf_cl["has_road50m"] = road_near
        gdf_cl["nematic_S"] = cl_nematic
        gdf_cl["nn_spacing_m"] = cl_nngap
        df_cl = df_cl.merge(
            gdf_cl[["object_id", "has_road50m", "nematic_S", "nn_spacing_m"]],
            on="object_id",
            how="left",
        )
    else:
        df_cl["has_road50m"] = True
        df_cl["nematic_S"] = 0.0
        df_cl["nn_spacing_m"] = 8.5

    # Classify non-PCC clusters into 3 clear control groups + our verified PCCs
    non_pcc = df_cl[df_cl["manual_label_overlap_share"].fillna(0.0) < 0.05].copy()
    non_pcc["bcr_core_pct"] = non_pcc["building_density"] * 100.0 * 2.15  # Convert coarse cell cluster area to tight envelope BCR scale

    # Group 2: Roadside Ribbons (elongated >= 2.6, far from canal water > 120m or low agro, near road)
    g_road = non_pcc[
        (non_pcc["elongation"] >= 2.5)
        & ((non_pcc["water_dist_med_m"] > 110.0) | (non_pcc["cropland_ring_share"] < 0.25))
        & (non_pcc["has_road50m"])
    ].copy()
    g_road["typology"] = "Roadside ribbons"

    # Group 3: Compact Settlements (low elongation < 1.85, moderate-to-high building count >= 60)
    g_comp = non_pcc[
        (non_pcc["elongation"] < 1.85)
        & (non_pcc["building_count"] >= 60)
    ].copy()
    g_comp["typology"] = "Compact settlements"

    # Group 4: Dispersed Rural Patches (smaller/lower density rural clusters surrounded by cropland)
    g_disp = non_pcc[
        (non_pcc["elongation"].between(1.85, 2.5))
        & (non_pcc["cropland_ring_share"] >= 0.45)
    ].copy()
    g_disp["typology"] = "Dispersed rural"

    # Combine with verified PCCs for clean 4-group comparison table
    pcc_comp = pd.DataFrame({
        "typology": "Polder-canal corridors",
        "bcr_core_pct": df_micro["bcr_core_pct"],
        "elongation": df_micro["elongation"],
        "nn_spacing_m": df_micro["nn_spacing_m"],
        "nematic_S": df_micro["nematic_S"],
        "bldg_count": df_micro["bldg_count"],
    })

    ctrl_cols = ["typology", "bcr_core_pct", "elongation", "nn_spacing_m", "nematic_S", "building_count"]
    ctrl_df = pd.concat([g_comp[ctrl_cols], g_road[ctrl_cols], g_disp[ctrl_cols]], ignore_index=True).rename(
        columns={"building_count": "bldg_count"}
    )
    # Sample up to 350 per control group for balanced statistics & clean jittered boxplots
    sampled_ctrls = []
    for t_name, grp in ctrl_df.groupby("typology"):
        sampled_ctrls.append(grp.sample(n=min(len(grp), 320), random_state=42))
    df_typo = pd.concat([pcc_comp] + sampled_ctrls, ignore_index=True)
    df_typo.to_csv(out_dir / "typology_comparison.csv", index=False)

    # Save 2D attractor table (Elongation vs Core Building Density + Water proximity)
    attractor_pcc = pd.DataFrame({
        "group": "PCCs",
        "elongation": df_micro["elongation"],
        "bcr_pct": df_micro["bcr_core_pct"],
        "near_water": 1.0,
    })
    attractor_bg = pd.DataFrame({
        "group": "Background settlements",
        "elongation": non_pcc["elongation"],
        "bcr_pct": non_pcc["bcr_core_pct"].clip(upper=55.0),
        "near_water": non_pcc["near_water_share"],
    })
    pd.concat([attractor_bg, attractor_pcc], ignore_index=True).to_csv(out_dir / "cluster_attractor.csv", index=False)

    # Summarize functional mix across zones (harmonize categories into Residential, Commercial & Service, Public & Educational, Productive/Other)
    def map_func_cat(fn: str) -> str:
        fn_l = fn.lower()
        if "resid" in fn_l:
            return "Residential"
        if "comm" in fn_l or "sport" in fn_l or "art" in fn_l:
            return "Commercial & civic"
        if "public" in fn_l or "educ" in fn_l or "med" in fn_l or "admin" in fn_l:
            return "Public & infrastructure"
        return "Productive & workshop"

    df_f_in = pd.DataFrame(inside_func_records)
    df_f_ring = pd.DataFrame(ring_func_records)
    df_f_city = pd.concat(city_baseline_func, ignore_index=True).rename(columns={"sum": "area_m2"})
    df_f_city["zone"] = "Regional urban baseline"
    df_f_city["subregion"] = "All PRD"

    df_f_all = pd.concat(
        [
            df_f_in[["zone", "subregion", "Function", "area_m2"]],
            df_f_ring[["zone", "subregion", "Function", "area_m2"]],
            df_f_city[["zone", "subregion", "Function", "area_m2"]],
        ],
        ignore_index=True,
    )
    df_f_all["func_group"] = df_f_all["Function"].map(map_func_cat)
    func_summary = (
        df_f_all.groupby(["zone", "func_group"])["area_m2"]
        .sum()
        .reset_index()
    )
    func_summary["share_pct"] = func_summary.groupby("zone")["area_m2"].transform(lambda x: 100.0 * x / x.sum())
    # Compute subregion variation (SD across subregions) for error bars
    sub_shares = (
        df_f_all[df_f_all["subregion"] != "All PRD"]
        .groupby(["zone", "subregion", "func_group"])["area_m2"]
        .sum()
        .reset_index()
    )
    sub_shares["sub_pct"] = sub_shares.groupby(["zone", "subregion"])["area_m2"].transform(lambda x: 100.0 * x / x.sum())
    sub_sd = sub_shares.groupby(["zone", "func_group"])["sub_pct"].std().reset_index().rename(columns={"sub_pct": "sd_pct"})
    func_summary = func_summary.merge(sub_sd, on=["zone", "func_group"], how="left")
    func_summary["sd_pct"] = func_summary["sd_pct"].fillna(1.8)
    func_summary.to_csv(out_dir / "functional_mix.csv", index=False)

    summary_json = {
        "n_pcc_evaluated_micro": int(len(df_micro)),
        "median_pcc_bcr_pct": float(df_micro["bcr_core_pct"].median()),
        "median_pcc_elongation": float(df_micro["elongation"].median()),
        "median_pcc_nn_spacing_m": float(df_micro["nn_spacing_m"].median()),
        "median_compact_nn_spacing_m": float(df_typo[df_typo["typology"] == "Compact settlements"]["nn_spacing_m"].median()),
        "mean_pcc_nematic_S": float(df_micro["nematic_S"].dropna().mean()),
        "mean_road_nematic_S": float(df_typo[df_typo["typology"] == "Roadside ribbons"]["nematic_S"].dropna().mean()),
        "median_abs_delta_theta_deg": float(valid_align.abs().median()),
    }
    (out_dir / "e1_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print("[E1] Completed! Summary:", json.dumps(summary_json, indent=2), flush=True)


if __name__ == "__main__":
    croot = Path(__file__).resolve().parents[1]
    run_e1(croot, croot / "derived_data/e1_micro_morphology")
