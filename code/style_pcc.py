#!/usr/bin/env python3
"""Shared plotting helpers and 3D axonometric projection utilities.

English figure typography, panel label alignment, and 3D building prism helpers.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
import numpy as np
from PIL import Image

# Diverging slate-coral palette
PALETTE = {
    "blue_deep": "#5B89A6",     # Canal water, primary cold series
    "blue_light": "#9DC0D6",    # Secondary channels, buffer rings
    "ice": "#E6F1F5",           # Shallow water / soft cool fill
    "peach_deep": "#D17A78",    # Rich coral-peach for high-density PCCs & zipping
    "peach_light": "#EBC6C2",   # Warm transition halo / infill
    "sage": "#9BB89D",          # Polder / dike-pond matrix
    "urban_gray": "#CBD2D9",    # Regional metropolitan built-up fabric (PRD cores)
    # Crisp darker strokes & typography
    "blue_stroke": "#2E526B",
    "peach_stroke": "#944342",
    "sage_stroke": "#567558",
    "ink": "#1D2935",
    "muted": "#5A6978",
    "grid": "#E5EBF0",
    "paper": "#FFFFFF",
}

CMAP_DIVERGING_SLATE = LinearSegmentedColormap.from_list(
    "diverging_slate",
    ["#355C7D", "#6C93B0", "#AAC8DA", "#F2F6F8", "#EBCBC6", "#D68987", "#9E4746"],
    N=256,
)

CMAP_MORPH_PHASE = LinearSegmentedColormap.from_list(
    "morph_phase",
    ["#3D6482", "#6C93B0", "#AAC8DA", "#E6F1F5", "#B8CEB9", "#EBC6C2", "#CF7876"],
    N=256,
)

CMAP_DENSITY_WARM = LinearSegmentedColormap.from_list(
    "density_warm",
    ["#FFFFFF", "#EBF3F7", "#B3CFE0", "#EBC8C3", "#D48280", "#964240"],
    N=256,
)


def configure_matplotlib() -> None:
    """Apply standard publication matplotlib rcParams."""
    mpl.rcParams.update({
        "figure.facecolor": PALETTE["paper"],
        "axes.facecolor": PALETTE["paper"],
        "savefig.facecolor": PALETTE["paper"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.3,
        "legend.frameon": False,
        "axes.edgecolor": PALETTE["ink"],
        "axes.linewidth": 0.62,
        "xtick.major.width": 0.58,
        "ytick.major.width": 0.58,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def style_map_axis(ax: plt.Axes, border: bool = True) -> None:
    """Format an axis for spatial maps with optional crisp hairline frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(border)
        if border:
            spine.set_edgecolor("#C4CFD9")
            spine.set_linewidth(0.55)


def panel_label(
    ax: plt.Axes,
    letter: str,
    *,
    x: float = -0.08,
    y: float = 1.03,
) -> None:
    """Place a standalone bold lowercase panel letter."""
    if len(letter) != 1 or not ("a" <= letter <= "z"):
        raise ValueError(f"Expected a lowercase panel letter, got {letter!r}")
    text_fn = getattr(ax, "text2D", ax.text)
    lbl = text_fn(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink"],
        clip_on=False,
    )
    lbl.set_gid(f"panel-label-{letter}")


def fig_label_mm(
    fig: plt.Figure,
    x_mm: float,
    y_mm: float,
    w_mm: float,
    h_mm: float,
    letter: str,
) -> None:
    """Place a standalone bold lowercase panel letter at exact millimeter coordinates on the figure."""
    if len(letter) != 1 or not ("a" <= letter <= "z"):
        raise ValueError(f"Expected a lowercase panel letter, got {letter!r}")
    lbl = fig.text(
        x_mm / w_mm,
        y_mm / h_mm,
        letter,
        fontsize=9.5,
        fontweight="bold",
        va="top",
        ha="left",
        color=PALETTE["ink"],
    )
    lbl.set_gid(f"panel-label-{letter}")


def add_scale_bar(
    ax: plt.Axes,
    length_m: float,
    label: str,
    loc: tuple[float, float] = (0.05, 0.06),
    color: str = "white",
    backdrop: bool = True,
) -> None:
    """Draw a clean metric scale bar on a projected map axis."""
    assert label.isascii(), "Scale bar label must be ASCII English"
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    w, h = x1 - x0, y1 - y0
    bx = x0 + loc[0] * w
    by = y0 + loc[1] * h
    if backdrop:
        pad_x, pad_y = 0.022 * w, 0.030 * h
        rect = plt.Rectangle(
            (bx - pad_x, by - pad_y * 0.65),
            length_m + 2 * pad_x,
            pad_y * 2.45,
            facecolor=(0.08, 0.12, 0.17, 0.56) if color == "white" else (1, 1, 1, 0.84),
            edgecolor="none",
            zorder=18,
        )
        ax.add_patch(rect)
    ax.plot([bx, bx + length_m], [by, by], color=color, lw=1.8, solid_capstyle="butt", zorder=19)
    ax.text(
        bx + length_m / 2.0,
        by + 0.015 * h,
        label,
        color=color,
        fontsize=6.3,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=19,
    )


def project_oblique_xy(
    x: np.ndarray | float,
    y: np.ndarray | float,
    z: np.ndarray | float = 0.0,
    shear: float = 0.34,
    yscale: float = 0.54,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Cabinet/axonometric oblique projection mapping (x, y, z) -> (X_screen, Y_screen)."""
    xs = x + shear * y
    ys = yscale * y + z
    return xs, ys


def warp_ground_image_oblique(
    rgb: np.ndarray,
    extent: tuple[float, float, float, float],
    shear: float = 0.34,
    yscale: float = 0.54,
    out_w: int = 2200,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Warp a ground-plane RGB array (H, W, 3) onto exact oblique screen coordinates."""
    xmin, xmax, ymin, ymax = extent
    corners_x = np.array([xmin, xmax, xmin, xmax], dtype=float)
    corners_y = np.array([ymin, ymin, ymax, ymax], dtype=float)
    sx, sy = project_oblique_xy(corners_x, corners_y, 0.0, shear=shear, yscale=yscale)
    sxmin, sxmax = float(sx.min()), float(sx.max())
    symin, symax = float(sy.min()), float(sy.max())

    out_h = max(120, int(round(out_w * (symax - symin) / max(sxmax - sxmin, 1e-6))))
    gy, gx = np.mgrid[0:out_h, 0:out_w]
    X = sxmin + (gx + 0.5) / out_w * (sxmax - sxmin)
    Y = symax - (gy + 0.5) / out_h * (symax - symin)

    # Inverse oblique map at z = 0: y = Y / yscale, x = X - shear * y
    y_orig = Y / yscale
    x_orig = X - shear * y_orig

    H, W, _ = rgb.shape
    u = (x_orig - xmin) / (xmax - xmin) * (W - 1)
    v = (ymax - y_orig) / (ymax - ymin) * (H - 1)
    valid = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)

    out = np.empty((out_h, out_w, 4), dtype=np.uint8)
    out[..., 0] = bg_rgb[0]
    out[..., 1] = bg_rgb[1]
    out[..., 2] = bg_rgb[2]
    out[..., 3] = 0

    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    out[valid, :3] = rgb[vi[valid], ui[valid]]
    out[valid, 3] = 255
    return out, (sxmin, sxmax, symin, symax)


def draw_extruded_prisms(
    ax: plt.Axes,
    polys_with_props: list[tuple],
    *,
    shear: float = 0.34,
    yscale: float = 0.54,
    alpha_roof: float = 0.74,
    alpha_wall: float = 0.78,
    edge_lw: float = 0.22,
    zorder_base: float = 5.0,
) -> None:
    """Render depth-sorted translucent 3D building prisms with sunlit/shaded facades.

    Each item in `polys_with_props` is `(shapely_polygon, height_m, hex_color)`.
    """
    # Depth sort from back (largest y centroid) to front (smallest y centroid)
    items = []
    for poly, h_m, c_hex in polys_with_props:
        if poly is None or poly.is_empty:
            continue
        geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        for g in geoms:
            if g.is_empty or g.area < 4.0:
                continue
            items.append((float(g.centroid.y), float(g.centroid.x), g, float(h_m), c_hex))
    items.sort(key=lambda t: (-t[0], t[1]))

    wall_quads = []
    wall_colors = []
    wall_edges = []
    shadow_polys = []

    for _, _, g, h_m, c_hex in items:
        base_rgb = np.array(to_rgb(c_hex), dtype=float)
        roof_col = np.clip(base_rgb * 1.09 + 0.04, 0.0, 1.0)
        sun_col = np.clip(base_rgb * 0.90, 0.0, 1.0)
        shade_col = np.clip(base_rgb * 0.66, 0.0, 1.0)
        stroke_col = np.clip(base_rgb * 0.42, 0.0, 1.0)

        coords = np.asarray(g.exterior.coords, dtype=float)
        if len(coords) < 4:
            continue
        # Ensure counter-clockwise exterior orientation so outward normals point cleanly
        signed_area = 0.5 * np.sum(coords[:-1, 0] * coords[1:, 1] - coords[1:, 0] * coords[:-1, 1])
        if signed_area < 0:
            coords = coords[::-1]

        x0, y0 = coords[:, 0], coords[:, 1]
        xb, yb = project_oblique_xy(x0, y0, 0.0, shear=shear, yscale=yscale)
        xt, yt = project_oblique_xy(x0, y0, h_m, shear=shear, yscale=yscale)
        xs_sh, ys_sh = project_oblique_xy(x0 + h_m * 0.35, y0 - h_m * 0.28, 0.0, shear=shear, yscale=yscale)
        shadow_polys.append(np.column_stack([xs_sh, ys_sh]))

        # Visible front/side walls (outward normal pointing toward viewer: ny_normal < 0.25)
        for i in range(len(coords) - 1):
            dx = coords[i + 1, 0] - coords[i, 0]
            dy = coords[i + 1, 1] - coords[i, 1]
            seg_len = float(np.hypot(dx, dy))
            if seg_len < 0.2:
                continue
            # Outward normal for CCW polygon is (dy, -dx)
            nx_n, ny_n = dy / seg_len, -dx / seg_len
            # Viewer looks from -y (front) and slightly +x; visible faces have ny_n < 0.18
            if ny_n < 0.22:
                quad = np.array([
                    [xb[i], yb[i]],
                    [xb[i + 1], yb[i + 1]],
                    [xt[i + 1], yt[i + 1]],
                    [xt[i], yt[i]],
                ])
                # Sun from SW (-x, -y): sunlit if nx_n < 0.15 and ny_n < 0
                w_rgb = sun_col if (nx_n * -0.55 + ny_n * -0.83) > 0.15 else shade_col
                wall_quads.append(quad)
                wall_colors.append((*w_rgb, alpha_wall))
                wall_edges.append((*stroke_col, 0.35))

        # Add roof immediately after its own walls to preserve back-to-front occlusion!
        roof_poly = np.column_stack([xt, yt])
        wall_quads.append(roof_poly)
        wall_colors.append((*roof_col, alpha_roof))
        wall_edges.append((*stroke_col, 0.72))

    if shadow_polys:
        sh_coll = PolyCollection(
            shadow_polys, facecolors=[(0.06, 0.09, 0.14, 0.16)], edgecolors="none", zorder=zorder_base - 0.2
        )
        ax.add_collection(sh_coll)
    if wall_quads:
        pr_coll = PolyCollection(
            wall_quads, facecolors=wall_colors, edgecolors=wall_edges, linewidths=edge_lw, zorder=zorder_base
        )
        ax.add_collection(pr_coll)


def assert_all_english(fig: plt.Figure) -> None:
    """Verify every text artist in the figure contains zero CJK characters."""
    for txt in fig.findobj(mpl.text.Text):
        s = txt.get_text()
        if any("\u4e00" <= ch <= "\u9fff" for ch in s):
            raise ValueError(f"Chinese characters detected in figure text: {s!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_publication_png(fig: plt.Figure, out_path: Path, dpi: int = 400) -> dict:
    """Verify English-only text and export crisp 400-dpi PNG."""
    assert_all_english(fig)
    panel_ids = sorted(
        txt.get_gid().replace("panel-label-", "")
        for txt in fig.findobj(mpl.text.Text)
        if txt.get_gid() and txt.get_gid().startswith("panel-label-")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["paper"], bbox_inches=None)
    plt.close(fig)
    with Image.open(out_path) as im:
        w_px, h_px = im.size
    return {
        "path": str(out_path),
        "width_px": w_px,
        "height_px": h_px,
        "dpi": dpi,
        "sha256": sha256_file(out_path),
        "panel_ids": panel_ids,
    }
