#!/usr/bin/env python3
"""Render all six 400-dpi main figures for Polder-Canal Corridors (PCCs).

Outputs six PNG figures in `figures/` and updates `manifest.json`.

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image

from draw_fig1_fig2 import CHINA_APPROVAL, CHINA_SOURCE, draw_figure1, draw_figure2
from draw_fig3_fig4 import draw_figure3, draw_figure4
from draw_fig5_fig6 import draw_figure5, draw_figure6
from style_pcc import sha256_file

FIGURE_FILENAMES = {
    1: ("Fig1_old.png", "Fig1_PCC_discovery_and_anatomy.png"),
    2: ("Fig2_observed_corridor_emergence.png", "Fig2_PCC_micro_morphology.png"),
    3: ("Fig3_emergence_across_corridors.png", "Fig3_PCC_multidecadal_evolution.png"),
    4: ("Fig4_emergence_through_connection.png", "Fig4_PCC_orthogonal_assembly.png"),
    5: ("Fig5_spatial_conditions_and_growth.png", "Fig5_PCC_physical_morphogenesis.png"),
    6: ("Fig6_geometry_controlled_propagation.png", "Fig6_PCC_empirical_phase_closure.png"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure1-only", action="store_true",
                        help="Keep figures 2-6 unchanged and verify their existing hashes.")
    args = parser.parse_args()
    city_root = Path(__file__).resolve().parents[1]
    out_dir = city_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Render all 6 figures
    funcs = {
        1: draw_figure1,
        2: draw_figure2,
        3: draw_figure3,
        4: draw_figure4,
        5: draw_figure5,
        6: draw_figure6,
    }

    records = []
    existing = {}
    if args.figure1_only:
        existing = {r["figure"]: r for r in json.loads(
            (out_dir / "manifest.json").read_text(encoding="utf-8"))["figures"]}
    counts = {1: 3, 2: 4, 3: 4, 4: 4, 5: 7, 6: 6}
    with TemporaryDirectory(prefix=".pcc-render-", dir=out_dir.parent) as tmp:
        staged = Path(tmp)
        for num, (_, name) in FIGURE_FILENAMES.items():
            if args.figure1_only and num != 1:
                if existing[num]["filename"] != name or sha256_file(out_dir / name) != existing[num]["sha256"]:
                    raise ValueError(f"Cannot reuse figure with mismatched identity: {name}")
                records.append(existing[num])
                continue
            print(f"[Build] Rendering Figure {num} -> {name} ...", flush=True)
            rec = funcs[num](city_root, staged, dpi=400)
            output = Path(rec["path"])
            if output != staged / name:
                output = output.replace(staged / name)
            with Image.open(output) as im:
                w_px, h_px = im.size
                if im.format != "PNG" or abs(im.info["dpi"][0] - 400) > .1:
                    raise ValueError(f"Unexpected PNG resolution: {name}")
            if len(rec["panel_ids"]) != counts[num]:
                raise ValueError(f"Unexpected panel count: {name}")
            records.append({
                "figure": num, "filename": name, "width_px": w_px, "height_px": h_px,
                "dpi": 400, "sha256": sha256_file(output), "panels": rec["panel_ids"],
            })
            print(f"  -> OK: {name} ({w_px}x{h_px} px)", flush=True)

        manifest = {
            "project": "Polder-Canal Corridors (PCCs)",
            "style": "400 dpi PNG; lowercase panel labels",
            "fig1_official_locator": {
                "source": CHINA_SOURCE, "approval": CHINA_APPROVAL,
                "sha256": sha256_file(city_root / CHINA_SOURCE),
            },
            "figures": records,
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for num, (old, new) in FIGURE_FILENAMES.items():
            if args.figure1_only and num != 1:
                continue
            (staged / new).replace(out_dir / new)
            (out_dir / old).unlink(missing_ok=True)
        (staged / "manifest.json").replace(out_dir / "manifest.json")

    # Build a clean 3x2 visual overview sheet in logs/overview.png for rapid QA
    log_dir = city_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 900, 960
    sheet = Image.new("RGB", (cell_w * 3 + 80, cell_h * 2 + 80), (248, 250, 252))
    for idx, rec in enumerate(records):
        im = Image.open(out_dir / rec["filename"]).convert("RGB")
        im.thumbnail((cell_w - 30, cell_h - 30), Image.Resampling.LANCZOS)
        col = idx % 3
        row = idx // 3
        x0 = 25 + col * (cell_w + 15) + (cell_w - 30 - im.width) // 2
        y0 = 25 + row * (cell_h + 15) + (cell_h - 30 - im.height) // 2
        sheet.paste(im, (x0, y0))
    sheet.save(log_dir / "figures_overview.png", quality=95)
    print(f"[Build] Overview sheet saved to {log_dir / 'figures_overview.png'}", flush=True)


if __name__ == "__main__":
    main()
