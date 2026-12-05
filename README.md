# Polder-Canal Corridors

Code, derived datasets, and interactive visualization platform for:

> Hydro-agricultural constraints reshape urban spatial evolution into high-density polder-canal corridors

## Repository Contents

- `code/` — Analysis, numerical simulation, and figure scripts:
  - `run_e1_micro_morphology.py`: Building-scale transverse density profiles, nematic alignment ($S$), inter-building edge clearance ($d_{\text{nn}}$), and functional shares.
  - `run_e2_spacetime_orthog.py`: Multi-source built-up consolidation (1985–2022), orthogonal canal coordinates $(s_\parallel, d_\perp)$, and 1D longitudinal percolation.
  - `run_e3_e4_physics_closure.py`: Spatially heterogeneous bistable reaction–diffusion PDE solver (2,304 parameter grid runs and terrain counterfactuals) and empirical axial gap-closure fitting.
  - `draw_fig1_fig2.py`, `draw_fig3_fig4.py`, `draw_fig5_fig6.py`, `build_pcc_figures.py`, `style_pcc.py`: Figure rendering scripts using tables in `derived_data/`.
  - `export_web_assets.py`: Script for generating static datasets for the interactive web interface.
- `derived_data/` — Delimited corridor inventory (`pcc_corridors_501.geojson`: 447 single-spine main corridors and 54 branching corridors compiled from Delta-wide optical imagery by 10 trained annotators) and summary experiment tables (`e1_micro_morphology/`, `e2_spacetime_orthog/`, `e3_e4_physics/`).
- `index.html`, `styles.css`, `app.js`, `assets/`, `data/` — Static web files for the interactive 3D corridor viewer and real-time WebGL bistable reaction–diffusion solver.

## Usage

```bash
pip install -r requirements.txt
python code/run_e3_e4_physics_closure.py
```

To run the interactive web application locally:

```bash
python -m http.server 8766 --bind 127.0.0.1
```

Open `http://127.0.0.1:8766/` in a WebGL-enabled browser.

## External Data Sources

- **SinoBF-1** (building footprints and functions): `10.5281/zenodo.17844789`
- **WSF Evolution** (1985–2015, 30 m annual settlement): `10.1038/s41597-020-00580-5`
- **GLC_FCS30D** (1985–2022, 30 m land-cover dynamics): `10.5194/essd-16-1353-2024`
- **CLCD** (1985–2022, 30 m annual land cover): `10.5194/essd-13-3907-2021`
- **WorldPop** (2000–2020, 100 m population grids) and 1:50,000 hydrography vectors.
