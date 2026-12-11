# NYC Road Closure Detection

Geospatial machine learning pipeline to detect active road closures in New York City from transit GPS telemetry and municipal permit feeds.

## Data Sources

* **Street Closures (Weak Labels):** NYC DOT *Street Closures due to Construction Activities by Block* (Socrata dataset [`i6b5-j7bu`](https://data.cityofnewyork.us/d/i6b5-j7bu)) — `MultiLineString` geometries with permitted start/end dates.
* **Bus GPS Telemetry:** MTA Bus GTFS-RT `vehicle_positions` daily Parquet archives from [`gtfsrt.io`](https://gtfsrt.io) (`gs://parquet.gtfsrt.io`).
* **Road Network:** OpenStreetMap driveable street graph (`osmnx` v2), projected to `EPSG:32618` (UTM Zone 18N, meters) for distance calculations and HMM track snapping.

## Repository Structure

```text
nyc-road-closure-detection/
├── notebooks/
│   ├── 01_data_ingestion_and_eda.ipynb              # NYC DOT closures + MTA bus tracks ingestion, active-day audit & map
│   ├── 02_road_graph_and_track_snapping.ipynb       # OSM street graph, EPSG:32618 projection & HMM Viterbi snapping
│   ├── 03_labels_and_feature_engineering.ipynb      # Observable corridors, weak-label alignment & past-only hourly features
│   ├── 04_training_evaluation_and_error_map.ipynb   # Chronological & unseen-street evaluation, LightGBM, SHAP & error map
│   └── 05_scale_multi_day_pipeline.ipynb            # Standalone lightweight fast multi-day baseline (bearing-gated, no HMM)
├── scripts/
│   └── run_inference_demo.py                        # Standalone inference benchmark & graphical HTML dashboard (--demo)
├── tests/
│   └── validate_notebooks.py                        # Notebook & Python AST, style, import, and output hygiene validator
├── .gitignore
└── README.md
```

*Runtime Parquet checkpoints, trained models, and generated HTML dashboards are written to git-ignored `artifacts/` (`FULL`, `SAMPLE`, or `MULTIDAY_FAST`).*

## Pipeline Architecture & Module Diagrams

```mermaid
flowchart LR
    m01["01 Ingestion & EDA (FULL 7d / SAMPLE 1d)"] --> m02["02 OSM Graph & HMM Viterbi Snapping"]
    m02 --> m03["03 Labels & Past-Only Hourly Features"]
    m03 --> m04["04 LightGBM, SHAP & Error Map"]
    m01 -. "Optional lightweight non-HMM fast baseline" .-> m05["05 Fast Multi-Day Baseline (artifacts/MULTIDAY_FAST)"]
```

### Module 01 — Data Ingestion & EDA
```mermaid
flowchart LR
    cfg["RUN_MODE (FULL 7d Manhattan / SAMPLE 1d Midtown)"] --> dot["NYC DOT API (i6b5-j7bu GeoJSON)"]
    cfg --> gtfs["gtfsrt.io Daily Parquets (~211 MB/day)"]
    dot --> clip["Clip Area BBOX (EPSG:4326)"]
    gtfs --> duck["Atomic /tmp Cache + DuckDB Dedup Filter"]
    clip --> audit["Active-Day 15m Metric Weak-Label Audit"]
    duck --> audit
    clip --> ckpt["01_closures.parquet & 01_pings.parquet"]
    duck --> ckpt
```

### Module 02 — Road Graph & HMM Track Snapping
```mermaid
flowchart LR
    pings["01_pings.parquet"] --> dedup["Build service_date|trip_id|vehicle_id Tracks"]
    osm["OSMnx v2 Drive Graph (EPSG:4326)"] --> paths["Bearings + Bounded Dijkstra Cache"]
    paths --> proj["Metric Edges (EPSG:32618)"]
    dedup --> cand["Per-Day R-Tree Candidates (<= 40m)"]
    proj --> cand
    cand --> emit["Emission Log-Prob (Dist + Bearing)"]
    paths --> trans["Transition Log-Prob (Route vs GPS Dist)"]
    emit --> viterbi["Per-Track Viterbi Decoding"]
    trans --> viterbi
    viterbi --> out["02_osm_edges.parquet & 02_snapped_pings.parquet"]
```

### Module 03 — Weak-Label Alignment & Feature Store
```mermaid
flowchart LR
    c01["01_closures.parquet"] --> permit["15m Buffer, >=20% Overlap & Hourly Interval Join"]
    e02["02_osm_edges.parquet"] --> obs["Observable Bus Corridors (>=15 trips FULL / >=5 SAMPLE)"]
    obs --> permit
    obs --> spine["Dense Edge x Hours Spine (Zero-Ping Rows)"]
    p02["02_snapped_pings.parquet"] --> agg["Telemetry + HMM Detour Features"]
    p02 --> inflow["Upstream Intersection Inflow (Excl. Reverse Edge)"]
    spine --> base["Past-Only Expanding Same-Hour Baselines"]
    agg --> base
    inflow --> base
    permit --> base
    base --> out["03_training_panel.parquet"]
```

### Module 04 — Training, Evaluation & Error Map
```mermaid
flowchart LR
    panel["03_training_panel.parquet"] --> split["Chronological + Unseen-Street Holdout (FULL) / Edge-Grouped (SAMPLE)"]
    split --> base["Dummy -> Rule -> Logistic Regression"]
    split --> lgbm["LightGBM (Balanced + Early Stopping on PR-AUC)"]
    base --> eval["PR-AUC, ROC-AUC, Precision@20"]
    lgbm --> eval
    lgbm --> shap["SHAP Feature Attributions"]
    lgbm --> errmap["Folium Error Map (TP/FP/FN Priority)"]
```

### Module 05 — Standalone Fast Multi-Day Baseline (No HMM)
```mermaid
flowchart LR
    days["7-14 Daily gtfsrt.io Parquets"] --> batch["Per-Day DuckDB Filter & Bearing-Gated Snap"]
    batch --> rolling["Past-Only Expanding Same-Hour Baselines"]
    dot["Multi-Day NYC DOT Closures"] --> join["15m Buffer & >=20% Overlap Alignment"]
    rolling --> join
    join --> chrono["Chronological Train / Val / Test Split"]
    chrono --> lgbm["Fast Multi-Day LightGBM -> artifacts/MULTIDAY_FAST/"]
```

## Pipeline Roadmap

1. **01 — Data Ingestion & EDA**: Pull NYC DOT closures and `gtfsrt.io` bus pings (`FULL` defaults to 7-day Manhattan; `SAMPLE` runs 1-day Midtown), run an active-day weak-label audit, verify alignment on a Folium map, and write typed Parquet checkpoints + manifest.
2. **02 — Road Graph & HMM Track Snapping**: Fetch the OSM directed street graph (`osmnx` v2), precompute a bounded Dijkstra distance cache, and run Newson-Krumm HMM + Viterbi map-matching per bus track with monotonic emission/transition log-probabilities.
3. **03 — Weak-Label Alignment & Hourly Feature Store**: Match DOT permits (`>=20%` metric overlap + hourly interval intersection) to observable bus-corridor OSM edges (`>=15` trips in multi-day `FULL` mode, `>=5` in `SAMPLE`), materialize dense `(edge_id, hour_utc)` panels, and compute strictly past-only same-hour baselines, sample-rate intervals, snap deviation, HMM detour scores, and upstream inflow signals.
4. **04 — Training, Evaluation & Error Map**: Filter cold-start rows and evaluate both **Strict Chronological** (same-network monitoring) and **Unseen-Street Chronological** holdouts in `FULL` mode (`StratifiedGroupKFold` by `edge_id` in `SAMPLE`), benchmarking Dummy / Rule / Logistic Regression / `LightGBM`, SHAP attributions, and an interactive Folium TP/FP/FN error map.
5. **05 — Standalone Fast Multi-Day Baseline**: Self-contained lightweight multi-day benchmark using bearing-gated nearest-edge snapping (without HMM overhead) and writing to `artifacts/MULTIDAY_FAST/` so it never collides with `artifacts/FULL/`.

## Quickstart: Standalone Inference Demo

Run the standalone inference & graphical dashboard script locally with **zero external dependencies** (pure Python stdlib fallback):

```bash
python3 scripts/run_inference_demo.py --demo
```

This prints the Top-10 highest-risk Manhattan closure alerts, model progression benchmarks (computed PR-AUC, Mann-Whitney ROC-AUC, tie-aware Precision@20, and F1), and CPU footprint/latency/cost sizing, and generates an interactive SVG dashboard at `artifacts/demo_results_dashboard.html`.

When trained Stage 04 artifacts (`04_lgbm_model.txt`, `04_test_predictions.parquet`, `04_metrics.json`) are present under `artifacts/FULL/` or `artifacts/SAMPLE/`, run without `--demo` to benchmark live model outputs automatically:

```bash
python3 scripts/run_inference_demo.py --mode AUTO
```

## Running on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) → **GitHub** tab → enter `japb1998/nyc-road-closure-detection` and open `notebooks/01_data_ingestion_and_eda.ipynb`.
2. Choose `RUN_MODE` in the inline configuration form (`FULL` defaults to 7-day Manhattan; switch to `SAMPLE` for a fast 1-day Midtown run). `USE_GOOGLE_DRIVE` defaults to `True` so stage Parquet checkpoints (`artifacts/`) persist across Colab VM resets.
3. Run Notebooks `01` through `04` in order (or run `05` standalone for a fast non-HMM multi-day baseline).

## Validation

Validates all notebooks (`notebooks/*.ipynb`) and Python modules (`scripts/*.py`, `tests/*.py`) for JSON/nbformat validity, AST syntax, zero embedded outputs, zero single-character variable names, and zero unused top-level imports, then verifies the standalone inference demo:

```bash
python3 tests/validate_notebooks.py
python3 scripts/run_inference_demo.py --demo
```
