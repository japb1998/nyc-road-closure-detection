# NYC Road Closure Detection

Geospatial machine learning pipeline to detect active road closures in New York City from transit GPS telemetry and municipal permit feeds.

## Data Sources

* **Street Closures (Weak Labels):** NYC DOT *Street Closures due to Construction Activities by Block* (Socrata dataset [`i6b5-j7bu`](https://data.cityofnewyork.us/d/i6b5-j7bu)) — `MultiLineString` geometries with permitted start/end dates.
* **Bus GPS Telemetry:** MTA Bus GTFS-RT `vehicle_positions` daily Parquet archives from [`gtfsrt.io`](https://gtfsrt.io) (`gs://parquet.gtfsrt.io`).
* **Road Network:** OpenStreetMap driveable street graph (`osmnx`), projected to `EPSG:32618` (UTM Zone 18N, meters) for distance calculations and track snapping.

## Repository Structure

```text
nyc-road-closure-detection/
├── notebooks/
│   ├── 01_data_ingestion_and_eda.ipynb              # NYC DOT closures + MTA bus tracks ingestion, audit & map
│   ├── 02_road_graph_and_track_snapping.ipynb       # OSM street graph, EPSG:32618 projection & track snapping
│   ├── 03_labels_and_feature_engineering.ipynb      # Observable corridors, weak-label alignment & hourly features
│   ├── 04_training_evaluation_and_error_map.ipynb   # Edge-grouped splits, baselines -> LightGBM, SHAP & error map
│   └── 05_scale_multi_day_pipeline.ipynb            # Multi-day (7–14d) rolling baselines & chronological evaluation
├── tests/
│   └── validate_notebooks.py                        # Notebook JSON & Python syntax validation
├── fixtures/                                        # Compact (<1 MB) sample Parquets for quick offline testing
├── artifacts/                                       # Git-ignored stage checkpoints (SAMPLE / FULL)
└── README.md
```

## Pipeline Architecture & Module Diagrams

```mermaid
flowchart LR
    m01["01 Ingestion & EDA"] --> m02["02 OSM Graph & HMM Snapping"]
    m02 --> m03["03 Labels & Hourly Features"]
    m03 --> m04["04 LightGBM, SHAP & Error Map"]
    m04 -. "Scale to 7-14d / Full Manhattan" .-> m05["05 Multi-Day Chronological Pipeline"]
```

### Module 01 — Data Ingestion & EDA
```mermaid
flowchart LR
    dot["NYC DOT API (i6b5-j7bu GeoJSON)"] --> clip["Clip Midtown BBOX (EPSG:4326)"]
    gtfs["gtfsrt.io Parquet (~211 MB/day)"] --> duck["Local /tmp Cache + DuckDB Filter"]
    clip --> audit["15m Metric Weak-Label Audit"]
    duck --> audit
    clip --> ckpt["01_closures.parquet & 01_pings.parquet"]
    duck --> ckpt
```

### Module 02 — Road Graph & HMM Track Snapping
```mermaid
flowchart LR
    pings["01_pings.parquet"] --> dedup["Dedup Polls & Build track_id Sequences"]
    osm["OSMnx Drive Graph (EPSG:4326)"] --> paths["Bearings + All-Pairs Shortest Paths"]
    paths --> proj["Metric Edges (EPSG:32618)"]
    dedup --> cand["R-Tree Candidates (<= 40m)"]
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
    c01["01_closures.parquet"] --> permit["15m Buffer & >=20% Overlap Match"]
    e02["02_osm_edges.parquet"] --> obs["Observable Bus Corridors (>=5 trips)"]
    obs --> permit
    obs --> spine["Dense Edge x 24h Panel (Zero-Ping Rows)"]
    p02["02_snapped_pings.parquet"] --> agg["Telemetry + HMM Detour Features"]
    p02 --> inflow["Upstream Intersection Inflow"]
    spine --> out["03_training_panel.parquet"]
    agg --> out
    inflow --> out
    permit --> out
```

### Module 04 — Training, Evaluation & Error Map
```mermaid
flowchart LR
    panel["03_training_panel.parquet"] --> split["Edge-Grouped Split (Zero Street Leakage)"]
    split --> base["Dummy -> Rule -> Logistic Regression"]
    split --> lgbm["LightGBM (Balanced + Early Stopping)"]
    base --> eval["PR-AUC, ROC-AUC, Precision@20"]
    lgbm --> eval
    lgbm --> shap["SHAP Feature Attributions"]
    lgbm --> errmap["Folium Error Map (TP/FP/FN)"]
```

### Module 05 — Multi-Day Scale-Up
```mermaid
flowchart LR
    days["7-14 Daily gtfsrt.io Parquets"] --> batch["Per-Day DuckDB Filter & OSM Snap"]
    batch --> rolling["Past-Only Expanding Same-Hour Baselines"]
    dot["Multi-Day NYC DOT Closures"] --> join["Hourly Weak-Label Alignment"]
    rolling --> join
    join --> chrono["Chronological Split (Past -> Future Days)"]
    chrono --> lgbm["Multi-Day LightGBM Evaluation"]
```

## Pipeline Roadmap

1. **01 — Data Ingestion & EDA**: Pull NYC DOT closures and `gtfsrt.io` bus pings, audit weak-label noise, verify alignment on a Folium map, and write typed Parquet checkpoints + manifest.
2. **02 — Road Graph & HMM Track Snapping**: Fetch OSM directed street graph, precompute bounded shortest paths, and run Newson-Krumm HMM + Viterbi map-matching per bus track with emission/transition log-probabilities.
3. **03 — Weak-Label Alignment & Hourly Feature Store**: Match DOT permits to observable bus-corridor OSM edges and materialize dense `(edge_id, hour)` panels with volume ratios, sample-rate intervals, snap deviation, HMM transition/detour scores, and upstream inflow signals.
4. **04 — Training, Evaluation & Error Map**: Edge-grouped leakage-free splits, Dummy / Rule / Logistic Regression / `LightGBM` benchmarks, PR-AUC & Precision@20 curves, SHAP attributions, and an interactive Folium TP/FP/FN error map.
5. **05 — Multi-Day Scale-Up**: Scale across 7–14 days (Midtown or Full Manhattan) with strictly past-only same-hour baselines and chronological forward-in-time evaluation.

## Running on Google Colab Web

1. Open [Google Colab](https://colab.research.google.com/) → **GitHub** tab → check **Include private repos** → select this repository and open `notebooks/01_data_ingestion_and_eda.ipynb`.
2. Set `USE_GOOGLE_DRIVE = True` in the configuration cell to persist stage Parquet checkpoints (`artifacts/`) across Colab VM resets.
3. Use **File → Save a copy in GitHub** to commit notebook updates back to this repository.

## Validation

```bash
python3 tests/validate_notebooks.py
```
