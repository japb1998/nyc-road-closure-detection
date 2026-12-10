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
│   ├── 01_data_ingestion_and_eda.ipynb        # NYC DOT closures + MTA bus tracks ingestion, audit & map
│   └── 02_road_graph_and_track_snapping.ipynb # OSM street graph, EPSG:32618 projection & track snapping
├── tests/
│   └── validate_notebooks.py                  # Notebook JSON & Python syntax validation
├── fixtures/                                  # Compact (<1 MB) sample Parquets for quick offline testing
├── artifacts/                                 # Git-ignored stage checkpoints (SAMPLE / FULL)
└── README.md
```

## Pipeline Roadmap

1. **01 — Data Ingestion & EDA** *(complete)*: Pull NYC DOT closures and `gtfsrt.io` bus pings, audit weak-label noise, verify alignment on a Folium map, and write typed Parquet checkpoints + manifest.
2. **02 — Road Graph & Track Snapping** *(complete)*: Fetch OSM street graph, project to meters (`EPSG:32618`), snap GPS pings to road edges with distance and heading gates.
3. **03 — Weak-Label Alignment & Observability**: Match DOT permits to OSM edges and define the observable bus-corridor road set.
4. **04 — Hourly Segment Feature Store**: Materialize dense `(edge_id, hour)` panels with volume ratios, sample-rate gaps, snap deviation, speed stats, and neighbor-edge detour signals.
5. **05 — Leakage-Free Splits & Baselines**: Chronological + spatial-block splits, PR-AUC / Precision@K evaluation, rule and Logistic Regression baselines.
6. **06 — LightGBM Modeling & Error Analysis**: Train imbalanced `LightGBM`, inspect SHAP attributions, plot TP/FP/FN on Folium, and iterate features.
7. **07 — Full Manhattan Scale-Up (14 Days)**: Extract reusable `src/` modules, scale `RUN_MODE = "FULL"`, and run walk-forward evaluation.

## Running on Google Colab Web

1. Open [Google Colab](https://colab.research.google.com/) → **GitHub** tab → check **Include private repos** → select this repository and open `notebooks/01_data_ingestion_and_eda.ipynb`.
2. Set `USE_GOOGLE_DRIVE = True` in the configuration cell to persist stage Parquet checkpoints (`artifacts/`) across Colab VM resets.
3. Use **File → Save a copy in GitHub** to commit notebook updates back to this repository.

## Validation

```bash
python3 tests/validate_notebooks.py
```
