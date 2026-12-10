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

## Pipeline Roadmap

1. **01 — Data Ingestion & EDA**: Pull NYC DOT closures and `gtfsrt.io` bus pings, audit weak-label noise, verify alignment on a Folium map, and write typed Parquet checkpoints + manifest.
2. **02 — Road Graph & Track Snapping**: Fetch OSM street graph, project to meters (`EPSG:32618`), snap GPS pings to road edges with distance and heading gates.
3. **03 — Weak-Label Alignment & Hourly Feature Store**: Match DOT permits to observable bus-corridor OSM edges and materialize dense `(edge_id, hour)` panels with volume ratios, sample-rate intervals, snap deviation, and upstream inflow detour signals.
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
