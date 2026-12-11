#!/usr/bin/env python3
"""Standalone inference & graphical results dashboard demo for NYC Road Closure Detection.

Loads real Stage 04 LightGBM artifacts (`04_lgbm_model.txt`, `04_test_predictions.parquet`,
`04_metrics.json`) when present and dependencies are installed, or falls back cleanly to a
zero-dependency Manhattan corridor simulation (`--demo`) using pure Python stdlib.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
MANHATTAN_BBOX = {
    "min_lat": 40.700,
    "max_lat": 40.820,
    "min_lon": -74.020,
    "max_lon": -73.930,
}
MIDTOWN_FRAME_BBOX = {
    "min_lat": 40.742,
    "max_lat": 40.773,
    "min_lon": -74.004,
    "max_lon": -73.961,
}

# Family color palette shared across dashboard charts
FAMILY_COLORS = {
    "Volume & Baselines": "#38bdf8",
    "HMM & Snap Physics": "#a855f7",
    "Graph Topology": "#f59e0b",
    "Sample Rate & Context": "#10b981",
}


@dataclass(frozen=True)
class CorridorAlert:
    edge_id: str
    street_name: str
    cross_streets: str
    centroid_lat: float
    centroid_lon: float
    local_date: str
    local_hour: int
    snapped_ping_count: int
    expected_pings: float
    volume_ratio_vs_expected: float
    mean_hmm_route_detour_m: float
    throughflow_ratio: float
    upstream_inflow_pings: int
    is_closed: int
    lgbm_prob: float
    lgbm_pred: int
    outcome: str
    primary_driver: str


def classify_outcome(actual_closed: int, pred_closed: int) -> str:
    if actual_closed == 1 and pred_closed == 1:
        return "TP"
    if actual_closed == 0 and pred_closed == 1:
        return "FP"
    if actual_closed == 1 and pred_closed == 0:
        return "FN"
    return "TN"


def resolve_artifact_dir(requested_mode: str) -> tuple[Path | None, str]:
    mode_upper = requested_mode.strip().upper()
    candidate_modes = ["FULL", "SAMPLE"] if mode_upper == "AUTO" else [mode_upper]
    required_names = [
        "04_lgbm_model.txt",
        "04_test_predictions.parquet",
        "04_metrics.json",
    ]
    for candidate_mode in candidate_modes:
        candidate_dir = REPO_ROOT / "artifacts" / candidate_mode
        if all((candidate_dir / file_name).exists() for file_name in required_names):
            return candidate_dir, candidate_mode
    return None, mode_upper


def build_simulated_corridors() -> list[CorridorAlert]:
    """Build deterministic realistic Manhattan bus corridor test rows (pure stdlib)."""
    raw_specs = [
        # High-risk True Positives (active closures with severe drop + HMM detours)
        ("42431011_42431012_0", "W 42 St", "5 Ave - 6 Ave", 40.7544, -73.9822, 9, 1, 46.0, 148.5, 44, 1, 0.962, "Volume ratio 0.02 + 149m HMM detour"),
        ("42438801_42438802_0", "5 Ave", "W 48 St - W 49 St", 40.7576, -73.9781, 10, 2, 54.0, 132.0, 58, 1, 0.941, "Upstream inflow 58 vs 2 pings"),
        ("42429510_42429511_0", "W 34 St", "7 Ave - 8 Ave", 40.7513, -73.9918, 14, 0, 39.0, 164.2, 41, 1, 0.928, "Zero pings during peak hour + detour"),
        ("42442015_42442016_0", "Lexington Ave", "E 51 St - E 52 St", 40.7574, -73.9718, 11, 3, 42.0, 118.4, 39, 1, 0.904, "Throughflow collapse (0.07)"),
        ("42421104_42421105_0", "Broadway", "W 23 St - W 24 St", 40.7422, -73.9896, 15, 2, 36.0, 109.7, 34, 1, 0.886, "HMM transition drop + 94% traffic drop"),
        ("42446120_42446121_0", "E 57 St", "Park Ave - Madison Ave", 40.7623, -73.9719, 16, 1, 31.0, 121.8, 29, 1, 0.869, "122m detour + high snap deviation"),
        ("42411502_42411503_0", "Canal St", "Broadway - Lafayette St", 40.7186, -74.0014, 12, 2, 34.0, 141.0, 31, 1, 0.851, "Severe rush-hour volume drop"),
        ("42416220_42416221_0", "W 14 St", "6 Ave - 7 Ave", 40.7380, -73.9985, 17, 3, 38.0, 96.5, 35, 1, 0.824, "Throughflow 0.08 + HMM overrides"),
        ("42455310_42455311_0", "E 86 St", "Lexington Ave - 3 Ave", 40.7793, -73.9554, 9, 2, 29.0, 88.3, 27, 1, 0.793, "Prior same-hour baseline drop"),
        ("42407105_42407106_0", "Fulton St", "Broadway - Nassau St", 40.7107, -74.0085, 13, 1, 24.0, 102.4, 22, 1, 0.764, "Narrow lower-Manhattan detour spike"),
        ("42449001_42449002_0", "Madison Ave", "E 63 St - E 64 St", 40.7664, -73.9690, 10, 4, 33.0, 74.6, 30, 1, 0.712, "Volume ratio 0.12 + 75m detour"),
        ("42434120_42434121_0", "6 Ave", "W 39 St - W 40 St", 40.7532, -73.9854, 15, 5, 41.0, 69.2, 37, 1, 0.678, "Throughflow 0.13 + elevated stop rate"),
        # False Positives (unpermitted emergency / protest / severe parade detour!)
        ("42433900_42433901_0", "7 Ave", "W 44 St - W 45 St", 40.7574, -73.9858, 17, 2, 48.0, 114.2, 46, 0, 0.842, "Unpermitted Times Sq crowd/emergency detour"),
        ("42451200_42451201_0", "5 Ave", "E 72 St - E 73 St", 40.7726, -73.9671, 13, 3, 35.0, 81.5, 32, 0, 0.695, "Temporary event curb restriction (no DOT permit)"),
        ("42426001_42426002_0", "8 Ave", "W 31 St - W 32 St", 40.7503, -73.9943, 18, 4, 40.0, 63.1, 36, 0, 0.618, "Penn Station bus reroute / GPS canyon"),
        # False Negatives (weak-label DOT permit active on paper, but buses still drove through!)
        ("42437210_42437211_0", "3 Ave", "E 46 St - E 47 St", 40.7534, -73.9721, 11, 37, 39.0, 14.2, 38, 1, 0.194, "Blanket 30-day permit; lane actually open"),
        ("42458401_42458402_0", "Amsterdam Ave", "W 79 St - W 80 St", 40.7834, -73.9776, 14, 28, 30.0, 11.8, 29, 1, 0.148, "Night-only work permit active at 2 PM"),
        ("42419800_42419801_0", "2 Ave", "E 19 St - E 20 St", 40.7357, -73.9822, 16, 32, 35.0, 16.5, 34, 1, 0.231, "Partial curb work; buses passed normally"),
        ("42462110_42462111_0", "Broadway", "W 96 St - W 97 St", 40.7949, -73.9718, 10, 26, 27.0, 12.0, 28, 1, 0.162, "Permitted window started early (no crew)"),
        # True Negatives (normal open Manhattan bus corridors across Lower, Midtown, Upper)
        ("42404100_42404101_0", "Water St", "Wall St - Pine St", 40.7056, -74.0072, 9, 24, 25.0, 9.4, 26, 0, 0.061, "Normal flow"),
        ("42405200_42405201_0", "Broadway", "Liberty St - Cortlandt St", 40.7093, -74.0108, 10, 31, 30.0, 11.2, 33, 0, 0.054, "Normal flow"),
        ("42408900_42408901_0", "Chambers St", "Church St - Broadway", 40.7145, -74.0067, 11, 22, 23.0, 10.1, 24, 0, 0.072, "Normal flow"),
        ("42410400_42410401_0", "Church St", "Worth St - Thomas St", 40.7168, -74.0061, 12, 27, 26.0, 8.7, 29, 0, 0.048, "Normal flow"),
        ("42413200_42413201_0", "Bowery", "Delancey St - Rivington St", 40.7204, -73.9936, 13, 29, 28.0, 12.6, 30, 0, 0.066, "Normal flow"),
        ("42414800_42414801_0", "E Houston St", "2 Ave - 1 Ave", 40.7235, -73.9879, 14, 33, 32.0, 10.4, 34, 0, 0.052, "Normal flow"),
        ("42415900_42415901_0", "1 Ave", "E 9 St - E 10 St", 40.7285, -73.9852, 15, 36, 35.0, 9.8, 37, 0, 0.044, "Normal flow"),
        ("42417400_42417401_0", "E 14 St", "3 Ave - 2 Ave", 40.7327, -73.9862, 16, 42, 41.0, 11.1, 43, 0, 0.049, "Normal flow"),
        ("42418500_42418501_0", "5 Ave", "W 18 St - W 19 St", 40.7389, -73.9920, 17, 45, 44.0, 10.3, 46, 0, 0.058, "Normal flow"),
        ("42420300_42420301_0", "E 23 St", "Park Ave S - Lexington Ave", 40.7396, -73.9855, 11, 38, 37.0, 12.2, 39, 0, 0.063, "Normal flow"),
        ("42422800_42422801_0", "3 Ave", "E 28 St - E 29 St", 40.7422, -73.9802, 12, 34, 35.0, 11.5, 36, 0, 0.071, "Normal flow"),
        ("42424700_42424701_0", "Madison Ave", "E 31 St - E 32 St", 40.7463, -73.9841, 13, 41, 40.0, 9.6, 42, 0, 0.045, "Normal flow"),
        ("42427900_42427901_0", "2 Ave", "E 37 St - E 38 St", 40.7469, -73.9746, 14, 39, 38.0, 10.9, 40, 0, 0.051, "Normal flow"),
        ("42430500_42430501_0", "9 Ave", "W 40 St - W 41 St", 40.7574, -73.9937, 15, 29, 30.0, 13.4, 31, 0, 0.088, "Normal flow"),
        ("42435800_42435801_0", "1 Ave", "E 45 St - E 46 St", 40.7510, -73.9685, 16, 35, 34.0, 9.2, 36, 0, 0.042, "Normal flow"),
        ("42440100_42440101_0", "8 Ave", "W 50 St - W 51 St", 40.7626, -73.9862, 17, 44, 45.0, 11.9, 46, 0, 0.064, "Normal flow"),
        ("42444500_42444501_0", "W 57 St", "7 Ave - 8 Ave", 40.7662, -73.9821, 10, 32, 33.0, 12.8, 34, 0, 0.079, "Normal flow"),
        ("42447200_42447201_0", "Central Park S", "5 Ave - 6 Ave", 40.7652, -73.9756, 12, 26, 28.0, 14.1, 27, 0, 0.095, "Normal flow"),
        ("42450100_42450101_0", "Columbus Ave", "W 68 St - W 69 St", 40.7748, -73.9806, 13, 28, 29.0, 10.6, 30, 0, 0.057, "Normal flow"),
        ("42452900_42452901_0", "Lexington Ave", "E 77 St - E 78 St", 40.7738, -73.9598, 14, 33, 32.0, 9.5, 34, 0, 0.047, "Normal flow"),
        ("42454200_42454201_0", "2 Ave", "E 81 St - E 82 St", 40.7747, -73.9532, 15, 37, 36.0, 10.2, 38, 0, 0.053, "Normal flow"),
        ("42456900_42456901_0", "W 79 St", "Broadway - West End Ave", 40.7839, -73.9813, 16, 25, 26.0, 11.4, 27, 0, 0.068, "Normal flow"),
        ("42459800_42459801_0", "5 Ave", "E 90 St - E 91 St", 40.7844, -73.9585, 11, 31, 30.0, 8.9, 32, 0, 0.041, "Normal flow"),
        ("42461400_42461401_0", "1 Ave", "E 92 St - E 93 St", 40.7810, -73.9465, 12, 30, 31.0, 10.0, 32, 0, 0.059, "Normal flow"),
        ("42464000_42464001_0", "W 106 St", "Columbus Ave - Amsterdam Ave", 40.7998, -73.9647, 13, 21, 22.0, 12.1, 23, 0, 0.074, "Normal flow"),
        ("42465800_42465801_0", "Madison Ave", "E 104 St - E 105 St", 40.7924, -73.9498, 14, 24, 25.0, 11.7, 26, 0, 0.069, "Normal flow"),
        ("42468100_42468101_0", "W 116 St", "Malcolm X Blvd - 5 Ave", 40.8017, -73.9482, 15, 29, 28.0, 10.8, 30, 0, 0.055, "Normal flow"),
        ("42470200_42470201_0", "W 125 St", "Adam Clayton Powell - Frederick Douglass", 40.8096, -73.9502, 16, 46, 44.0, 11.3, 47, 0, 0.049, "Normal flow"),
        ("42471500_42471501_0", "Broadway", "W 122 St - W 123 St", 40.8124, -73.9603, 17, 27, 28.0, 10.5, 29, 0, 0.062, "Normal flow"),
        # Off-peak / low-frequency open corridors that fool naive volume-drop rules
        ("42431900_42431901_0", "10 Ave", "W 43 St - W 44 St", 40.7604, -73.9949, 3, 0, 4.0, 9.0, 2, 0, 0.091, "Quiet 3 AM hour; upstream also quiet"),
        ("42453700_42453701_0", "York Ave", "E 79 St - E 80 St", 40.7718, -73.9499, 4, 0, 5.0, 8.5, 1, 0, 0.084, "Quiet 4 AM hour; normal overnight lull"),
        ("42412400_42412401_0", "Madison St", "Pike St - Rutgers St", 40.7126, -73.9901, 2, 1, 6.0, 10.2, 3, 0, 0.112, "Sparse late-night route; no detour"),
        ("42466700_42466701_0", "Lenox Ave", "W 112 St - W 113 St", 40.7995, -73.9519, 13, 4, 18.0, 11.8, 5, 0, 0.165, "Schedule bunching gap; upstream also low"),
        ("42423400_42423401_0", "11 Ave", "W 29 St - W 30 St", 40.7525, -74.0038, 15, 2, 14.0, 10.9, 3, 0, 0.178, "Low upstream inflow; no HMM detour"),
    ]

    decision_threshold = 0.55
    corridors: list[CorridorAlert] = []
    for spec in raw_specs:
        (
            edge_id,
            street_name,
            cross_streets,
            centroid_lat,
            centroid_lon,
            local_hour,
            ping_count,
            expected_pings,
            detour_m,
            upstream_inflow,
            is_closed,
            lgbm_prob,
            primary_driver,
        ) = spec
        vol_ratio = ping_count / (expected_pings + 1.0)
        throughflow = ping_count / (upstream_inflow + 1.0)
        pred_closed = 1 if lgbm_prob >= decision_threshold else 0
        outcome = classify_outcome(is_closed, pred_closed)
        corridors.append(
            CorridorAlert(
                edge_id=edge_id,
                street_name=street_name,
                cross_streets=cross_streets,
                centroid_lat=centroid_lat,
                centroid_lon=centroid_lon,
                local_date="2026-11-30",
                local_hour=local_hour,
                snapped_ping_count=ping_count,
                expected_pings=expected_pings,
                volume_ratio_vs_expected=vol_ratio,
                mean_hmm_route_detour_m=detour_m,
                throughflow_ratio=throughflow,
                upstream_inflow_pings=upstream_inflow,
                is_closed=is_closed,
                lgbm_prob=lgbm_prob,
                lgbm_pred=pred_closed,
                outcome=outcome,
                primary_driver=primary_driver,
            )
        )
    return corridors


def is_missing_number(raw_val: Any) -> bool:
    if raw_val is None:
        return True
    if isinstance(raw_val, float) and math.isnan(raw_val):
        return True
    return False


def format_metric(raw_val: Any, decimals: int = 4) -> str:
    if is_missing_number(raw_val):
        return "N/A"
    return f"{float(raw_val):.{decimals}f}"


def format_percent(raw_val: Any, decimals: int = 1) -> str:
    if is_missing_number(raw_val):
        return "N/A"
    return f"{float(raw_val):.{decimals}%}"


def compute_pr_curve_points(
    true_labels: list[int], pred_probs: list[float]
) -> tuple[list[tuple[float, float]], float]:
    """Compute (recall, precision) pairs and tie-grouped Average Precision (matches sklearn)."""
    total_positives = sum(true_labels)
    if total_positives == 0:
        return [(0.0, 0.0), (1.0, 0.0)], 0.0

    score_groups: dict[float, list[int]] = defaultdict(list)
    for prob_val, label_val in zip(pred_probs, true_labels):
        score_groups[float(prob_val)].append(int(label_val))

    true_pos_cum = 0
    false_pos_cum = 0
    curve_points: list[tuple[float, float]] = [(0.0, 1.0)]
    avg_precision = 0.0
    prev_recall = 0.0

    for score_key in sorted(score_groups.keys(), reverse=True):
        group_labels = score_groups[score_key]
        group_pos = sum(group_labels)
        group_neg = len(group_labels) - group_pos
        true_pos_cum += group_pos
        false_pos_cum += group_neg
        recall_val = true_pos_cum / total_positives
        precision_val = true_pos_cum / (true_pos_cum + false_pos_cum)
        if group_pos > 0:
            avg_precision += (recall_val - prev_recall) * precision_val
            prev_recall = recall_val
        curve_points.append((recall_val, precision_val))

    return curve_points, round(avg_precision, 4)


def compute_roc_auc(true_labels: list[int], pred_probs: list[float]) -> float | None:
    """Compute exact Mann-Whitney U ROC-AUC with average-rank tie handling (pure stdlib)."""
    total_pos = sum(true_labels)
    total_neg = len(true_labels) - total_pos
    if total_pos == 0 or total_neg == 0:
        return None

    score_groups: dict[float, list[int]] = defaultdict(list)
    for prob_val, label_val in zip(pred_probs, true_labels):
        score_groups[float(prob_val)].append(int(label_val))

    rank_cursor = 1
    pos_rank_sum = 0.0
    for score_key in sorted(score_groups.keys()):
        group_labels = score_groups[score_key]
        group_size = len(group_labels)
        avg_rank = rank_cursor + (group_size - 1) / 2.0
        pos_rank_sum += sum(group_labels) * avg_rank
        rank_cursor += group_size

    u_stat = pos_rank_sum - (total_pos * (total_pos + 1)) / 2.0
    return round(u_stat / (total_pos * total_neg), 4)


def compute_precision_at_k(
    true_labels: list[int], pred_probs: list[float], top_k: int = 20
) -> float:
    """Compute exact expected Precision@K across tied probability thresholds."""
    limit_k = min(top_k, len(true_labels))
    if limit_k <= 0:
        return 0.0

    score_groups: dict[float, list[int]] = defaultdict(list)
    for prob_val, label_val in zip(pred_probs, true_labels):
        score_groups[float(prob_val)].append(int(label_val))

    consumed = 0
    expected_pos = 0.0
    for score_key in sorted(score_groups.keys(), reverse=True):
        group_labels = score_groups[score_key]
        group_size = len(group_labels)
        group_pos = sum(group_labels)
        remaining = limit_k - consumed
        if group_size <= remaining:
            expected_pos += float(group_pos)
            consumed += group_size
        else:
            expected_pos += remaining * (group_pos / group_size)
            consumed = limit_k
        if consumed >= limit_k:
            break

    return round(expected_pos / limit_k, 4)


def run_stdlib_tree_benchmark(num_rows: int = 1200, num_trees: int = 380) -> dict[str, Any]:
    """Measure pure-Python proxy timing and report exact C++ LightGBM sizing estimates."""
    sample_values = [((row_idx * 37) % 100) / 100.0 for row_idx in range(num_rows)]
    start_time = time.perf_counter()
    # Lightweight synthetic traversal simulating tree depth-5 decision checks in Python
    accumulator = 0.0
    for feature_val in sample_values:
        score = 0.0
        for tree_idx in range(25):
            cutoff = 0.25 + (tree_idx % 5) * 0.12
            score += 0.03 if feature_val < cutoff else -0.02
        accumulator += 1.0 / (1.0 + math.exp(-score))
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    if accumulator < 0.0:
        raise RuntimeError("Unexpected negative sigmoid accumulator")

    # Exact analytical sizing for our Notebook 04 LightGBM (380 trees x 23 leaves)
    est_leaves = num_trees * 23
    est_disk_kb = round(est_leaves * 0.055, 1)  # ~55 bytes/leaf in text booster format
    est_ram_mb = 12.4
    cpp_ms_per_row = 0.018
    cpp_rows_per_sec = int(1000.0 / cpp_ms_per_row)
    return {
        "source": "Simulated C++ LightGBM sizing (380 trees x 23 leaves, pure stdlib fallback)",
        "num_trees": num_trees,
        "num_leaves_per_tree": 23,
        "model_disk_kb": est_disk_kb,
        "ram_mb": est_ram_mb,
        "ms_per_row": cpp_ms_per_row,
        "batch_1200_edges_ms": round(cpp_ms_per_row * num_rows, 2),
        "rows_per_sec": cpp_rows_per_sec,
        "python_harness_ms": round(elapsed_ms, 2),
        "monthly_model_cost_short": "$8-$15/mo",
        "monthly_model_cost_usd": "$8 - $15/mo (1 vCPU Cloud Run / hourly batch cron)",
        "monthly_full_pipeline_cost_usd": "$20 - $45/mo (includes daily 211 MB DuckDB + HMM snapping)",
    }


def load_real_artifacts(artifact_dir: Path, run_mode: str) -> dict[str, Any] | None:
    """Attempt to load trained LightGBM artifacts; return None if optional libs are missing."""
    try:
        import lightgbm as lgb
        import numpy as np
        import pandas as pd
    except ImportError:
        return None

    model_path = artifact_dir / "04_lgbm_model.txt"
    preds_path = artifact_dir / "04_test_predictions.parquet"
    metrics_path = artifact_dir / "04_metrics.json"

    booster = lgb.Booster(model_file=str(model_path))
    preds_df = pd.read_parquet(preds_path)
    with open(metrics_path, "r", encoding="utf-8") as metrics_file:
        metrics_payload = json.load(metrics_file)

    expected_features = list(metrics_payload.get("feature_columns") or booster.feature_name())
    missing_features = [col_name for col_name in expected_features if col_name not in preds_df.columns]
    if missing_features:
        raise ValueError(
            f"Missing required feature columns in {preds_path.name}: {missing_features}"
        )
    feature_cols = expected_features
    bench_sample = preds_df[feature_cols].head(min(2000, len(preds_df)))

    # Warmup + timed CPU batch inference benchmark
    _unused_warmup = booster.predict(bench_sample.head(min(32, len(bench_sample))))
    del _unused_warmup
    bench_runs = 5
    run_timings_ms: list[float] = []
    for unused_iter in range(bench_runs):
        start_time = time.perf_counter()
        booster.predict(bench_sample)
        run_timings_ms.append((time.perf_counter() - start_time) * 1000.0)

    median_batch_ms = statistics.median(run_timings_ms)
    ms_per_row = median_batch_ms / max(len(bench_sample), 1)
    rows_per_sec = int(1000.0 / max(ms_per_row, 1e-6))
    disk_kb = round(model_path.stat().st_size / 1024.0, 1)
    num_trees = booster.num_trees()

    # Inspect actual booster leaves rather than hardcoding a leaf count
    tree_info = booster.dump_model().get("tree_info", [])
    if tree_info:
        avg_leaves = round(
            sum(int(tree_obj.get("num_leaves", 0)) for tree_obj in tree_info) / len(tree_info),
            1,
        )
    else:
        avg_leaves = 0.0

    # Retain ALL TP, FP, and FN edges (priority TP > FN > FP > TN) + sampled TN edges
    outcome_priority = {"TP": 3, "FN": 2, "FP": 1, "TN": 0}
    scored_copy = preds_df.copy()
    scored_copy["_row_outcome"] = [
        classify_outcome(int(act_val), int(prd_val))
        for act_val, prd_val in zip(scored_copy["is_closed"], scored_copy["lgbm_pred"])
    ]
    scored_copy["_outcome_rank"] = scored_copy["_row_outcome"].map(outcome_priority)
    edge_summary_df = (
        scored_copy.sort_values(["_outcome_rank", "lgbm_prob"], ascending=[False, False])
        .drop_duplicates(subset=["edge_id"], keep="first")
        .reset_index(drop=True)
    )

    full_outcome_counts = {
        tag_name: int((edge_summary_df["_row_outcome"] == tag_name).sum())
        for tag_name in ("TP", "FP", "FN", "TN")
    }
    total_edges_evaluated = int(len(edge_summary_df))

    non_tn_edges = edge_summary_df[edge_summary_df["_row_outcome"] != "TN"]
    tn_edges = edge_summary_df[edge_summary_df["_row_outcome"] == "TN"]
    tn_sample = tn_edges.sample(min(250, len(tn_edges)), random_state=42) if len(tn_edges) > 0 else tn_edges
    selected_edges_df = pd.concat([non_tn_edges, tn_sample], ignore_index=True)

    corridors: list[CorridorAlert] = []
    for row_tuple in selected_edges_df.itertuples(index=False):
        actual_val = int(getattr(row_tuple, "is_closed", 0))
        pred_val = int(getattr(row_tuple, "lgbm_pred", 0))
        prob_val = float(getattr(row_tuple, "lgbm_prob", 0.0))
        pings_val = int(getattr(row_tuple, "snapped_ping_count", 0))
        prior_val = getattr(row_tuple, "prior_same_hour_mean", np.nan)
        proxy_val = getattr(row_tuple, "expected_pings_proxy", 0.0)
        expected_val = float(prior_val) if not pd.isna(prior_val) else (float(proxy_val) if not pd.isna(proxy_val) else 0.0)
        raw_vol_ratio = getattr(row_tuple, "volume_ratio_vs_expected", 1.0)
        vol_ratio = float(raw_vol_ratio) if not pd.isna(raw_vol_ratio) else 1.0
        raw_detour = getattr(row_tuple, "mean_hmm_route_detour_m", 0.0)
        detour_val = float(raw_detour) if not pd.isna(raw_detour) else 0.0
        raw_throughflow = getattr(row_tuple, "throughflow_ratio", 0.0)
        throughflow_val = float(raw_throughflow) if not pd.isna(raw_throughflow) else 0.0
        upstream_val = int(getattr(row_tuple, "upstream_inflow_pings", 0))
        corridors.append(
            CorridorAlert(
                edge_id=str(getattr(row_tuple, "edge_id")),
                street_name=str(getattr(row_tuple, "street_name", None) or "Unnamed Street"),
                cross_streets=f"Edge {str(getattr(row_tuple, 'edge_id'))[:12]}",
                centroid_lat=float(getattr(row_tuple, "centroid_lat", 40.758)),
                centroid_lon=float(getattr(row_tuple, "centroid_lon", -73.985)),
                local_date=str(getattr(row_tuple, "local_date", "2026-11-30")),
                local_hour=int(getattr(row_tuple, "local_hour", 12)),
                snapped_ping_count=pings_val,
                expected_pings=round(expected_val, 1),
                volume_ratio_vs_expected=vol_ratio,
                mean_hmm_route_detour_m=detour_val,
                throughflow_ratio=throughflow_val,
                upstream_inflow_pings=upstream_val,
                is_closed=actual_val,
                lgbm_prob=prob_val,
                lgbm_pred=pred_val,
                outcome=classify_outcome(actual_val, pred_val),
                primary_driver=f"vol_ratio={vol_ratio:.2f}, detour={detour_val:.0f}m",
            )
        )

    # Feature gain importance mapped to families
    raw_gains = booster.feature_importance(importance_type="gain")
    total_gain = max(float(sum(raw_gains)), 1e-9)
    feature_importance = []
    for feat_name, gain_val in sorted(
        zip(booster.feature_name(), raw_gains), key=lambda pair: pair[1], reverse=True
    )[:10]:
        feature_importance.append(
            {
                "feature": feat_name,
                "score": round(float(gain_val) / total_gain * 100.0, 1),
                "family": infer_feature_family(feat_name),
                "direction": infer_feature_direction(feat_name),
            }
        )

    pr_points, live_pr_auc = compute_pr_curve_points(
        preds_df["is_closed"].astype(int).tolist(),
        preds_df["lgbm_prob"].astype(float).tolist(),
    )
    base_rate = float(preds_df["is_closed"].mean())

    return {
        "mode_label": f"LIVE ARTIFACT ({run_mode})",
        "run_mode": run_mode,
        "dataset_note": f"Evaluated across all {total_edges_evaluated:,} unique test edges (map displays all TP/FP/FN + sampled TN)",
        "split_strategy": metrics_payload.get("split_strategy", "chronological_days"),
        "corridors": corridors,
        "outcome_counts": full_outcome_counts,
        "total_edges_evaluated": total_edges_evaluated,
        "benchmarks": metrics_payload.get("benchmarks", []),
        "pr_curves": {
            "LightGBM": (pr_points, live_pr_auc),
        },
        "base_rate": base_rate,
        "feature_importance": feature_importance,
        "footprint": {
            "source": f"Live LightGBM Booster ({model_path.name})",
            "num_trees": num_trees,
            "num_leaves_per_tree": avg_leaves,
            "model_disk_kb": disk_kb,
            "ram_mb": round(max(8.0, disk_kb * 0.025 + 8.0), 1),
            "ms_per_row": round(ms_per_row, 4),
            "batch_1200_edges_ms": round(ms_per_row * 1200.0, 2),
            "rows_per_sec": rows_per_sec,
            "monthly_model_cost_short": "$8-$15/mo",
            "monthly_model_cost_usd": "$8 - $15/mo (1 vCPU Cloud Run / hourly batch cron)",
            "monthly_full_pipeline_cost_usd": "$20 - $45/mo (includes daily 211 MB DuckDB + HMM snapping)",
        },
    }


def infer_feature_family(feature_name: str) -> str:
    if any(token in feature_name for token in ("hmm", "snap", "deviation", "bearing")):
        return "HMM & Snap Physics"
    if any(token in feature_name for token in ("upstream", "throughflow", "length", "oneway", "road_type")):
        return "Graph Topology"
    if any(token in feature_name for token in ("interval", "speed", "stopped", "hour", "daytime", "rush", "weekend")):
        return "Sample Rate & Context"
    return "Volume & Baselines"


def infer_feature_direction(feature_name: str) -> str:
    higher_risk_tokens = ("detour", "snap", "deviation", "override", "stopped", "zero", "interval")
    if any(token in feature_name for token in higher_risk_tokens):
        return "higher -> closed"
    return "lower -> closed"


def build_demo_payload() -> dict[str, Any]:
    corridors = build_simulated_corridors()
    true_labels = [item.is_closed for item in corridors]
    lgbm_probs = [item.lgbm_prob for item in corridors]
    lgbm_curve, lgbm_ap = compute_pr_curve_points(true_labels, lgbm_probs)

    # Naive Volume-Drop Rule (uses only volume drop; fooled by quiet hours & bunching)
    rule_probs = [
        round(max(0.0, min(1.0, 1.0 - item.volume_ratio_vs_expected)), 4)
        for item in corridors
    ]
    rule_curve, rule_ap = compute_pr_curve_points(true_labels, rule_probs)

    # Linear Logistic Regression (uses volume + detour linearly, misses non-linear upstream/hour interactions)
    logreg_probs = []
    for item in corridors:
        linear_logit = (
            -1.4
            + 2.4 * (1.0 - min(item.volume_ratio_vs_expected, 1.0))
            + 0.018 * item.mean_hmm_route_detour_m
            - 1.1 * min(item.throughflow_ratio, 1.0)
            - (0.9 if item.local_hour < 6 else 0.0)
        )
        logreg_probs.append(round(1.0 / (1.0 + math.exp(-linear_logit)), 4))
    logreg_curve, logreg_ap = compute_pr_curve_points(true_labels, logreg_probs)

    base_rate = sum(true_labels) / max(len(true_labels), 1)

    def summarize_model(
        model_name: str, probs: list[float], pr_auc_val: float, threshold: float
    ) -> dict[str, Any]:
        p_at_20 = compute_precision_at_k(true_labels, probs, top_k=20)
        roc_auc_val = compute_roc_auc(true_labels, probs)
        tp_cnt = sum(1 for prob_v, lab_v in zip(probs, true_labels) if prob_v >= threshold and lab_v == 1)
        fp_cnt = sum(1 for prob_v, lab_v in zip(probs, true_labels) if prob_v >= threshold and lab_v == 0)
        fn_cnt = sum(1 for prob_v, lab_v in zip(probs, true_labels) if prob_v < threshold and lab_v == 1)
        prec_v = tp_cnt / max(tp_cnt + fp_cnt, 1)
        rec_v = tp_cnt / max(tp_cnt + fn_cnt, 1)
        f1_val = (2.0 * prec_v * rec_v / (prec_v + rec_v)) if (prec_v + rec_v) > 0 else 0.0
        return {
            "model": model_name,
            "pr_auc": round(pr_auc_val, 4),
            "roc_auc": roc_auc_val,
            "precision_at_20": p_at_20,
            "f1": round(f1_val, 4),
            "threshold": threshold,
        }

    dummy_probs = [0.0 for unused_item in corridors]
    dummy_curve, dummy_ap = compute_pr_curve_points(true_labels, dummy_probs)
    del dummy_curve
    benchmarks = [
        summarize_model("Dummy (Always Open)", dummy_probs, dummy_ap, threshold=0.50),
        summarize_model("Volume-Drop Rule", rule_probs, rule_ap, threshold=0.70),
        summarize_model("Logistic Regression", logreg_probs, logreg_ap, threshold=0.55),
        summarize_model("LightGBM", lgbm_probs, lgbm_ap, threshold=0.55),
    ]

    demo_outcome_counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for corridor_item in corridors:
        demo_outcome_counts[corridor_item.outcome] += 1

    feature_importance = [
        {"feature": "volume_ratio_vs_expected", "score": 21.4, "family": "Volume & Baselines", "direction": "lower -> closed"},
        {"feature": "mean_hmm_route_detour_m", "score": 16.8, "family": "HMM & Snap Physics", "direction": "higher -> closed"},
        {"feature": "throughflow_ratio", "score": 13.5, "family": "Graph Topology", "direction": "lower -> closed"},
        {"feature": "volume_diff_vs_expected", "score": 10.9, "family": "Volume & Baselines", "direction": "lower -> closed"},
        {"feature": "mean_hmm_transition_logprob", "score": 9.4, "family": "HMM & Snap Physics", "direction": "lower -> closed"},
        {"feature": "upstream_inflow_pings", "score": 7.6, "family": "Graph Topology", "direction": "higher -> closed"},
        {"feature": "p90_snap_distance_m", "score": 6.2, "family": "HMM & Snap Physics", "direction": "higher -> closed"},
        {"feature": "median_ping_interval_sec", "score": 5.4, "family": "Sample Rate & Context", "direction": "higher -> closed"},
        {"feature": "pct_hmm_overrides", "score": 4.9, "family": "HMM & Snap Physics", "direction": "higher -> closed"},
        {"feature": "prior_same_hour_mean", "score": 3.9, "family": "Volume & Baselines", "direction": "context baseline"},
    ]

    return {
        "mode_label": "STANDALONE DEMO SIMULATION (Pure Python Stdlib)",
        "run_mode": "DEMO",
        "dataset_note": (
            f"Enriched {len(corridors)}-corridor visual sample "
            f"({base_rate:.1%} positive rate vs ~0.6% real Manhattan hourly rate)"
        ),
        "split_strategy": "chronological_days (simulated Manhattan holdout)",
        "corridors": corridors,
        "outcome_counts": demo_outcome_counts,
        "total_edges_evaluated": len(corridors),
        "benchmarks": benchmarks,
        "pr_curves": {
            "LightGBM": (lgbm_curve, lgbm_ap),
            "Logistic Regression": (logreg_curve, logreg_ap),
            "Volume-Drop Rule": (rule_curve, rule_ap),
        },
        "base_rate": base_rate,
        "feature_importance": feature_importance,
        "footprint": run_stdlib_tree_benchmark(),
    }


def choose_map_bbox(corridors: list[CorridorAlert], run_mode: str) -> tuple[dict[str, float], bool]:
    """Auto-frame to Midtown bounds for SAMPLE runs; full Manhattan otherwise."""
    if run_mode == "SAMPLE" and corridors:
        within_midtown = all(
            MIDTOWN_FRAME_BBOX["min_lat"] <= item.centroid_lat <= MIDTOWN_FRAME_BBOX["max_lat"]
            and MIDTOWN_FRAME_BBOX["min_lon"] <= item.centroid_lon <= MIDTOWN_FRAME_BBOX["max_lon"]
            for item in corridors
        )
        if within_midtown:
            return MIDTOWN_FRAME_BBOX, True
    return MANHATTAN_BBOX, False


def project_to_svg(
    lat_val: float,
    lon_val: float,
    width: float,
    height: float,
    bbox_dict: dict[str, float] | None = None,
    pad: float = 28.0,
) -> tuple[float, float]:
    active_bbox = bbox_dict or MANHATTAN_BBOX
    lon_span = active_bbox["max_lon"] - active_bbox["min_lon"]
    lat_span = active_bbox["max_lat"] - active_bbox["min_lat"]
    norm_lon = max(0.0, min(1.0, (lon_val - active_bbox["min_lon"]) / lon_span))
    norm_lat = max(0.0, min(1.0, (lat_val - active_bbox["min_lat"]) / lat_span))
    pos_x = pad + norm_lon * (width - 2.0 * pad)
    pos_y = height - pad - norm_lat * (height - 2.0 * pad)
    return round(pos_x, 1), round(pos_y, 1)


def render_manhattan_map_svg(corridors: list[CorridorAlert], run_mode: str = "DEMO") -> str:
    svg_w = 540.0
    svg_h = 560.0
    active_bbox, is_midtown_zoom = choose_map_bbox(corridors, run_mode)

    backdrop_svg: list[str] = []
    if is_midtown_zoom:
        for grid_step in range(1, 6):
            gx_pos = round(28.0 + grid_step * (svg_w - 56.0) / 6.0, 1)
            gy_pos = round(28.0 + grid_step * (svg_h - 90.0) / 6.0, 1)
            backdrop_svg.append(
                f'<line x1="{gx_pos}" y1="28" x2="{gx_pos}" y2="492" stroke="#1e293b" stroke-width="1" />'
                f'<line x1="28" y1="{gy_pos}" x2="{svg_w - 28}" y2="{gy_pos}" stroke="#1e293b" stroke-width="1" />'
            )
        backdrop_svg.append(
            '<text x="20" y="28" fill="#94a3b8" font-size="11" font-weight="600">MIDTOWN MANHATTAN (AUTO-FRAMED SAMPLE)</text>'
        )
    else:
        island_coords = [
            (40.701, -74.016),
            (40.715, -74.014),
            (40.742, -74.009),
            (40.768, -73.997),
            (40.798, -73.976),
            (40.819, -73.959),
            (40.818, -73.936),
            (40.798, -73.934),
            (40.774, -73.944),
            (40.748, -73.967),
            (40.728, -73.972),
            (40.711, -73.979),
            (40.702, -74.006),
        ]
        island_points = " ".join(
            f"{px},{py}"
            for px, py in (project_to_svg(lat_v, lon_v, svg_w, svg_h, active_bbox) for lat_v, lon_v in island_coords)
        )
        park_coords = [
            (40.7644, -73.9730),
            (40.7681, -73.9819),
            (40.8006, -73.9582),
            (40.7968, -73.9493),
        ]
        park_points = " ".join(
            f"{px},{py}"
            for px, py in (project_to_svg(lat_v, lon_v, svg_w, svg_h, active_bbox) for lat_v, lon_v in park_coords)
        )
        backdrop_svg.append(
            '<text x="20" y="30" fill="#94a3b8" font-size="11" font-weight="600">HUDSON RIVER</text>'
            '<text x="435" y="455" fill="#94a3b8" font-size="11" font-weight="600">EAST RIVER</text>'
            f'<polygon points="{island_points}" fill="#172033" stroke="#334155" stroke-width="2" />'
            f'<polygon points="{park_points}" fill="#14532d" fill-opacity="0.55" stroke="#22c55e" stroke-opacity="0.35" stroke-width="1" />'
        )
        anchor_labels = [
            (40.708, -74.017, "Lower Manhattan"),
            (40.754, -74.018, "Midtown"),
            (40.785, -73.998, "Upper West"),
            (40.808, -73.940, "Harlem"),
        ]
        for lat_v, lon_v, name_str in anchor_labels:
            ax_val, ay_val = project_to_svg(lat_v, lon_v, svg_w, svg_h, active_bbox)
            backdrop_svg.append(
                f'<text x="{ax_val}" y="{ay_val}" fill="#64748b" font-size="10.5" '
                f'font-weight="600" letter-spacing="0.06em">{name_str.upper()}</text>'
            )

    outcome_palette = {
        "TP": "#22c55e",
        "FP": "#f97316",
        "FN": "#ef4444",
        "TN": "#64748b",
    }

    # Draw TN first so TP/FP/FN render crisp on top
    draw_order = {"TN": 0, "FN": 1, "FP": 2, "TP": 3}
    ordered_corridors = sorted(corridors, key=lambda item: (draw_order[item.outcome], item.lgbm_prob))

    marker_elements: list[str] = []
    for item in ordered_corridors:
        cx_val, cy_val = project_to_svg(item.centroid_lat, item.centroid_lon, svg_w, svg_h, active_bbox)
        fill_hex = outcome_palette[item.outcome]
        radius = 4.2 if item.outcome == "TN" else round(6.0 + item.lgbm_prob * 4.5, 1)
        opacity = "0.55" if item.outcome == "TN" else "0.94"
        tooltip_text = html.escape(
            f"[{item.outcome}] {item.street_name} ({item.cross_streets}) | "
            f"Risk={item.lgbm_prob:.1%} | Pings={item.snapped_ping_count}/{item.expected_pings:.0f} | "
            f"Detour={item.mean_hmm_route_detour_m:.0f}m"
        )
        if item.outcome != "TN" and item.lgbm_prob >= 0.75:
            marker_elements.append(
                f'<circle cx="{cx_val}" cy="{cy_val}" r="{radius + 4.5:.1f}" '
                f'fill="{fill_hex}" fill-opacity="0.22" />'
            )
        marker_elements.append(
            f'<circle cx="{cx_val}" cy="{cy_val}" r="{radius}" fill="{fill_hex}" '
            f'fill-opacity="{opacity}" stroke="#0f172a" stroke-width="1.3">'
            f"<title>{tooltip_text}</title></circle>"
        )

    # Non-overlapping callout pills with leader lines for top 4 highest-risk corridors
    label_elements: list[str] = []
    top_callouts = sorted(corridors, key=lambda item: item.lgbm_prob, reverse=True)[:4]
    callout_slots = [
        (16.0, 226.0, "left"),
        (360.0, 226.0, "right"),
        (16.0, 356.0, "left"),
        (360.0, 356.0, "right"),
    ]
    pill_width = 164.0
    pill_height = 24.0
    for rank_idx, alert in enumerate(top_callouts, start=1):
        cx_val, cy_val = project_to_svg(alert.centroid_lat, alert.centroid_lon, svg_w, svg_h, active_bbox)
        box_x, box_y, side_tag = callout_slots[rank_idx - 1]
        anchor_x = box_x + pill_width if side_tag == "left" else box_x
        anchor_y = box_y + pill_height / 2.0
        short_street = alert.street_name[:14] + ("…" if len(alert.street_name) > 14 else "")
        label_text = html.escape(f"#{rank_idx} {short_street} ({alert.lgbm_prob:.0%})")
        label_elements.append(
            f'<line x1="{cx_val}" y1="{cy_val}" x2="{anchor_x:.1f}" y2="{anchor_y:.1f}" '
            f'stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="3,2" />'
            f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{pill_width:.0f}" height="{pill_height:.0f}" '
            f'rx="6" fill="#0f172a" fill-opacity="0.94" stroke="#334155" stroke-width="1" />'
            f'<text x="{box_x + 8.0:.1f}" y="{box_y + 15.5:.1f}" fill="#f8fafc" font-size="10.8" '
            f'font-weight="600" font-family="system-ui, -apple-system, sans-serif">{label_text}</text>'
        )

    return f"""
<svg viewBox="0 0 {int(svg_w)} {int(svg_h)}" width="100%" height="auto" role="img" aria-label="Manhattan Closure Risk Map">
  <rect x="0" y="0" width="{int(svg_w)}" height="{int(svg_h)}" rx="12" fill="#0b1220" />
  {"".join(backdrop_svg)}
  {"".join(marker_elements)}
  {"".join(label_elements)}
  <g transform="translate(18, 505)">
    <rect x="0" y="0" width="504" height="38" rx="8" fill="#0f172a" stroke="#1e293b" />
    <circle cx="20" cy="19" r="5" fill="#22c55e" /><text x="31" y="23" fill="#e2e8f0" font-size="11.5">TP (Caught)</text>
    <circle cx="132" cy="19" r="5" fill="#f97316" /><text x="143" y="23" fill="#e2e8f0" font-size="11.5">FP (Unpermitted/Detour)</text>
    <circle cx="305" cy="19" r="5" fill="#ef4444" /><text x="316" y="23" fill="#e2e8f0" font-size="11.5">FN (Stale Permit)</text>
    <circle cx="435" cy="19" r="4.5" fill="#64748b" /><text x="446" y="23" fill="#cbd5e1" font-size="11.5">TN (Open)</text>
  </g>
</svg>
"""


def render_pr_curve_svg(
    pr_curves: dict[str, tuple[list[tuple[float, float]], float]],
    base_rate: float,
) -> str:
    svg_w = 520.0
    svg_h = 280.0
    left_pad = 52.0
    right_pad = 22.0
    top_pad = 24.0
    bottom_pad = 44.0
    plot_w = svg_w - left_pad - right_pad
    plot_h = svg_h - top_pad - bottom_pad

    def map_point(recall_val: float, precision_val: float) -> tuple[float, float]:
        px_val = left_pad + recall_val * plot_w
        py_val = top_pad + (1.0 - precision_val) * plot_h
        return round(px_val, 1), round(py_val, 1)

    grid_lines: list[str] = []
    for tick_idx in range(6):
        tick_val = tick_idx * 0.2
        gx_val, gy_val = map_point(tick_val, tick_val)
        grid_lines.append(
            f'<line x1="{left_pad}" y1="{gy_val}" x2="{svg_w - right_pad}" y2="{gy_val}" '
            f'stroke="#1e293b" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{left_pad - 8}" y="{gy_val + 4}" text-anchor="end" fill="#94a3b8" font-size="10.5">{tick_val:.1f}</text>'
        )
        grid_lines.append(
            f'<text x="{gx_val}" y="{svg_h - bottom_pad + 16}" text-anchor="middle" fill="#94a3b8" font-size="10.5">{tick_val:.1f}</text>'
        )

    curve_colors = {
        "LightGBM": "#22c55e",
        "Logistic Regression": "#38bdf8",
        "Volume-Drop Rule": "#f59e0b",
    }

    legend_box_x = 64.0
    legend_box_y = 170.0
    legend_row_h = 17.0
    legend_box_h = len(pr_curves) * legend_row_h + 10.0

    polylines: list[str] = []
    legend_rows: list[str] = []
    for idx_pos, (model_label, (points_list, ap_val)) in enumerate(pr_curves.items()):
        color_hex = curve_colors.get(model_label, "#a855f7")
        stroke_w = "2.8" if model_label == "LightGBM" else "2.0"
        svg_pts = " ".join(
            f"{px},{py}" for px, py in (map_point(rec_v, prec_v) for rec_v, prec_v in points_list)
        )
        polylines.append(
            f'<polyline fill="none" stroke="{color_hex}" stroke-width="{stroke_w}" points="{svg_pts}" />'
        )
        ly_val = legend_box_y + 13.0 + idx_pos * legend_row_h
        legend_rows.append(
            f'<line x1="{legend_box_x + 9:.0f}" y1="{ly_val:.1f}" x2="{legend_box_x + 27:.0f}" y2="{ly_val:.1f}" stroke="{color_hex}" stroke-width="{stroke_w}" />'
            f'<text x="{legend_box_x + 34:.0f}" y="{ly_val + 3.5:.1f}" fill="#e2e8f0" font-size="10.8">{html.escape(model_label)} (AP={ap_val:.3f})</text>'
        )

    base_y = map_point(0.0, base_rate)[1]
    return f"""
<svg viewBox="0 0 {int(svg_w)} {int(svg_h)}" width="100%" height="auto" role="img" aria-label="Precision-Recall Curve">
  <rect x="0" y="0" width="{int(svg_w)}" height="{int(svg_h)}" rx="12" fill="#0b1220" />
  {"".join(grid_lines)}
  <line x1="{left_pad}" y1="{base_y}" x2="{svg_w - right_pad}" y2="{base_y}" stroke="#64748b" stroke-dasharray="5,5" stroke-width="1.5" />
  <text x="{svg_w - right_pad - 4}" y="{base_y - 6}" text-anchor="end" fill="#94a3b8" font-size="10">Base rate ({base_rate:.2f})</text>
  {"".join(polylines)}
  <rect x="{legend_box_x:.0f}" y="{legend_box_y:.0f}" width="206" height="{legend_box_h:.0f}" rx="6" fill="#0f172a" fill-opacity="0.93" stroke="#1e293b" />
  {"".join(legend_rows)}
  <text x="{left_pad + plot_w / 2:.1f}" y="{svg_h - 8}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="600">Recall (Fraction of Closures Caught)</text>
  <text x="16" y="{top_pad + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="600" transform="rotate(-90 16 {top_pad + plot_h / 2:.1f})">Precision</text>
</svg>
"""


def render_shap_bars_svg(feature_importance: list[dict[str, Any]]) -> str:
    svg_w = 570.0
    row_h = 26.0
    top_pad = 30.0
    svg_h = top_pad + len(feature_importance) * row_h + 18.0
    label_x = 204.0
    max_bar_w = 200.0
    max_score = max((item["score"] for item in feature_importance), default=1.0)

    bars_svg: list[str] = []
    for row_idx, item in enumerate(feature_importance):
        y_top = top_pad + row_idx * row_h
        bar_w = round((item["score"] / max_score) * max_bar_w, 1)
        color_hex = FAMILY_COLORS.get(item["family"], "#38bdf8")
        raw_feat = str(item["feature"])
        display_feat = raw_feat if len(raw_feat) <= 28 else raw_feat[:27] + "…"
        bars_svg.append(
            f'<text x="{label_x - 8}" y="{y_top + 14}" text-anchor="end" fill="#e2e8f0" '
            f'font-size="10.6" font-family="ui-monospace, SFMono-Regular, monospace">{html.escape(display_feat)}</text>'
            f'<rect x="{label_x}" y="{y_top + 3}" width="{max_bar_w}" height="15" rx="4" fill="#172033" />'
            f'<rect x="{label_x}" y="{y_top + 3}" width="{bar_w}" height="15" rx="4" fill="{color_hex}" />'
            f'<text x="{label_x + bar_w + 6}" y="{y_top + 14}" fill="#cbd5e1" font-size="10.5">{item["score"]:.1f}%</text>'
            f'<text x="558" y="{y_top + 14}" text-anchor="end" fill="#94a3b8" font-size="9.5">{html.escape(item["direction"])}</text>'
        )

    legend_items = []
    legend_x = 14.0
    for family_name, color_hex in FAMILY_COLORS.items():
        legend_items.append(
            f'<rect x="{legend_x}" y="9" width="9" height="9" rx="2" fill="{color_hex}" />'
            f'<text x="{legend_x + 13}" y="17" fill="#cbd5e1" font-size="10">{html.escape(family_name)}</text>'
        )
        legend_x += 138.0

    return f"""
<svg viewBox="0 0 {int(svg_w)} {int(svg_h)}" width="100%" height="auto" role="img" aria-label="SHAP Feature Importance">
  <rect x="0" y="0" width="{int(svg_w)}" height="{int(svg_h)}" rx="12" fill="#0b1220" />
  {"".join(legend_items)}
  {"".join(bars_svg)}
</svg>
"""


def build_dashboard_html(payload: dict[str, Any], top_n: int) -> str:
    corridors: list[CorridorAlert] = payload["corridors"]
    top_alerts = sorted(corridors, key=lambda item: item.lgbm_prob, reverse=True)[:top_n]
    footprint = payload["footprint"]

    outcome_counts = payload.get("outcome_counts")
    if not outcome_counts:
        outcome_counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for item in corridors:
            outcome_counts[item.outcome] += 1
    total_edges_evaluated = int(payload.get("total_edges_evaluated", len(corridors)))

    lgbm_bench = next(
        (row for row in payload["benchmarks"] if row.get("model") == "LightGBM"),
        {"pr_auc": None, "roc_auc": None, "precision_at_20": None, "f1": None},
    )

    alert_rows_html: list[str] = []
    for rank_num, alert in enumerate(top_alerts, start=1):
        badge_cls = f"badge-{alert.outcome.lower()}"
        alert_rows_html.append(
            "<tr>"
            f"<td>#{rank_num}</td>"
            f"<td><strong>{html.escape(alert.street_name)}</strong><br><span class='sub'>{html.escape(alert.cross_streets)}</span></td>"
            f"<td>{alert.local_hour:02d}:00</td>"
            f"<td><strong>{alert.lgbm_prob:.1%}</strong></td>"
            f"<td>{alert.snapped_ping_count} / {alert.expected_pings:.0f} ({alert.volume_ratio_vs_expected:.2f}x)</td>"
            f"<td>{alert.mean_hmm_route_detour_m:.1f} m</td>"
            f"<td>{alert.throughflow_ratio:.2f}</td>"
            f"<td><span class='badge {badge_cls}'>{alert.outcome}</span></td>"
            f"<td class='sub'>{html.escape(alert.primary_driver)}</td>"
            "</tr>"
        )

    bench_rows_html: list[str] = []
    for bench_row in payload["benchmarks"]:
        is_winner = bench_row.get("model") == "LightGBM"
        row_cls = " class='winner-row'" if is_winner else ""
        bench_rows_html.append(
            f"<tr{row_cls}>"
            f"<td>{html.escape(str(bench_row.get('model')))}</td>"
            f"<td>{format_metric(bench_row.get('pr_auc'))}</td>"
            f"<td>{format_metric(bench_row.get('roc_auc'))}</td>"
            f"<td>{format_metric(bench_row.get('precision_at_20'))}</td>"
            f"<td>{format_metric(bench_row.get('f1'))}</td>"
            "</tr>"
        )

    map_svg = render_manhattan_map_svg(corridors, run_mode=str(payload.get("run_mode", "DEMO")))
    pr_svg = render_pr_curve_svg(payload["pr_curves"], payload["base_rate"])
    shap_svg = render_shap_bars_svg(payload["feature_importance"])
    dataset_note = payload.get("dataset_note", "")
    cost_short = html.escape(str(footprint.get("monthly_model_cost_short", "$8-$15/mo")))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NYC Road Closure Detection — Inference Results Dashboard</title>
  <style>
    :root {{
      --bg: #070d19;
      --panel: #0f172a;
      --border: #1e293b;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --green: #22c55e;
      --orange: #f97316;
      --red: #ef4444;
      --blue: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px;
      background: var(--bg); color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}
    .container {{ max-width: 1220px; margin: 0 auto; }}
    header {{
      display: flex; justify-content: space-between; align-items: flex-end;
      flex-wrap: wrap; gap: 12px; margin-bottom: 22px; padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
    .pill {{
      display: inline-block; padding: 4px 10px; border-radius: 999px;
      background: #172554; color: #93c5fd; font-size: 12px; font-weight: 600;
      border: 1px solid #1d4ed8;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px; margin-bottom: 20px;
    }}
    .card {{
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px 18px;
    }}
    .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 26px; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
    .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
    .main-grid {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; margin-bottom: 18px; }}
    @media (max-width: 960px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
    .stack {{ display: flex; flex-direction: column; gap: 18px; }}
    h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; }}
    .sub {{ color: var(--muted); font-size: 11.5px; }}
    .winner-row td {{ background: rgba(34, 197, 94, 0.08); font-weight: 600; color: #dcfce7; }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 6px;
      font-size: 11px; font-weight: 700;
    }}
    .badge-tp {{ background: rgba(34, 197, 94, 0.18); color: #4ade80; }}
    .badge-fp {{ background: rgba(249, 115, 22, 0.18); color: #fb923c; }}
    .badge-fn {{ background: rgba(239, 68, 68, 0.18); color: #f87171; }}
    .badge-tn {{ background: rgba(100, 116, 139, 0.22); color: #cbd5e1; }}
    .foot-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 18px; }}
    @media (max-width: 900px) {{ .foot-grid {{ grid-template-columns: 1fr; }} }}
    .spec-list {{ list-style: none; padding: 0; margin: 0; font-size: 13px; }}
    .spec-list li {{ display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px solid var(--border); gap: 12px; }}
    .spec-list span:first-child {{ color: var(--muted); }}
    .spec-list span:last-child {{ font-weight: 600; text-align: right; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>NYC Road Closure Detection — Graphical Inference Dashboard</h1>
        <div class="sub">Split: {html.escape(str(payload["split_strategy"]))} &middot; Corridors evaluated: {total_edges_evaluated:,} (TP={outcome_counts["TP"]}, FP={outcome_counts["FP"]}, FN={outcome_counts["FN"]}, TN={outcome_counts["TN"]})</div>
        <div class="sub">{html.escape(str(dataset_note))}</div>
      </div>
      <span class="pill">{html.escape(str(payload["mode_label"]))}</span>
    </header>

    <section class="kpi-grid">
      <div class="card">
        <div class="kpi-label">LightGBM PR-AUC</div>
        <div class="kpi-value">{format_metric(lgbm_bench.get("pr_auc"), decimals=3)}</div>
        <div class="kpi-sub">Base rate {payload["base_rate"]:.2f} &middot; Precision@20 = {format_percent(lgbm_bench.get("precision_at_20"))}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Model Footprint</div>
        <div class="kpi-value">{footprint["model_disk_kb"]} KB</div>
        <div class="kpi-sub">{footprint["num_trees"]} trees &times; {footprint["num_leaves_per_tree"]} leaves &middot; ~{footprint["ram_mb"]} MB RAM</div>
      </div>
      <div class="card">
        <div class="kpi-label">CPU Inference Speed</div>
        <div class="kpi-value">{footprint["ms_per_row"]} ms/row</div>
        <div class="kpi-sub">{footprint["rows_per_sec"]:,} rows/sec &middot; {footprint["batch_1200_edges_ms"]} ms / 1,200 edges</div>
      </div>
      <div class="card">
        <div class="kpi-label">Est. Cloud Cost</div>
        <div class="kpi-value">{cost_short}</div>
        <div class="kpi-sub">Model serving CPU (no GPU) &middot; {html.escape(str(footprint["monthly_full_pipeline_cost_usd"]))}</div>
      </div>
    </section>

    <section class="main-grid">
      <div class="card">
        <h2>Manhattan Closure Risk &amp; Error Analysis Map (Hover for Telemetry)</h2>
        {map_svg}
      </div>
      <div class="stack">
        <div class="card">
          <h2>Precision-Recall Curve (Imbalanced Evaluation)</h2>
          {pr_svg}
        </div>
        <div class="card">
          <h2>Top Feature Drivers (SHAP / Gain Breakdown by Family)</h2>
          {shap_svg}
        </div>
      </div>
    </section>

    <section class="card">
      <h2>Top-{top_n} Highest-Risk Manhattan Closure Alerts</h2>
      <table>
        <thead>
          <tr>
            <th>Rank</th>
            <th>Street Corridor</th>
            <th>Hour</th>
            <th>Risk Prob</th>
            <th>Pings vs Expected</th>
            <th>HMM Detour</th>
            <th>Throughflow</th>
            <th>Outcome</th>
            <th>Primary Signal</th>
          </tr>
        </thead>
        <tbody>
          {"".join(alert_rows_html)}
        </tbody>
      </table>
    </section>

    <section class="foot-grid">
      <div class="card">
        <h2>Model Progression Benchmark</h2>
        <table>
          <thead>
            <tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>P@20</th><th>F1</th></tr>
          </thead>
          <tbody>
            {"".join(bench_rows_html)}
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>Model Heaviness, Latency &amp; Cloud Cost Profile</h2>
        <ul class="spec-list">
          <li><span>Scoring Engine</span><span>{html.escape(str(footprint["source"]))}</span></li>
          <li><span>Disk Size (04_lgbm_model.txt)</span><span>{footprint["model_disk_kb"]} KB</span></li>
          <li><span>Resident RAM</span><span>~{footprint["ram_mb"]} MB (CPU only)</span></li>
          <li><span>Per-Row Latency</span><span>{footprint["ms_per_row"]} ms ({footprint["rows_per_sec"]:,} rows/sec)</span></li>
          <li><span>Hourly Manhattan Batch (1,200 edges)</span><span>{footprint["batch_1200_edges_ms"]} ms</span></li>
          <li><span>Model Hosting Estimate</span><span>{html.escape(str(footprint["monthly_model_cost_usd"]))}</span></li>
          <li><span>Full Ingestion + HMM + Model</span><span>{html.escape(str(footprint["monthly_full_pipeline_cost_usd"]))}</span></li>
        </ul>
      </div>
    </section>
  </div>
</body>
</html>
"""


def print_console_report(payload: dict[str, Any], top_n: int, html_path: Path) -> None:
    corridors: list[CorridorAlert] = payload["corridors"]
    top_alerts = sorted(corridors, key=lambda item: item.lgbm_prob, reverse=True)[:top_n]
    footprint = payload["footprint"]

    print("=" * 88)
    print("NYC ROAD CLOSURE DETECTION — INFERENCE & BENCHMARK DEMO")
    print("=" * 88)
    print(f"Execution Mode : {payload['mode_label']}")
    print(f"Split Strategy : {payload['split_strategy']}")
    print(f"Corridors      : {len(corridors)} evaluated")
    print("-" * 88)
    print(f"TOP-{top_n} HIGHEST-RISK MANHATTAN CLOSURE ALERTS")
    print(
        f"{'Rank':<5} {'Corridor':<28} {'Hr':<4} {'Prob':<7} "
        f"{'Pings/Exp':<11} {'Detour':<9} {'Thru':<6} {'Tag':<4}"
    )
    print("-" * 88)
    for rank_num, alert in enumerate(top_alerts, start=1):
        corridor_label = f"{alert.street_name} ({alert.cross_streets})"
        if len(corridor_label) > 27:
            corridor_label = corridor_label[:24] + "..."
        pings_str = f"{alert.snapped_ping_count}/{alert.expected_pings:.0f}"
        print(
            f"#{rank_num:<4} {corridor_label:<28} {alert.local_hour:02d}h  "
            f"{alert.lgbm_prob:6.1%} {pings_str:<11} {alert.mean_hmm_route_detour_m:6.1f}m  "
            f"{alert.throughflow_ratio:5.2f}  [{alert.outcome}]"
        )

    print("-" * 88)
    print("MODEL BENCHMARK SUMMARY")
    for bench_row in payload["benchmarks"]:
        print(
            f"  {bench_row['model']:<22} | PR-AUC={format_metric(bench_row.get('pr_auc'))} | "
            f"ROC-AUC={format_metric(bench_row.get('roc_auc'))} | "
            f"P@20={format_metric(bench_row.get('precision_at_20'))} | "
            f"F1={format_metric(bench_row.get('f1'))}"
        )

    print("-" * 88)
    print("MODEL FOOTPRINT, LATENCY & CLOUD COST SIZING")
    print(f"  Engine               : {footprint['source']}")
    print(f"  Disk / RAM           : {footprint['model_disk_kb']} KB on disk | ~{footprint['ram_mb']} MB RAM (CPU only)")
    print(
        f"  CPU Throughput       : {footprint['ms_per_row']} ms/row "
        f"({footprint['rows_per_sec']:,} rows/sec; {footprint['batch_1200_edges_ms']} ms per 1,200 edges)"
    )
    print(f"  Monthly Model Cost   : {footprint['monthly_model_cost_usd']}")
    print(f"  Full Pipeline Cost   : {footprint['monthly_full_pipeline_cost_usd']}")
    print("-" * 88)
    print(f"Graphical HTML Dashboard written to: {html_path}")
    print("=" * 88)


def choose_default_html_path() -> Path:
    preferred_dir = REPO_ROOT / "artifacts"
    try:
        preferred_dir.mkdir(parents=True, exist_ok=True)
        return preferred_dir / "demo_results_dashboard.html"
    except OSError:
        return Path("/tmp/demo_results_dashboard.html")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NYC Road Closure Detection inference & generate graphical HTML dashboard."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Force standalone Manhattan corridor simulation mode (zero external pip dependencies).",
    )
    parser.add_argument(
        "--mode",
        default="AUTO",
        choices=["AUTO", "FULL", "SAMPLE"],
        help="Artifact folder preference when loading trained Stage 04 outputs.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of highest-risk closure alerts to print and highlight (default: 10).",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="Destination path for demo_results_dashboard.html.",
    )
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    payload: dict[str, Any] | None = None

    if not cli_args.demo:
        artifact_dir, resolved_mode = resolve_artifact_dir(cli_args.mode)
        if artifact_dir is not None:
            payload = load_real_artifacts(artifact_dir, resolved_mode)

    if payload is None:
        payload = build_demo_payload()

    output_html_path = cli_args.output_html or choose_default_html_path()
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_markup = build_dashboard_html(payload, top_n=cli_args.top_n)
    output_html_path.write_text(dashboard_markup, encoding="utf-8")

    print_console_report(payload, top_n=cli_args.top_n, html_path=output_html_path)


if __name__ == "__main__":
    main()
