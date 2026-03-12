#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from khiops.sklearn import KhiopsRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def _configure_khiops_env(project_root: Path) -> None:
    local_bin = project_root / ".local_khiops" / "bin"
    os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"


def _distance_label_from_dirname(dirname: str) -> str:
    raw = dirname.strip().lower()
    token = raw
    if token.startswith("d"):
        token = token[1:]
    token = token.removesuffix("metres").removesuffix("metre")
    words_to_digits = {
        "zero": "0",
        "un": "1",
        "deux": "2",
        "trois": "3",
        "quatre": "4",
        "cinq": "5",
        "six": "6",
        "sept": "7",
        "huit": "8",
        "neuf": "9",
        "dix": "10",
    }
    digit = words_to_digits.get(token, token)
    return f"{digit}m"


def _distance_value_from_dirname(dirname: str) -> float:
    label = _distance_label_from_dirname(dirname)
    return float(label[:-1])


def _parse_cell_xy_from_filename(file_name: str) -> tuple[int | None, int | None]:
    stem = Path(file_name).stem
    match = re.match(r"^\s*(-?\d+)_(-?\d+)\s*$", stem)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


CONTEXT_METADATA_COLS = {
    "capture_group",
    "campaign_id",
    "door_state",
    "window_state",
    "person_motion",
    "layout_variant",
    "elevation_m",
    "pc_right_rj45_distance_m",
}


E102_CAMPAIGN_BASE: dict[str, dict[str, Any]] = {
    "exp1": {
        "distance_m": 4.0,
        "router_orientation": "back_right",
        "capture_group": "campaign",
        "campaign_id": "E102_exp1",
        "elevation_m": 0.0,
        "pc_right_rj45_distance_m": 1.25,
    },
    "exp2": {
        "distance_m": 4.0,
        "router_orientation": "front_right",
        "capture_group": "campaign",
        "campaign_id": "E102_exp2",
        "elevation_m": 0.0,
        "pc_right_rj45_distance_m": 1.25,
    },
    "exp3": {
        "distance_m": 4.0,
        "router_orientation": "front_left",
        "capture_group": "campaign",
        "campaign_id": "E102_exp3",
        "elevation_m": 0.0,
        "pc_right_rj45_distance_m": 1.25,
    },
    "exp4": {
        "distance_m": 4.0,
        "router_orientation": "back_left",
        "capture_group": "campaign",
        "campaign_id": "E102_exp4",
        "elevation_m": 0.0,
        "pc_right_rj45_distance_m": 1.25,
    },
    "exp5": {
        "distance_m": 4.0,
        "router_orientation": "front",
        "capture_group": "elevation",
        "campaign_id": "E102_exp5_floor",
        "elevation_m": 0.0,
        "pc_right_rj45_distance_m": 1.25,
    },
    "exp6": {
        "distance_m": 4.0,
        "router_orientation": "front",
        "capture_group": "elevation",
        "campaign_id": "E102_exp6_raised",
        "elevation_m": 1.5,
        "pc_right_rj45_distance_m": 1.25,
    },
}
E102_CAMPAIGN_IDS = sorted(v["campaign_id"] for v in E102_CAMPAIGN_BASE.values())


E102_LINE_CONTEXT: dict[str, dict[int, dict[str, str]]] = {
    "exp1": {
        0: {
            "door_state": "open",
            "window_state": "two_open",
            "person_motion": "present_back",
            "layout_variant": "exp1_default_layout",
        },
        1: {
            "door_state": "unknown",
            "window_state": "closed",
            "person_motion": "pass_front",
            "layout_variant": "exp1_default_layout",
        },
        2: {
            "door_state": "closed",
            "window_state": "closed",
            "person_motion": "none",
            "layout_variant": "exp1_modified_layout_a",
        },
        3: {
            "door_state": "closed",
            "window_state": "one_closed_one_half_open_right",
            "person_motion": "none",
            "layout_variant": "exp1_modified_layout_b",
        },
        4: {
            "door_state": "open",
            "window_state": "one_closed_one_half_open",
            "person_motion": "pass_front",
            "layout_variant": "exp1_modified_layout_b",
        },
    },
    "exp2": {
        0: {
            "door_state": "unknown",
            "window_state": "one_closed_one_half_open",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        1: {
            "door_state": "unknown",
            "window_state": "one_closed_one_half_open",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        2: {
            "door_state": "unknown",
            "window_state": "one_closed_one_half_open",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        3: {
            "door_state": "unknown",
            "window_state": "one_closed_one_half_open",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        4: {
            "door_state": "unknown",
            "window_state": "one_closed_one_half_open",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
    },
    "exp3": {
        0: {
            "door_state": "open",
            "window_state": "unknown",
            "person_motion": "unknown",
            "layout_variant": "unknown",
        },
        1: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "unknown",
            "layout_variant": "unknown",
        },
        2: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "unknown",
            "layout_variant": "unknown",
        },
        3: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        4: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "unknown",
            "layout_variant": "unknown",
        },
    },
    "exp4": {
        0: {
            "door_state": "open",
            "window_state": "unknown",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        1: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        2: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        3: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
        4: {
            "door_state": "closed",
            "window_state": "unknown",
            "person_motion": "pass_front",
            "layout_variant": "unknown",
        },
    },
    "exp5": {
        0: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "floor"},
        1: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "floor"},
        2: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "floor"},
        3: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "floor"},
        4: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "floor"},
    },
    "exp6": {
        0: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "raised_1p5m"},
        1: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "raised_1p5m"},
        2: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "raised_1p5m"},
        3: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "raised_1p5m"},
        4: {"door_state": "unknown", "window_state": "unknown", "person_motion": "unknown", "layout_variant": "raised_1p5m"},
    },
}


def _discover_capture_dirs(
    data_root: Path, include_circulaire: bool, include_e102_campaigns: bool
) -> list[dict[str, Any]]:
    discovered: list[dict[str, Any]] = []
    for room_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        room = room_dir.name
        for dist_dir in sorted(p for p in room_dir.iterdir() if p.is_dir()):
            name = dist_dir.name.lower()
            if not (name.startswith("d") and name.endswith("metres")):
                continue
            distance_m = _distance_value_from_dirname(dist_dir.name)
            discovered.append(
                {
                    "room": room,
                    "distance_m": distance_m,
                    "router_orientation": "baseline",
                    "folder": dist_dir,
                    "capture_group": "distance",
                    "campaign_id": f"{room}_{name}",
                    "elevation_m": 0.0,
                    "pc_right_rj45_distance_m": None,
                    "campaign_key": None,
                }
            )
        if include_circulaire:
            cir_dir = room_dir / "circulaire"
            if cir_dir.exists() and cir_dir.is_dir():
                for orient_dir in sorted(p for p in cir_dir.iterdir() if p.is_dir()):
                    discovered.append(
                        {
                            "room": room,
                            "distance_m": 3.0,
                            "router_orientation": orient_dir.name.lower(),
                            "folder": orient_dir,
                            "capture_group": "circulaire",
                            "campaign_id": f"{room}_circulaire_{orient_dir.name.lower()}",
                            "elevation_m": 0.0,
                            "pc_right_rj45_distance_m": None,
                            "campaign_key": None,
                        }
                    )
        if include_e102_campaigns and room == "E102":
            for exp_name in ("exp1", "exp2", "exp3", "exp4"):
                folder = room_dir / exp_name
                if folder.exists() and folder.is_dir() and exp_name in E102_CAMPAIGN_BASE:
                    discovered.append(
                        {
                            "room": room,
                            "folder": folder,
                            "campaign_key": exp_name,
                            **E102_CAMPAIGN_BASE[exp_name],
                        }
                    )
            elevation_dir = room_dir / "elevation"
            for exp_name in ("exp5", "exp6"):
                folder = elevation_dir / exp_name
                if folder.exists() and folder.is_dir() and exp_name in E102_CAMPAIGN_BASE:
                    discovered.append(
                        {
                            "room": room,
                            "folder": folder,
                            "campaign_key": exp_name,
                            **E102_CAMPAIGN_BASE[exp_name],
                        }
                    )
    return discovered


def _line_context_for_campaign(campaign_key: str | None, x_cell: int) -> dict[str, str]:
    if campaign_key is None:
        return {
            "door_state": "unknown",
            "window_state": "unknown",
            "person_motion": "unknown",
            "layout_variant": "unknown",
        }
    by_line = E102_LINE_CONTEXT.get(campaign_key, {})
    return by_line.get(
        x_cell,
        {
            "door_state": "unknown",
            "window_state": "unknown",
            "person_motion": "unknown",
            "layout_variant": "unknown",
        },
    )


def _load_dataset(
    data_root: Path,
    include_circulaire: bool,
    include_e102_campaigns: bool,
) -> pd.DataFrame:
    discovered = _discover_capture_dirs(
        data_root,
        include_circulaire=include_circulaire,
        include_e102_campaigns=include_e102_campaigns,
    )
    if not discovered:
        raise FileNotFoundError("No distance folders found")
    frames = []
    for item in discovered:
        room = str(item["room"])
        distance_m = float(item["distance_m"])
        orientation = str(item["router_orientation"])
        folder = Path(item["folder"])
        campaign_id = str(item["campaign_id"])
        capture_group = str(item["capture_group"])
        elevation_m = float(item["elevation_m"])
        pc_right_dist = item["pc_right_rj45_distance_m"]
        campaign_key = item["campaign_key"]
        for csv_path in sorted(p for p in folder.glob("*.csv") if p.is_file()):
            x_cell, y_cell = _parse_cell_xy_from_filename(csv_path.name)
            if x_cell is None or y_cell is None:
                continue
            frame = pd.read_csv(csv_path)
            frame["room"] = room
            frame["distance_m"] = distance_m
            frame["router_orientation"] = orientation
            frame["x_cell"] = x_cell
            frame["y_cell"] = y_cell
            frame["source_file"] = csv_path.name
            frame["capture_group"] = capture_group
            frame["campaign_id"] = campaign_id
            frame["elevation_m"] = elevation_m
            frame["pc_right_rj45_distance_m"] = pc_right_dist
            line_ctx = _line_context_for_campaign(campaign_key=campaign_key, x_cell=x_cell)
            frame["door_state"] = line_ctx["door_state"]
            frame["window_state"] = line_ctx["window_state"]
            frame["person_motion"] = line_ctx["person_motion"]
            frame["layout_variant"] = line_ctx["layout_variant"]
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("No valid x_y CSV files found")
    return pd.concat(frames, ignore_index=True)


def _aggregate_by_source(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return data
    key_cols = [
        "room",
        "source_file",
        "distance_m",
        "router_orientation",
        "x_cell",
        "y_cell",
        "capture_group",
        "campaign_id",
        "door_state",
        "window_state",
        "person_motion",
        "layout_variant",
        "elevation_m",
        "pc_right_rj45_distance_m",
    ]
    numeric_excluded = set(key_cols)
    numeric_cols = [
        col for col in data.select_dtypes(include=["number"]).columns if col not in numeric_excluded
    ]
    rows = []
    for _, g in data.groupby(key_cols, dropna=False):
        row = {k: g.iloc[0][k] for k in key_cols}
        for col in numeric_cols:
            row[f"{col}_mean"] = float(g[col].mean())
            row[f"{col}_std"] = float(g[col].std(ddof=0))
            row[f"{col}_min"] = float(g[col].min())
            row[f"{col}_max"] = float(g[col].max())
        row["sample_count"] = int(len(g))
        rows.append(row)
    return pd.DataFrame(rows)


def _evaluate_cell_once(
    data: pd.DataFrame,
    test_size: float,
    random_state: int,
    cell_width_m: float,
    cell_height_m: float,
    use_context_features: bool,
) -> dict[str, float]:
    excluded = {"room", "x_cell", "y_cell", "source_file", "distance_m"}
    if not use_context_features:
        excluded |= CONTEXT_METADATA_COLS
    feature_cols = [c for c in data.columns if c not in excluded]
    feature_cols.append("distance_m")
    feature_cols = sorted(set(feature_cols))

    X = data[feature_cols]
    yx = data["x_cell"]
    yy = data["y_cell"]

    train_idx, test_idx = train_test_split(
        data.index, test_size=test_size, random_state=random_state
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    yx_train, yx_test = yx.loc[train_idx], yx.loc[test_idx]
    yy_train, yy_test = yy.loc[train_idx], yy.loc[test_idx]

    model_x = KhiopsRegressor(verbose=False)
    model_y = KhiopsRegressor(verbose=False)
    model_x.fit(X_train, yx_train)
    model_y.fit(X_train, yy_train)

    pred_x = pd.Series(model_x.predict(X_test)).round().astype(int)
    pred_y = pd.Series(model_y.predict(X_test)).round().astype(int)
    true_x = pd.Series(yx_test.values).astype(int)
    true_y = pd.Series(yy_test.values).astype(int)

    abs_err_x = (pred_x - true_x).abs()
    abs_err_y = (pred_y - true_y).abs()
    err_cell_euclid = ((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2) ** 0.5
    err_meter_euclid = (
        ((pred_x - true_x) * cell_width_m) ** 2
        + ((pred_y - true_y) * cell_height_m) ** 2
    ) ** 0.5

    return {
        "rows_total": float(len(data)),
        "rows_train": float(len(train_idx)),
        "rows_test": float(len(test_idx)),
        "exact_cell_accuracy_percent": float(((pred_x == true_x) & (pred_y == true_y)).mean() * 100.0),
        "within_1_cell_percent": float((err_cell_euclid <= 1.0).mean() * 100.0),
        "mae_x_cells": float(mean_absolute_error(true_x, pred_x)),
        "mae_y_cells": float(mean_absolute_error(true_y, pred_y)),
        "mae_cell_euclid": float(err_cell_euclid.mean()),
        "mae_position_m": float(err_meter_euclid.mean()),
        "mae_x_m": float((abs_err_x * cell_width_m).mean()),
        "mae_y_m": float((abs_err_y * cell_height_m).mean()),
    }


def _evaluate_cell_with_indices(
    data: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
    cell_width_m: float,
    cell_height_m: float,
    use_context_features: bool,
) -> dict[str, float]:
    if len(train_idx) == 0:
        raise ValueError("Empty train set for evaluation")
    if len(test_idx) == 0:
        raise ValueError("Empty test set for evaluation")

    excluded = {"room", "x_cell", "y_cell", "source_file", "distance_m"}
    if not use_context_features:
        excluded |= CONTEXT_METADATA_COLS
    feature_cols = [c for c in data.columns if c not in excluded]
    feature_cols.append("distance_m")
    feature_cols = sorted(set(feature_cols))

    X = data[feature_cols]
    yx = data["x_cell"]
    yy = data["y_cell"]

    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    yx_train, yx_test = yx.loc[train_idx], yx.loc[test_idx]
    yy_train, yy_test = yy.loc[train_idx], yy.loc[test_idx]

    model_x = KhiopsRegressor(verbose=False)
    model_y = KhiopsRegressor(verbose=False)
    model_x.fit(X_train, yx_train)
    model_y.fit(X_train, yy_train)

    pred_x = pd.Series(model_x.predict(X_test)).round().astype(int)
    pred_y = pd.Series(model_y.predict(X_test)).round().astype(int)
    true_x = pd.Series(yx_test.values).astype(int)
    true_y = pd.Series(yy_test.values).astype(int)

    abs_err_x = (pred_x - true_x).abs()
    abs_err_y = (pred_y - true_y).abs()
    err_cell_euclid = ((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2) ** 0.5
    err_meter_euclid = (
        ((pred_x - true_x) * cell_width_m) ** 2
        + ((pred_y - true_y) * cell_height_m) ** 2
    ) ** 0.5

    return {
        "rows_total": float(len(data)),
        "rows_train": float(len(train_idx)),
        "rows_test": float(len(test_idx)),
        "exact_cell_accuracy_percent": float(((pred_x == true_x) & (pred_y == true_y)).mean() * 100.0),
        "within_1_cell_percent": float((err_cell_euclid <= 1.0).mean() * 100.0),
        "mae_x_cells": float(mean_absolute_error(true_x, pred_x)),
        "mae_y_cells": float(mean_absolute_error(true_y, pred_y)),
        "mae_cell_euclid": float(err_cell_euclid.mean()),
        "mae_position_m": float(err_meter_euclid.mean()),
        "mae_x_m": float((abs_err_x * cell_width_m).mean()),
        "mae_y_m": float((abs_err_y * cell_height_m).mean()),
    }


def _run_e102_campaign_generalization(
    data: pd.DataFrame,
    seeds: list[int],
    cell_width_m: float,
    cell_height_m: float,
    use_context_features: bool,
) -> pd.DataFrame:
    e102_mask = (data["room"] == "E102") & data["campaign_id"].isin(E102_CAMPAIGN_IDS)
    non_e102_mask = data["room"] != "E102"
    if not e102_mask.any():
        raise ValueError("No E102 campaign rows found for e102_campaign_generalization mode")
    if not non_e102_mask.any():
        raise ValueError("No non-E102 rows found: need other rooms for zero-shot baseline")

    rows: list[dict[str, float | int | str]] = []
    campaigns = sorted(data.loc[e102_mask, "campaign_id"].unique().tolist())
    for seed in seeds:
        for campaign_id in campaigns:
            test_mask = (data["room"] == "E102") & (data["campaign_id"] == campaign_id)
            if not test_mask.any():
                continue

            train_zero_shot = non_e102_mask
            zero_metrics = _evaluate_cell_with_indices(
                data=data,
                train_idx=data.index[train_zero_shot],
                test_idx=data.index[test_mask],
                cell_width_m=cell_width_m,
                cell_height_m=cell_height_m,
                use_context_features=use_context_features,
            )
            rows.append(
                {
                    "scenario": "zero_shot_no_e102",
                    "seed": seed,
                    "holdout_campaign": campaign_id,
                    **zero_metrics,
                }
            )

            train_with_other_e102 = non_e102_mask | (e102_mask & (~test_mask))
            loo_metrics = _evaluate_cell_with_indices(
                data=data,
                train_idx=data.index[train_with_other_e102],
                test_idx=data.index[test_mask],
                cell_width_m=cell_width_m,
                cell_height_m=cell_height_m,
                use_context_features=use_context_features,
            )
            rows.append(
                {
                    "scenario": "with_e102_loo_campaign",
                    "seed": seed,
                    "holdout_campaign": campaign_id,
                    **loo_metrics,
                }
            )
    return pd.DataFrame(rows)


def _summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metric": cols,
            "mean": [df[c].mean() for c in cols],
            "std": [df[c].std(ddof=1) for c in cols],
        }
    )


def main() -> None:
    warnings.filterwarnings("ignore", message=r"Sample datasets location does not exist.*")
    warnings.filterwarnings("ignore", message=r"Khiops ended correctly but there were minor issues:.*")
    warnings.filterwarnings("ignore", message=r"There are no informative variables\..*")
    warnings.filterwarnings("ignore", message=r"Khiops does not support n_trees > 0 for regression models\..*")
    warnings.filterwarnings(
        "ignore",
        message=r"The behavior of DataFrame concatenation with empty or all-NA entries is deprecated\..*",
    )

    parser = argparse.ArgumentParser(description="Multi-seed evaluation for cell prediction")
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--evaluation-mode",
        choices=["circulaire_compare", "e102_campaign_generalization"],
        default="circulaire_compare",
    )
    parser.add_argument("--aggregate", choices=["none", "mean_std"], default="mean_std")
    parser.add_argument(
        "--include-e102-campaigns",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-context-features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cell-width-m", type=float, default=0.25)
    parser.add_argument("--cell-height-m", type=float, default=0.30)
    parser.add_argument("--output-dir", default="outputs/compare_circulaire/multiseed")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _configure_khiops_env(project_root)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_dir = (project_root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.evaluation_mode == "circulaire_compare":
        all_rows = []
        for include_circulaire, label in [(True, "with_circulaire"), (False, "without_circulaire")]:
            data = _load_dataset(
                (project_root / args.data_root).resolve(),
                include_circulaire=include_circulaire,
                include_e102_campaigns=args.include_e102_campaigns,
            )
            data = _aggregate_by_source(data, mode=args.aggregate)
            for seed in seeds:
                print(f"{label} seed={seed}")
                metrics = _evaluate_cell_once(
                    data=data,
                    test_size=args.test_size,
                    random_state=seed,
                    cell_width_m=args.cell_width_m,
                    cell_height_m=args.cell_height_m,
                    use_context_features=args.use_context_features,
                )
                all_rows.append({"scenario": label, "seed": seed, **metrics})
        all_df = pd.DataFrame(all_rows)
    else:
        data = _load_dataset(
            (project_root / args.data_root).resolve(),
            include_circulaire=True,
            include_e102_campaigns=args.include_e102_campaigns,
        )
        data = _aggregate_by_source(data, mode=args.aggregate)
        print("e102_campaign_generalization")
        all_df = _run_e102_campaign_generalization(
            data=data,
            seeds=seeds,
            cell_width_m=args.cell_width_m,
            cell_height_m=args.cell_height_m,
            use_context_features=args.use_context_features,
        )
    all_csv = out_dir / "multiseed_runs.csv"
    all_df.to_csv(all_csv, index=False)

    metric_cols = [
        "exact_cell_accuracy_percent",
        "within_1_cell_percent",
        "mae_cell_euclid",
        "mae_position_m",
    ]
    if args.evaluation_mode == "circulaire_compare":
        with_df = all_df[all_df["scenario"] == "with_circulaire"]
        without_df = all_df[all_df["scenario"] == "without_circulaire"]
        with_summary = _summary(with_df, metric_cols).rename(columns={"mean": "with_mean", "std": "with_std"})
        without_summary = _summary(without_df, metric_cols).rename(columns={"mean": "without_mean", "std": "without_std"})
        merged = with_summary.merge(without_summary, on="metric")
        merged["delta_mean_with_minus_without"] = merged["with_mean"] - merged["without_mean"]
    else:
        zero_df = all_df[all_df["scenario"] == "zero_shot_no_e102"]
        with_e102_df = all_df[all_df["scenario"] == "with_e102_loo_campaign"]
        zero_summary = _summary(zero_df, metric_cols).rename(columns={"mean": "zero_shot_mean", "std": "zero_shot_std"})
        with_e102_summary = _summary(with_e102_df, metric_cols).rename(
            columns={"mean": "with_e102_mean", "std": "with_e102_std"}
        )
        merged = zero_summary.merge(with_e102_summary, on="metric")
        merged["delta_mean_with_e102_minus_zero_shot"] = merged["with_e102_mean"] - merged["zero_shot_mean"]
    summary_csv = out_dir / "multiseed_summary.csv"
    merged.to_csv(summary_csv, index=False)

    txt_lines = [
        "Circulaire Multi-seed Comparison (Cell Prediction)",
        "==================================================",
        f"evaluation_mode={args.evaluation_mode}",
        f"aggregate={args.aggregate}",
        f"include_e102_campaigns={args.include_e102_campaigns}",
        f"use_context_features={args.use_context_features}",
        f"seeds={seeds}",
        f"test_size={args.test_size}",
        "",
        merged.to_string(index=False),
        "",
        f"Runs CSV: {all_csv}",
        f"Summary CSV: {summary_csv}",
    ]
    summary_txt = out_dir / "multiseed_summary.txt"
    summary_txt.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    print(f"Done. Summary: {summary_txt}")
    print(f"Runs CSV: {all_csv}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
