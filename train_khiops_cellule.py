#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import warnings
from pathlib import Path
from typing import Sequence

import pandas as pd
from khiops.sklearn import KhiopsRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split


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


def _discover_distance_dirs(
    data_root: Path, include_circulaire: bool
) -> list[tuple[str, float, str, Path]]:
    discovered: list[tuple[str, float, str, Path]] = []
    for room_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        room = room_dir.name
        for dist_dir in sorted(p for p in room_dir.iterdir() if p.is_dir()):
            name = dist_dir.name.lower()
            if not (name.startswith("d") and name.endswith("metres")):
                continue
            distance_m = _distance_value_from_dirname(dist_dir.name)
            discovered.append((room, distance_m, "baseline", dist_dir))
        if include_circulaire:
            cir_dir = room_dir / "circulaire"
            if cir_dir.exists() and cir_dir.is_dir():
                for orient_dir in sorted(p for p in cir_dir.iterdir() if p.is_dir()):
                    orient = orient_dir.name.lower()
                    # Circular captures are fixed at 3m for this dataset.
                    discovered.append((room, 3.0, orient, orient_dir))
    return discovered


def _load_dataset(data_root: Path, include_circulaire: bool) -> pd.DataFrame:
    discovered = _discover_distance_dirs(data_root, include_circulaire=include_circulaire)
    if not discovered:
        raise FileNotFoundError(
            f"No distance folders found under {data_root}. "
            "Expected structure data/<room>/d*metres/*.csv"
        )

    frames = []
    for room, distance_m, orientation, folder in discovered:
        csv_paths = sorted(p for p in folder.glob("*.csv") if p.is_file())
        for csv_path in csv_paths:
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
            frames.append(frame)

    if not frames:
        raise FileNotFoundError("No valid x_y CSV files found in dataset")

    return pd.concat(frames, ignore_index=True)


def _aggregate_by_source(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return data

    key_cols = ["room", "source_file", "distance_m", "router_orientation", "x_cell", "y_cell"]
    numeric_cols = [
        col for col in data.select_dtypes(include=["number"]).columns if col not in {"distance_m", "x_cell", "y_cell"}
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


def _split_indices(
    data: pd.DataFrame,
    split_mode: str,
    test_size: float,
    random_state: int,
    test_rooms: Sequence[str] | None,
) -> tuple[pd.Index, pd.Index, str]:
    if test_rooms:
        rooms = {room.strip() for room in test_rooms if room.strip()}
        if not rooms:
            raise ValueError("Provided --test-rooms but no valid room name found")
        test_mask = data["room"].isin(rooms)
        if not test_mask.any():
            raise ValueError(f"No rows found for --test-rooms={sorted(rooms)}")
        if test_mask.all():
            raise ValueError("All rows are in test rooms; no training data left")
        return data.index[~test_mask], data.index[test_mask], f"holdout_rooms={','.join(sorted(rooms))}"

    if split_mode == "group_room":
        unique_rooms = sorted(data["room"].unique())
        if len(unique_rooms) < 2:
            raise ValueError("group_room split requires at least 2 rooms")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_pos, test_pos = next(splitter.split(data, groups=data["room"]))
        test_rooms_detected = sorted(data.iloc[test_pos]["room"].unique().tolist())
        return data.index[train_pos], data.index[test_pos], f"group_room (test rooms: {test_rooms_detected})"

    train_idx, test_idx = train_test_split(
        data.index, test_size=test_size, random_state=random_state
    )
    return train_idx, test_idx, "random split rows"


def _nearest_int_series(values) -> pd.Series:
    return pd.Series(values).round().astype(int)


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r"Sample datasets location does not exist.*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Khiops ended correctly but there were minor issues:.*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"There are no informative variables\..*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Khiops does not support n_trees > 0 for regression models\..*",
    )

    parser = argparse.ArgumentParser(
        description="Train Khiops models to predict IoT cell coordinates (x,y)"
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--include-circulaire",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include data/<room>/circulaire/{front,back,left,right} as 3m captures",
    )
    parser.add_argument(
        "--aggregate",
        choices=["none", "mean_std"],
        default="mean_std",
        help="mean_std is the best-performing mode in current tuning runs",
    )
    parser.add_argument(
        "--use-distance-feature",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use known router->board distance d as input feature",
    )
    parser.add_argument(
        "--split-mode",
        choices=["group_room", "random"],
        default="group_room",
        help="group_room tests on unseen rooms",
    )
    parser.add_argument(
        "--test-rooms",
        default="",
        help="Comma-separated room names to force as test set (ex: E101)",
    )
    parser.add_argument(
        "--rooms",
        default="",
        help="Optional comma-separated room filter (ex: E101 or D005,E101)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cell-width-m", type=float, default=0.25)
    parser.add_argument("--cell-height-m", type=float, default=0.30)
    parser.add_argument("--output-dir", default="outputs/khiops_cellule")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _configure_khiops_env(project_root)

    data_root = (project_root / args.data_root).resolve()
    data = _load_dataset(data_root, include_circulaire=args.include_circulaire)
    data = _aggregate_by_source(data, mode=args.aggregate)
    if args.rooms.strip():
        allowed_rooms = {room.strip() for room in args.rooms.split(",") if room.strip()}
        data = data[data["room"].isin(allowed_rooms)].copy()
        if data.empty:
            raise ValueError(f"No data left after --rooms filter: {sorted(allowed_rooms)}")

    feature_cols = [
        col
        for col in data.columns
        if col
        not in {"room", "x_cell", "y_cell", "source_file", "distance_m"}
    ]
    if args.use_distance_feature:
        feature_cols.append("distance_m")
    # Stable order for reproducibility
    feature_cols = sorted(set(feature_cols))

    X = data[feature_cols]
    yx = data["x_cell"]
    yy = data["y_cell"]

    test_rooms = [room for room in args.test_rooms.split(",") if room.strip()]
    train_idx, test_idx, split_desc = _split_indices(
        data=data,
        split_mode=args.split_mode,
        test_size=args.test_size,
        random_state=args.random_state,
        test_rooms=test_rooms,
    )

    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    yx_train, yx_test = yx.loc[train_idx], yx.loc[test_idx]
    yy_train, yy_test = yy.loc[train_idx], yy.loc[test_idx]

    model_x = KhiopsRegressor(verbose=False)
    model_y = KhiopsRegressor(verbose=False)
    model_x.fit(X_train, yx_train)
    model_y.fit(X_train, yy_train)

    pred_x = _nearest_int_series(model_x.predict(X_test))
    pred_y = _nearest_int_series(model_y.predict(X_test))

    true_x = pd.Series(yx_test.values).astype(int)
    true_y = pd.Series(yy_test.values).astype(int)

    abs_err_x = (pred_x - true_x).abs()
    abs_err_y = (pred_y - true_y).abs()
    err_cell_euclid = ((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2) ** 0.5

    err_meter_x = abs_err_x * args.cell_width_m
    err_meter_y = abs_err_y * args.cell_height_m
    err_meter_euclid = (
        ((pred_x - true_x) * args.cell_width_m) ** 2
        + ((pred_y - true_y) * args.cell_height_m) ** 2
    ) ** 0.5

    exact_cell_accuracy = ((pred_x == true_x) & (pred_y == true_y)).mean() * 100.0
    within_1_cell = (err_cell_euclid <= 1.0).mean() * 100.0
    mae_x_cells = mean_absolute_error(true_x, pred_x)
    mae_y_cells = mean_absolute_error(true_y, pred_y)
    mae_cell_euclid = err_cell_euclid.mean()
    mae_position_m = err_meter_euclid.mean()

    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_sample = pd.DataFrame(
        {
            "room": data.loc[test_idx, "room"].values,
            "source_file": data.loc[test_idx, "source_file"].values,
            "distance_m": data.loc[test_idx, "distance_m"].values,
            "router_orientation": data.loc[test_idx, "router_orientation"].values,
            "x_true": true_x.values,
            "y_true": true_y.values,
            "x_pred": pred_x.values,
            "y_pred": pred_y.values,
            "abs_err_x_cells": abs_err_x.values,
            "abs_err_y_cells": abs_err_y.values,
            "err_cell_euclid": err_cell_euclid.values,
            "err_position_m": err_meter_euclid.values,
        }
    )
    per_sample_path = output_dir / "cell_predictions.csv"
    per_sample.to_csv(per_sample_path, index=False)

    summary_lines = [
        "Khiops cell prediction evaluation",
        "================================",
        f"split: {split_desc}",
        f"rows_total: {len(data)}",
        f"rows_train: {len(train_idx)}",
        f"rows_test: {len(test_idx)}",
        f"aggregate: {args.aggregate}",
        f"rooms: {sorted(data['room'].unique().tolist())}",
        f"features_used: {feature_cols}",
        "",
        "Cell-level metrics",
        f"exact_cell_accuracy_percent: {exact_cell_accuracy:.2f}",
        f"within_1_cell_percent: {within_1_cell:.2f}",
        f"mae_x_cells: {mae_x_cells:.4f}",
        f"mae_y_cells: {mae_y_cells:.4f}",
        f"mae_cell_euclid: {mae_cell_euclid:.4f}",
        "",
        "Position metrics (meters on board plane)",
        f"cell_width_m: {args.cell_width_m}",
        f"cell_height_m: {args.cell_height_m}",
        f"mae_position_m: {mae_position_m:.4f}",
        f"mae_x_m: {err_meter_x.mean():.4f}",
        f"mae_y_m: {err_meter_y.mean():.4f}",
    ]
    summary_path = output_dir / "cell_metrics.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(
        "Cell model trained. "
        f"Exact={exact_cell_accuracy:.1f}% "
        f"MAE_cell={mae_cell_euclid:.3f} "
        f"MAE_pos={mae_position_m:.3f}m"
    )
    print(f"Summary: {summary_path}")
    print(f"Per-sample predictions: {per_sample_path}")


if __name__ == "__main__":
    main()
