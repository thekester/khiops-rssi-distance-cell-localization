#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import os
import re
import warnings
from pathlib import Path

import pandas as pd
from khiops.sklearn import KhiopsRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit


def _configure_khiops_env(project_root: Path) -> None:
    local_bin = project_root / ".local_khiops" / "bin"
    os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"


def _distance_label_from_dirname(dirname: str) -> str:
    raw = dirname.strip().lower()
    token = raw[1:] if raw.startswith("d") else raw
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


def _discover_dirs(data_root: Path, include_circulaire: bool) -> list[tuple[str, float, str, Path]]:
    discovered: list[tuple[str, float, str, Path]] = []
    for room_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        room = room_dir.name
        for dist_dir in sorted(p for p in room_dir.iterdir() if p.is_dir()):
            name = dist_dir.name.lower()
            if name.startswith("d") and name.endswith("metres"):
                discovered.append((room, _distance_value_from_dirname(name), "baseline", dist_dir))
        if include_circulaire:
            cir_dir = room_dir / "circulaire"
            if cir_dir.exists() and cir_dir.is_dir():
                for orient_dir in sorted(p for p in cir_dir.iterdir() if p.is_dir()):
                    discovered.append((room, 3.0, orient_dir.name.lower(), orient_dir))
    return discovered


def _load_dataset(data_root: Path, include_circulaire: bool) -> pd.DataFrame:
    discovered = _discover_dirs(data_root, include_circulaire=include_circulaire)
    frames = []
    for room, distance_m, orientation, folder in discovered:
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
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("No valid CSV rows found in dataset")
    return pd.concat(frames, ignore_index=True)


def _make_regressor(params: dict) -> KhiopsRegressor:
    return KhiopsRegressor(
        n_features=params["n_features"],
        n_trees=params["n_trees"],
        n_selected_features=params["n_selected_features"],
        n_evaluated_features=params["n_evaluated_features"],
        auto_sort=params["auto_sort"],
        verbose=False,
    )


def _evaluate_distance_inter_room(data: pd.DataFrame, X: pd.DataFrame, params: dict) -> float:
    maes = []
    for room in sorted(data["room"].unique()):
        test_mask = data["room"] == room
        train_idx = data.index[~test_mask]
        test_idx = data.index[test_mask]
        model = _make_regressor(params)
        model.fit(X.loc[train_idx], data.loc[train_idx, "distance_m"])
        pred = model.predict(X.loc[test_idx])
        maes.append(mean_absolute_error(data.loc[test_idx, "distance_m"], pred))
    return float(pd.Series(maes).mean())


def _evaluate_distance_intra_room(
    data: pd.DataFrame, X: pd.DataFrame, params: dict, test_size: float, random_state: int
) -> float:
    maes = []
    for room in sorted(data["room"].unique()):
        room_df = data[data["room"] == room]
        if room_df["source_file"].nunique() < 2:
            continue
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_pos, test_pos = next(splitter.split(room_df, groups=room_df["source_file"]))
        train_idx = room_df.index[train_pos]
        test_idx = room_df.index[test_pos]
        model = _make_regressor(params)
        model.fit(X.loc[train_idx], data.loc[train_idx, "distance_m"])
        pred = model.predict(X.loc[test_idx])
        maes.append(mean_absolute_error(data.loc[test_idx, "distance_m"], pred))
    return float(pd.Series(maes).mean())


def _evaluate_cell_inter_room(
    data: pd.DataFrame, X: pd.DataFrame, params: dict, cell_w: float, cell_h: float
) -> float:
    maes_m = []
    for room in sorted(data["room"].unique()):
        test_mask = data["room"] == room
        train_idx = data.index[~test_mask]
        test_idx = data.index[test_mask]
        model_x = _make_regressor(params)
        model_y = _make_regressor(params)
        model_x.fit(X.loc[train_idx], data.loc[train_idx, "x_cell"])
        model_y.fit(X.loc[train_idx], data.loc[train_idx, "y_cell"])
        px = pd.Series(model_x.predict(X.loc[test_idx])).round()
        py = pd.Series(model_y.predict(X.loc[test_idx])).round()
        tx = data.loc[test_idx, "x_cell"].reset_index(drop=True)
        ty = data.loc[test_idx, "y_cell"].reset_index(drop=True)
        err_m = (((px - tx) * cell_w) ** 2 + ((py - ty) * cell_h) ** 2) ** 0.5
        maes_m.append(err_m.mean())
    return float(pd.Series(maes_m).mean())


def _parse_int_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _parse_bool_list(value: str) -> list[bool]:
    out: list[bool] = []
    for token in value.split(","):
        t = token.strip().lower()
        if not t:
            continue
        if t in {"1", "true", "yes", "y"}:
            out.append(True)
        elif t in {"0", "false", "no", "n"}:
            out.append(False)
        else:
            raise ValueError(f"Invalid boolean token: {token}")
    return out


def _aggregate_by_source(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return data

    signal_cols = [
        col
        for col in data.columns
        if col
        not in {"room", "source_file", "distance_m", "x_cell", "y_cell", "router_orientation"}
    ]
    if not signal_cols:
        return data

    grouped_rows = []
    group_cols = ["room", "source_file", "distance_m", "x_cell", "y_cell", "router_orientation"]
    for _, g in data.groupby(group_cols, dropna=False):
        row = {k: g.iloc[0][k] for k in group_cols}
        for col in signal_cols:
            series = g[col]
            row[f"{col}_mean"] = float(series.mean())
            row[f"{col}_std"] = float(series.std(ddof=0))
            row[f"{col}_min"] = float(series.min())
            row[f"{col}_max"] = float(series.max())
        row["sample_count"] = int(len(g))
        grouped_rows.append(row)
    return pd.DataFrame(grouped_rows)


def _add_engineered_features(data: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "basic":
        return data

    out = data.copy()
    numeric_cols = out.select_dtypes(include=["number"]).columns.tolist()

    # Common RSSI columns in this dataset
    for col in ["Signal", "Noise", "signal_A1", "signal_A2", "signal_A3"]:
        if col not in out.columns:
            continue
        out[f"{col}_abs"] = out[col].abs()

    if {"Signal", "Noise"}.issubset(out.columns):
        out["snr"] = out["Signal"] - out["Noise"]

    if {"signal_A1", "signal_A2"}.issubset(out.columns):
        out["A1_A2_diff"] = out["signal_A1"] - out["signal_A2"]
    if {"signal_A1", "signal_A3"}.issubset(out.columns):
        out["A1_A3_diff"] = out["signal_A1"] - out["signal_A3"]
    if {"signal_A2", "signal_A3"}.issubset(out.columns):
        out["A2_A3_diff"] = out["signal_A2"] - out["signal_A3"]

    antenna_cols = [c for c in ["signal_A1", "signal_A2", "signal_A3"] if c in out.columns]
    if antenna_cols:
        out["antenna_mean"] = out[antenna_cols].mean(axis=1)
        out["antenna_std"] = out[antenna_cols].std(axis=1, ddof=0)
        out["antenna_range"] = out[antenna_cols].max(axis=1) - out[antenna_cols].min(axis=1)

    # Keep only finite numeric results
    for col in out.select_dtypes(include=["number"]).columns:
        out[col] = out[col].replace([float("inf"), float("-inf")], pd.NA)
    out = out.dropna(axis=0, how="any")
    return out


def main() -> None:
    warnings.filterwarnings("ignore", message=r"Sample datasets location does not exist.*")
    warnings.filterwarnings("ignore", message=r"Khiops ended correctly but there were minor issues:.*")
    warnings.filterwarnings("ignore", message=r"Khiops does not support n_trees > 0 for regression models\..*")
    warnings.filterwarnings("ignore", message=r"There are no informative variables\..*")

    parser = argparse.ArgumentParser(description="Grid-search tuning for Khiops on distance+cell tasks")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--include-circulaire", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-features", default="100,300")
    parser.add_argument("--n-trees", default="0")
    parser.add_argument("--n-selected-features", default="0,50")
    parser.add_argument("--n-evaluated-features", default="0,200")
    parser.add_argument("--auto-sort", default="true,false")
    parser.add_argument(
        "--aggregate",
        choices=["none", "mean_std"],
        default="mean_std",
        help="none=raw rows, mean_std=one row per source_file with statistical summaries",
    )
    parser.add_argument(
        "--feature-set",
        choices=["basic", "engineered"],
        default="basic",
        help="basic is currently best in tuning; engineered adds RSSI-derived features",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cell-width-m", type=float, default=0.25)
    parser.add_argument("--cell-height-m", type=float, default=0.30)
    parser.add_argument("--distance-weight", type=float, default=0.6)
    parser.add_argument("--cell-weight", type=float, default=0.4)
    parser.add_argument(
        "--max-configs",
        type=int,
        default=0,
        help="If > 0, evaluate only the first N grid configurations",
    )
    parser.add_argument("--output-dir", default="outputs/khiops_tuning")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _configure_khiops_env(project_root)
    data = _load_dataset((project_root / args.data_root).resolve(), include_circulaire=args.include_circulaire)
    data = _aggregate_by_source(data, mode=args.aggregate)
    data = _add_engineered_features(data, feature_set=args.feature_set)

    feature_cols = sorted(
        c for c in data.columns if c not in {"room", "source_file", "distance_m", "x_cell", "y_cell"}
    )
    X = data[feature_cols]

    n_trees_values = [0]
    if any(v != 0 for v in _parse_int_list(args.n_trees)):
        print("Info: n_trees > 0 is not supported for KhiopsRegressor. Using n_trees=0.")

    grid = list(
        itertools.product(
            _parse_int_list(args.n_features),
            n_trees_values,
            _parse_int_list(args.n_selected_features),
            _parse_int_list(args.n_evaluated_features),
            _parse_bool_list(args.auto_sort),
        )
    )
    if args.max_configs > 0:
        grid = grid[: args.max_configs]

    rows = []
    total = len(grid)
    for i, (n_features, n_trees, n_selected_features, n_evaluated_features, auto_sort) in enumerate(grid, start=1):
        params = {
            "n_features": n_features,
            "n_trees": n_trees,
            "n_selected_features": n_selected_features,
            "n_evaluated_features": n_evaluated_features,
            "auto_sort": auto_sort,
        }
        print(f"[{i}/{total}] params={params}")
        distance_inter_mae = _evaluate_distance_inter_room(data, X, params)
        distance_intra_mae = _evaluate_distance_intra_room(
            data, X, params, test_size=args.test_size, random_state=args.random_state
        )
        cell_inter_mae_m = _evaluate_cell_inter_room(
            data, X, params, cell_w=args.cell_width_m, cell_h=args.cell_height_m
        )
        # Weighted score to prioritize unseen-room behavior.
        score = args.distance_weight * distance_inter_mae + args.cell_weight * cell_inter_mae_m
        rows.append(
            {
                **params,
                "distance_inter_mae_m": distance_inter_mae,
                "distance_intra_mae_m": distance_intra_mae,
                "cell_inter_mae_pos_m": cell_inter_mae_m,
                "score_lower_is_better": score,
            }
        )

    results = pd.DataFrame(rows).sort_values("score_lower_is_better", ascending=True).reset_index(drop=True)
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "tuning_results.csv"
    txt_path = output_dir / "tuning_summary.txt"
    results.to_csv(csv_path, index=False)

    best = results.iloc[0]
    summary_lines = [
        "Khiops tuning summary",
        "====================",
        f"rows_tested: {len(results)}",
        "",
        "Best params:",
        f"- n_features={int(best['n_features'])}",
        f"- n_trees={int(best['n_trees'])}",
        f"- n_selected_features={int(best['n_selected_features'])}",
        f"- n_evaluated_features={int(best['n_evaluated_features'])}",
        f"- auto_sort={bool(best['auto_sort'])}",
        f"- aggregate={args.aggregate}",
        f"- feature_set={args.feature_set}",
        "",
        "Best metrics:",
        f"- distance_inter_mae_m={best['distance_inter_mae_m']:.4f}",
        f"- distance_intra_mae_m={best['distance_intra_mae_m']:.4f}",
        f"- cell_inter_mae_pos_m={best['cell_inter_mae_pos_m']:.4f}",
        f"- score_lower_is_better={best['score_lower_is_better']:.4f}",
        "",
        f"weights: distance={args.distance_weight}, cell={args.cell_weight}",
        "",
        f"Results CSV: {csv_path}",
    ]
    txt_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Done. Summary: {txt_path}")
    print(f"Results CSV: {csv_path}")


if __name__ == "__main__":
    main()
