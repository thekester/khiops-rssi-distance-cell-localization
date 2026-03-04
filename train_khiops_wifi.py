#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from pathlib import Path
from typing import Sequence

import pandas as pd
from khiops.sklearn import KhiopsClassifier, KhiopsRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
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


def _parse_cell_xy_from_filename(file_name: str) -> tuple[float | None, float | None]:
    stem = Path(file_name).stem
    match = re.match(r"^\s*(-?\d+)_(-?\d+)\s*$", stem)
    if not match:
        return None, None
    return float(match.group(1)), float(match.group(2))


def _discover_distance_dirs(
    data_root: Path, include_circulaire: bool
) -> list[tuple[str, str, float, str, Path]]:
    discovered: list[tuple[str, str, float, str, Path]] = []
    for room_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        room = room_dir.name
        for dist_dir in sorted(p for p in room_dir.iterdir() if p.is_dir()):
            name = dist_dir.name.lower()
            if not (name.startswith("d") and name.endswith("metres")):
                continue
            distance = _distance_label_from_dirname(dist_dir.name)
            distance_m = _distance_value_from_dirname(dist_dir.name)
            discovered.append((room, distance, distance_m, "baseline", dist_dir))
        if include_circulaire:
            cir_dir = room_dir / "circulaire"
            if cir_dir.exists() and cir_dir.is_dir():
                for orient_dir in sorted(p for p in cir_dir.iterdir() if p.is_dir()):
                    orient = orient_dir.name.lower()
                    # Circular captures are currently at 3m (as described in dataset notes)
                    discovered.append((room, "3m", 3.0, orient, orient_dir))
    return discovered


def _load_dataset(data_root: Path, include_circulaire: bool) -> pd.DataFrame:
    discovered = _discover_distance_dirs(data_root, include_circulaire=include_circulaire)
    if not discovered:
        raise FileNotFoundError(
            f"No distance folders found under {data_root}. "
            "Expected structure data/<room>/d*metres/*.csv"
        )

    frames = []
    for room, distance, distance_m, orientation, folder in discovered:
        csv_paths = sorted(p for p in folder.glob("*.csv") if p.is_file())
        if not csv_paths:
            continue
        for csv_path in csv_paths:
            frame = pd.read_csv(csv_path)
            x_cell, y_cell = _parse_cell_xy_from_filename(csv_path.name)
            frame["room"] = room
            frame["distance"] = distance
            frame["distance_m"] = distance_m
            frame["router_orientation"] = orientation
            frame["x_cell"] = x_cell
            frame["y_cell"] = y_cell
            frame["source_file"] = csv_path.name
            frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No CSV files found under distance folders in {data_root}")

    return pd.concat(frames, ignore_index=True)


def _aggregate_by_source(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return data

    key_cols = ["room", "source_file", "distance", "distance_m", "router_orientation", "x_cell", "y_cell"]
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


def _extract_top_variables(report_json: dict, top_n: int = 5) -> list[dict]:
    stats = report_json.get("preparationReport", {}).get("variablesStatistics", [])

    def rank_key(item: dict) -> int:
        rank = str(item.get("rank", "R9999"))
        match = re.search(r"(\d+)", rank)
        return int(match.group(1)) if match else 9999

    ranked = sorted(stats, key=rank_key)
    return ranked[:top_n]


def _split_indices(
    data: pd.DataFrame,
    target: pd.Series | None,
    split_mode: str,
    test_size: float,
    random_state: int,
    test_rooms: Sequence[str] | None,
    stratify: bool,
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
        return (
            data.index[~test_mask],
            data.index[test_mask],
            f"holdout_rooms={','.join(sorted(rooms))}",
        )

    if split_mode == "group_room":
        unique_rooms = sorted(data["room"].unique())
        if len(unique_rooms) < 2:
            raise ValueError(
                "group_room split requires at least 2 rooms. "
                "Use --split-mode random or add more rooms."
            )
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_pos, test_pos = next(splitter.split(data, target, groups=data["room"]))
        return (
            data.index[train_pos],
            data.index[test_pos],
            f"group_room (test rooms: {sorted(data.iloc[test_pos]['room'].unique())})",
        )

    stratify_target = target if stratify else None
    train_pos, test_pos = train_test_split(
        data.index, test_size=test_size, random_state=random_state, stratify=stratify_target
    )
    return train_pos, test_pos, "random split rows"


def _evaluate_regression_split(
    X: pd.DataFrame, y: pd.Series, train_idx: pd.Index, test_idx: pd.Index
) -> tuple[float, float, float, float]:
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    model = KhiopsRegressor(verbose=False)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    within_1m = ((abs(y_test - y_pred) <= 1.0).mean()) * 100.0
    return mae, rmse, r2, within_1m


def _run_benchmark_generalization(
    data: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    rooms = sorted(data["room"].unique().tolist())
    results: list[dict] = []

    # Intra-room: train/test on same room (split by source_file to reduce leakage)
    for room in rooms:
        room_mask = data["room"] == room
        room_df = data.loc[room_mask]
        if room_df["source_file"].nunique() < 2:
            continue
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=args.test_size, random_state=args.random_state
        )
        train_pos, test_pos = next(splitter.split(room_df, groups=room_df["source_file"]))
        train_idx = room_df.index[train_pos]
        test_idx = room_df.index[test_pos]
        mae, rmse, r2, within_1m = _evaluate_regression_split(X, y, train_idx, test_idx)
        results.append(
            {
                "evaluation": "intra_room",
                "test_room": room,
                "train_rooms": room,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "mae_m": mae,
                "rmse_m": rmse,
                "r2": r2,
                "within_1m_percent": within_1m,
            }
        )

    # Inter-room: train on other rooms, test on unseen room
    for room in rooms:
        test_mask = data["room"] == room
        train_idx = data.index[~test_mask]
        test_idx = data.index[test_mask]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        mae, rmse, r2, within_1m = _evaluate_regression_split(X, y, train_idx, test_idx)
        train_rooms = sorted(data.loc[~test_mask, "room"].unique().tolist())
        results.append(
            {
                "evaluation": "inter_room",
                "test_room": room,
                "train_rooms": ",".join(train_rooms),
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "mae_m": mae,
                "rmse_m": rmse,
                "r2": r2,
                "within_1m_percent": within_1m,
            }
        )

    if not results:
        raise ValueError("No benchmark result produced. Check dataset and split settings.")

    results_df = pd.DataFrame(results)
    csv_path = output_dir / "generalization_benchmark.csv"
    results_df.to_csv(csv_path, index=False)

    summary_lines = [
        "Generalization benchmark",
        "========================",
        f"rows: {len(data)}",
        f"rooms: {rooms}",
        f"distances: {sorted(data['distance'].unique().tolist())}",
        "",
    ]
    for evaluation in ["intra_room", "inter_room"]:
        sub = results_df[results_df["evaluation"] == evaluation]
        if sub.empty:
            continue
        summary_lines.extend(
            [
                f"{evaluation}:",
                f"  runs: {len(sub)}",
                f"  mae_m_mean: {sub['mae_m'].mean():.4f}",
                f"  rmse_m_mean: {sub['rmse_m'].mean():.4f}",
                f"  r2_mean: {sub['r2'].mean():.4f}",
                f"  within_1m_percent_mean: {sub['within_1m_percent'].mean():.2f}",
                "",
            ]
        )

    txt_path = output_dir / "generalization_benchmark.txt"
    txt_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Benchmark completed.")
    print(f"Summary: {txt_path}")
    print(f"Details CSV: {csv_path}")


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
        description="Train and evaluate a Khiops classifier on Wi-Fi CSV folders"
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
        "--task",
        choices=["regression", "classification"],
        default="regression",
        help="regression predicts numeric distance in meters",
    )
    parser.add_argument(
        "--target",
        choices=["distance", "room", "room_distance"],
        default="distance",
        help="Classification target label (used only if --task classification)",
    )
    parser.add_argument(
        "--split-mode",
        choices=["group_room", "random"],
        default="group_room",
        help="group_room tests generalization to unseen rooms",
    )
    parser.add_argument(
        "--test-rooms",
        default="",
        help="Comma-separated room names to force as test set (ex: E101)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--evaluation",
        choices=["single", "intra_room", "inter_room", "both"],
        default="both",
        help="single=one split, both=intra-room and inter-room benchmarks",
    )
    parser.add_argument("--output-dir", default="outputs/khiops")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _configure_khiops_env(project_root)

    data_root = (project_root / args.data_root).resolve()
    data = _load_dataset(data_root, include_circulaire=args.include_circulaire)
    data = _aggregate_by_source(data, mode=args.aggregate)

    if args.task == "regression":
        data["target"] = data["distance_m"]
        is_classification = False
    elif args.target == "distance":
        data["target"] = data["distance"]
        is_classification = True
    elif args.target == "room":
        data["target"] = data["room"]
        is_classification = True
    else:
        data["target"] = data["room"] + "__" + data["distance"]
        is_classification = True

    X = data.drop(columns=["target", "source_file", "room", "distance", "distance_m"])
    y = data["target"]

    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.evaluation != "single":
        if is_classification:
            raise ValueError("Benchmark evaluation modes are available only for regression task")
        if args.evaluation in {"intra_room", "inter_room"}:
            # Filter summary to requested evaluation type after computation
            _run_benchmark_generalization(data, X, y, args, output_dir)
            csv_path = output_dir / "generalization_benchmark.csv"
            df = pd.read_csv(csv_path)
            df = df[df["evaluation"] == args.evaluation]
            df.to_csv(csv_path, index=False)
            txt_path = output_dir / "generalization_benchmark.txt"
            if df.empty:
                txt_path.write_text(
                    f"No rows for evaluation={args.evaluation}\n", encoding="utf-8"
                )
            else:
                txt_path.write_text(
                    "\n".join(
                        [
                            "Generalization benchmark",
                            "========================",
                            f"evaluation: {args.evaluation}",
                            f"runs: {len(df)}",
                            f"mae_m_mean: {df['mae_m'].mean():.4f}",
                            f"rmse_m_mean: {df['rmse_m'].mean():.4f}",
                            f"r2_mean: {df['r2'].mean():.4f}",
                            f"within_1m_percent_mean: {df['within_1m_percent'].mean():.2f}",
                            "",
                        ]
                    ),
                    encoding="utf-8",
                )
            print(f"Filtered evaluation: {args.evaluation}")
            print(f"Summary: {txt_path}")
            print(f"Details CSV: {csv_path}")
            return
        _run_benchmark_generalization(data, X, y, args, output_dir)
        return

    test_rooms = [room for room in args.test_rooms.split(",") if room.strip()]
    train_idx, test_idx, split_desc = _split_indices(
        data=data,
        target=y,
        split_mode=args.split_mode,
        test_size=args.test_size,
        random_state=args.random_state,
        test_rooms=test_rooms,
        stratify=is_classification,
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    model = KhiopsClassifier(verbose=False) if is_classification else KhiopsRegressor(verbose=False)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if is_classification:
        accuracy = accuracy_score(y_test, y_pred)
        report_text = classification_report(y_test, y_pred, zero_division=0)
        labels = sorted(y.unique())
        conf_mat = confusion_matrix(y_test, y_pred, labels=labels)
        conf_mat_df = pd.DataFrame(conf_mat, index=labels, columns=labels)
        unseen_test_classes = sorted(set(y_test.unique()) - set(y_train.unique()))
    else:
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        within_1m = ((abs(y_test - y_pred) <= 1.0).mean()) * 100.0

    report_json_path = output_dir / "khiops_report.json"
    model.export_report_file(str(report_json_path))
    report_json = json.loads(report_json_path.read_text(encoding="utf-8"))
    top_variables = _extract_top_variables(report_json, top_n=5)

    metrics_txt_path = output_dir / "metrics.txt"
    metrics_txt = [
        "Khiops evaluation",
        "================",
        f"task: {args.task}",
        f"target: {args.target if is_classification else 'distance_m'}",
        f"split: {split_desc}",
        f"aggregate: {args.aggregate}",
        f"rows: {len(data)}",
        f"features: {X.shape[1]}",
        f"rooms: {sorted(data['room'].unique().tolist())}",
        f"distances: {sorted(data['distance'].unique().tolist())}",
        f"orientations: {sorted(data['router_orientation'].unique().tolist())}",
        f"train rows: {len(X_train)}",
        f"test rows: {len(X_test)}",
    ]
    if is_classification:
        metrics_txt.append(f"accuracy: {accuracy:.4f}")
        if unseen_test_classes:
            metrics_txt.extend(
                [
                    "",
                    "warning:",
                    "test set contains target classes absent from training set.",
                    f"unseen test classes: {unseen_test_classes}",
                ]
            )
        metrics_txt.extend(
            [
                "",
                "classification report:",
                report_text,
                "confusion matrix (rows=true, cols=pred):",
                conf_mat_df.to_string(),
                "",
                "top informative variables (from Khiops preparation report):",
            ]
        )
    else:
        metrics_txt.extend(
            [
                f"mae_m: {mae:.4f}",
                f"rmse_m: {rmse:.4f}",
                f"r2: {r2:.4f}",
                f"within_1m_percent: {within_1m:.2f}",
                "",
                "top informative variables (from Khiops preparation report):",
            ]
        )
    for var in top_variables:
        metrics_txt.append(
            f"- {var.get('rank', '?')}: {var.get('name', '?')} "
            f"(level={var.get('level', '?')}, parts={var.get('parts', '?')})"
        )
    metrics_txt_path.write_text("\n".join(metrics_txt) + "\n", encoding="utf-8")

    if is_classification:
        print(f"Model trained successfully. Accuracy(test)={accuracy:.4f}")
    else:
        print(
            "Model trained successfully. "
            f"MAE={mae:.3f}m RMSE={rmse:.3f}m R2={r2:.3f} within_1m={within_1m:.1f}%"
        )
    print(f"Metrics: {metrics_txt_path}")
    print(f"Khiops JSON report: {report_json_path}")
    print(f"Split: {split_desc}")
    if is_classification and unseen_test_classes:
        print(f"Warning: unseen test classes {unseen_test_classes}")
    print("Top variables:")
    for var in top_variables:
        print(
            f"  {var.get('rank', '?'):<4} {var.get('name', '?'):<20} "
            f"level={var.get('level', '?')} parts={var.get('parts', '?')}"
        )


if __name__ == "__main__":
    main()
