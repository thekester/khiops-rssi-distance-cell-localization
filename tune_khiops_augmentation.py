#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import warnings
from pathlib import Path

import numpy as np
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


def _aggregate_by_source(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return data

    key_cols = ["room", "source_file", "distance_m", "x_cell", "y_cell", "router_orientation"]
    numeric_cols = [
        c for c in data.select_dtypes(include=["number"]).columns if c not in {"distance_m", "x_cell", "y_cell"}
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


def _make_regressor() -> KhiopsRegressor:
    # Best known parameters for this dataset from prior tuning
    return KhiopsRegressor(
        n_features=100,
        n_trees=0,
        n_selected_features=0,
        n_evaluated_features=0,
        auto_sort=True,
        verbose=False,
    )


def _augment_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    mode: str,
    factor: int,
    noise_scale: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.Series]:
    if mode == "none" or factor <= 0:
        return X_train, y_train

    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        return X_train, y_train

    means = X_train[numeric_cols].mean()
    stds = X_train[numeric_cols].std(ddof=0).replace(0.0, 1.0)

    X_parts = [X_train]
    y_parts = [y_train]
    for _ in range(factor):
        noise = rng.normal(loc=0.0, scale=noise_scale, size=(len(X_train), len(numeric_cols)))
        X_syn = X_train.copy()
        # Ensure float dtype before adding noise to avoid pandas incompatible-dtype warnings.
        for col in numeric_cols:
            X_syn[col] = X_syn[col].astype(float)
        X_syn.loc[:, numeric_cols] = X_syn[numeric_cols].to_numpy() + noise * stds.to_numpy()
        # Clip to a realistic range based on train distribution
        X_syn.loc[:, numeric_cols] = X_syn[numeric_cols].clip(
            lower=(means - 4 * stds), upper=(means + 4 * stds), axis=1
        )
        X_parts.append(X_syn)
        y_parts.append(y_train.copy())

    return pd.concat(X_parts, ignore_index=True), pd.concat(y_parts, ignore_index=True)


def _evaluate_distance_inter_room(
    data: pd.DataFrame,
    X: pd.DataFrame,
    aug_mode: str,
    aug_factor: int,
    aug_noise: float,
    seed: int,
) -> float:
    maes = []
    for i, room in enumerate(sorted(data["room"].unique())):
        test_mask = data["room"] == room
        train_idx = data.index[~test_mask]
        test_idx = data.index[test_mask]
        X_train = X.loc[train_idx].reset_index(drop=True)
        y_train = data.loc[train_idx, "distance_m"].reset_index(drop=True)
        rng = np.random.default_rng(seed + 1000 + i)
        X_aug, y_aug = _augment_train(X_train, y_train, aug_mode, aug_factor, aug_noise, rng)
        model = _make_regressor()
        model.fit(X_aug, y_aug)
        pred = model.predict(X.loc[test_idx])
        maes.append(mean_absolute_error(data.loc[test_idx, "distance_m"], pred))
    return float(pd.Series(maes).mean())


def _evaluate_distance_intra_room(
    data: pd.DataFrame,
    X: pd.DataFrame,
    aug_mode: str,
    aug_factor: int,
    aug_noise: float,
    test_size: float,
    random_state: int,
) -> float:
    maes = []
    for i, room in enumerate(sorted(data["room"].unique())):
        room_df = data[data["room"] == room]
        if room_df["source_file"].nunique() < 2:
            continue
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_pos, test_pos = next(splitter.split(room_df, groups=room_df["source_file"]))
        train_idx = room_df.index[train_pos]
        test_idx = room_df.index[test_pos]
        X_train = X.loc[train_idx].reset_index(drop=True)
        y_train = data.loc[train_idx, "distance_m"].reset_index(drop=True)
        rng = np.random.default_rng(random_state + 2000 + i)
        X_aug, y_aug = _augment_train(X_train, y_train, aug_mode, aug_factor, aug_noise, rng)
        model = _make_regressor()
        model.fit(X_aug, y_aug)
        pred = model.predict(X.loc[test_idx])
        maes.append(mean_absolute_error(data.loc[test_idx, "distance_m"], pred))
    return float(pd.Series(maes).mean())


def _evaluate_cell_inter_room(
    data: pd.DataFrame,
    X: pd.DataFrame,
    aug_mode: str,
    aug_factor: int,
    aug_noise: float,
    seed: int,
    cell_w: float,
    cell_h: float,
) -> float:
    maes_m = []
    for i, room in enumerate(sorted(data["room"].unique())):
        test_mask = data["room"] == room
        train_idx = data.index[~test_mask]
        test_idx = data.index[test_mask]
        X_train = X.loc[train_idx].reset_index(drop=True)
        yx_train = data.loc[train_idx, "x_cell"].reset_index(drop=True)
        yy_train = data.loc[train_idx, "y_cell"].reset_index(drop=True)
        rng_x = np.random.default_rng(seed + 3000 + i)
        rng_y = np.random.default_rng(seed + 4000 + i)
        X_aug_x, yx_aug = _augment_train(X_train, yx_train, aug_mode, aug_factor, aug_noise, rng_x)
        X_aug_y, yy_aug = _augment_train(X_train, yy_train, aug_mode, aug_factor, aug_noise, rng_y)
        model_x = _make_regressor()
        model_y = _make_regressor()
        model_x.fit(X_aug_x, yx_aug)
        model_y.fit(X_aug_y, yy_aug)
        px = pd.Series(model_x.predict(X.loc[test_idx])).round()
        py = pd.Series(model_y.predict(X.loc[test_idx])).round()
        tx = data.loc[test_idx, "x_cell"].reset_index(drop=True)
        ty = data.loc[test_idx, "y_cell"].reset_index(drop=True)
        err_m = (((px - tx) * cell_w) ** 2 + ((py - ty) * cell_h) ** 2) ** 0.5
        maes_m.append(err_m.mean())
    return float(pd.Series(maes_m).mean())


def _parse_experiments(value: str) -> list[tuple[str, int, float]]:
    """
    Format:
      none:0:0.0,jitter:1:0.02,jitter:2:0.05
      mode:factor:noise
    """
    out: list[tuple[str, int, float]] = []
    for item in value.split(","):
        token = item.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid experiment '{token}'")
        mode = parts[0].strip().lower()
        factor = int(parts[1].strip())
        noise = float(parts[2].strip())
        if mode not in {"none", "jitter"}:
            raise ValueError(f"Unsupported mode '{mode}' in '{token}'")
        out.append((mode, factor, noise))
    if not out:
        raise ValueError("No augmentation experiment parsed")
    return out


def main() -> None:
    warnings.filterwarnings("ignore", message=r"Sample datasets location does not exist.*")
    warnings.filterwarnings("ignore", message=r"Khiops ended correctly but there were minor issues:.*")
    warnings.filterwarnings("ignore", message=r"There are no informative variables\..*")
    warnings.filterwarnings("ignore", message=r"Khiops does not support n_trees > 0 for regression models\..*")

    parser = argparse.ArgumentParser(description="Experiment data augmentation for Khiops predictions")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--include-circulaire", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--aggregate",
        choices=["none", "mean_std"],
        default="mean_std",
        help="mean_std is currently the best baseline mode",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cell-width-m", type=float, default=0.25)
    parser.add_argument("--cell-height-m", type=float, default=0.30)
    parser.add_argument("--distance-weight", type=float, default=0.6)
    parser.add_argument("--cell-weight", type=float, default=0.4)
    parser.add_argument(
        "--experiments",
        default="none:0:0.0,jitter:1:0.02,jitter:2:0.05,jitter:3:0.08",
        help="Comma list mode:factor:noise; example none:0:0.0,jitter:2:0.05",
    )
    parser.add_argument("--output-dir", default="outputs/khiops_tuning_augmentation")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _configure_khiops_env(project_root)
    data = _load_dataset((project_root / args.data_root).resolve(), include_circulaire=args.include_circulaire)
    data = _aggregate_by_source(data, mode=args.aggregate)

    feature_cols = sorted(c for c in data.columns if c not in {"room", "source_file", "distance_m", "x_cell", "y_cell"})
    X = data[feature_cols]
    experiments = _parse_experiments(args.experiments)

    rows = []
    for idx, (mode, factor, noise) in enumerate(experiments, start=1):
        print(f"[{idx}/{len(experiments)}] mode={mode} factor={factor} noise={noise}")
        d_inter = _evaluate_distance_inter_room(data, X, mode, factor, noise, args.random_state)
        d_intra = _evaluate_distance_intra_room(
            data, X, mode, factor, noise, test_size=args.test_size, random_state=args.random_state
        )
        c_inter = _evaluate_cell_inter_room(
            data, X, mode, factor, noise, args.random_state, args.cell_width_m, args.cell_height_m
        )
        score = args.distance_weight * d_inter + args.cell_weight * c_inter
        rows.append(
            {
                "aug_mode": mode,
                "aug_factor": factor,
                "aug_noise_scale": noise,
                "distance_inter_mae_m": d_inter,
                "distance_intra_mae_m": d_intra,
                "cell_inter_mae_pos_m": c_inter,
                "score_lower_is_better": score,
            }
        )

    results = pd.DataFrame(rows).sort_values("score_lower_is_better", ascending=True).reset_index(drop=True)
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "augmentation_results.csv"
    txt_path = output_dir / "augmentation_summary.txt"
    results.to_csv(csv_path, index=False)

    baseline = results[(results["aug_mode"] == "none") & (results["aug_factor"] == 0)]
    best = results.iloc[0]
    summary_lines = [
        "Khiops augmentation tuning summary",
        "=================================",
        f"aggregate_mode: {args.aggregate}",
        f"rows_tested: {len(results)}",
        "",
        "Best augmentation:",
        f"- aug_mode={best['aug_mode']}",
        f"- aug_factor={int(best['aug_factor'])}",
        f"- aug_noise_scale={best['aug_noise_scale']:.4f}",
        "",
        "Best metrics:",
        f"- distance_inter_mae_m={best['distance_inter_mae_m']:.4f}",
        f"- distance_intra_mae_m={best['distance_intra_mae_m']:.4f}",
        f"- cell_inter_mae_pos_m={best['cell_inter_mae_pos_m']:.4f}",
        f"- score_lower_is_better={best['score_lower_is_better']:.4f}",
    ]
    if not baseline.empty:
        b = baseline.iloc[0]
        summary_lines.extend(
            [
                "",
                "Delta vs baseline (none:0:0.0):",
                f"- distance_inter_mae_delta={best['distance_inter_mae_m'] - b['distance_inter_mae_m']:+.4f}",
                f"- distance_intra_mae_delta={best['distance_intra_mae_m'] - b['distance_intra_mae_m']:+.4f}",
                f"- cell_inter_mae_pos_delta={best['cell_inter_mae_pos_m'] - b['cell_inter_mae_pos_m']:+.4f}",
                f"- score_delta={best['score_lower_is_better'] - b['score_lower_is_better']:+.4f}",
            ]
        )
    summary_lines.extend(
        [
            "",
            f"weights: distance={args.distance_weight}, cell={args.cell_weight}",
            f"Results CSV: {csv_path}",
        ]
    )
    txt_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Done. Summary: {txt_path}")
    print(f"Results CSV: {csv_path}")


if __name__ == "__main__":
    main()
