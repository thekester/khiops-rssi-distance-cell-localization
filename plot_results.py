#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_generalization_bars(benchmark_csv: Path, out_dir: Path) -> list[Path]:
    created: list[Path] = []
    if not benchmark_csv.exists():
        return created
    df = pd.read_csv(benchmark_csv)
    if df.empty:
        return created

    for metric in ["mae_m", "rmse_m", "within_1m_percent"]:
        if metric not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels = [f"{e}\n{r}" for e, r in zip(df["evaluation"], df["test_room"])]
        ax.bar(labels, df[metric], color="#3b82f6")
        ax.set_title(f"Generalization - {metric}")
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.25)
        path = out_dir / f"generalization_{metric}.png"
        _save(fig, path)
        created.append(path)
    return created


def plot_cell_metrics(cell_predictions_csv: Path, out_dir: Path) -> list[Path]:
    created: list[Path] = []
    if not cell_predictions_csv.exists():
        return created
    df = pd.read_csv(cell_predictions_csv)
    if df.empty:
        return created

    if {"err_position_m"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.hist(df["err_position_m"], bins=30, color="#10b981", edgecolor="white")
        ax.set_title("Cell Prediction Error Distribution (meters)")
        ax.set_xlabel("Error (m)")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
        path = out_dir / "cell_error_hist_meters.png"
        _save(fig, path)
        created.append(path)

    if {"x_true", "x_pred"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(df["x_true"], df["x_pred"], s=12, alpha=0.45, color="#2563eb")
        min_v = min(df["x_true"].min(), df["x_pred"].min())
        max_v = max(df["x_true"].max(), df["x_pred"].max())
        ax.plot([min_v, max_v], [min_v, max_v], "--", color="black", linewidth=1)
        ax.set_title("X Cell: Predicted vs True")
        ax.set_xlabel("x_true")
        ax.set_ylabel("x_pred")
        ax.grid(alpha=0.25)
        path = out_dir / "cell_x_pred_vs_true.png"
        _save(fig, path)
        created.append(path)

    if {"y_true", "y_pred"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(df["y_true"], df["y_pred"], s=12, alpha=0.45, color="#f59e0b")
        min_v = min(df["y_true"].min(), df["y_pred"].min())
        max_v = max(df["y_true"].max(), df["y_pred"].max())
        ax.plot([min_v, max_v], [min_v, max_v], "--", color="black", linewidth=1)
        ax.set_title("Y Cell: Predicted vs True")
        ax.set_xlabel("y_true")
        ax.set_ylabel("y_pred")
        ax.grid(alpha=0.25)
        path = out_dir / "cell_y_pred_vs_true.png"
        _save(fig, path)
        created.append(path)

    if {"x_true", "y_true", "err_position_m"}.issubset(df.columns):
        pivot = df.pivot_table(
            index="y_true", columns="x_true", values="err_position_m", aggfunc="mean"
        )
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
            ax.set_title("Mean Position Error by True Cell (m)")
            ax.set_xlabel("x_true")
            ax.set_ylabel("y_true")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([str(c) for c in pivot.columns], rotation=90)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels([str(i) for i in pivot.index])
            fig.colorbar(im, ax=ax, label="Mean error (m)")
            path = out_dir / "cell_error_heatmap_true_grid.png"
            _save(fig, path)
            created.append(path)
    return created


def plot_meanstd_comparison(
    compare_none_summary: Path, compare_meanstd_summary: Path, out_dir: Path
) -> list[Path]:
    created: list[Path] = []
    if not compare_none_summary.exists() or not compare_meanstd_summary.exists():
        return created

    def parse_summary(path: Path) -> dict[str, float]:
        metrics = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            for key in ["distance_inter_mae_m", "distance_intra_mae_m", "cell_inter_mae_pos_m"]:
                if line.startswith(f"- {key}="):
                    metrics[key] = float(line.split("=")[1])
        return metrics

    m_none = parse_summary(compare_none_summary)
    m_mean = parse_summary(compare_meanstd_summary)
    keys = [k for k in ["distance_inter_mae_m", "distance_intra_mae_m", "cell_inter_mae_pos_m"] if k in m_none and k in m_mean]
    if not keys:
        return created

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = range(len(keys))
    width = 0.35
    ax.bar([i - width / 2 for i in x], [m_none[k] for k in keys], width, label="aggregate=none", color="#ef4444")
    ax.bar([i + width / 2 for i in x], [m_mean[k] for k in keys], width, label="aggregate=mean_std", color="#22c55e")
    ax.set_xticks(list(x))
    ax.set_xticklabels(keys, rotation=15)
    ax.set_ylabel("Error (lower is better)")
    ax.set_title("Before vs After mean_std")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    path = out_dir / "before_after_meanstd.png"
    _save(fig, path)
    created.append(path)
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate graphs from Khiops experiment outputs")
    parser.add_argument("--output-dir", default="outputs/plots")
    parser.add_argument("--benchmark-csv", default="outputs/khiops/generalization_benchmark.csv")
    parser.add_argument("--cell-predictions-csv", default="outputs/khiops_cellule/cell_predictions.csv")
    parser.add_argument("--compare-none-summary", default="outputs/khiops_tuning/compare_agg_none/tuning_summary.txt")
    parser.add_argument("--compare-meanstd-summary", default="outputs/khiops_tuning/compare_agg_meanstd/tuning_summary.txt")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    out_dir = (project_root / args.output_dir).resolve()

    created: list[Path] = []
    created += plot_generalization_bars((project_root / args.benchmark_csv).resolve(), out_dir)
    created += plot_cell_metrics((project_root / args.cell_predictions_csv).resolve(), out_dir)
    created += plot_meanstd_comparison(
        (project_root / args.compare_none_summary).resolve(),
        (project_root / args.compare_meanstd_summary).resolve(),
        out_dir,
    )

    if not created:
        print("No plot generated: input files not found or empty.")
        return
    print(f"Generated {len(created)} plot(s):")
    for p in created:
        print(f"- {p}")


if __name__ == "__main__":
    main()
