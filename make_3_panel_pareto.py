import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# STYLE
# ============================================================
COLORS = {
    "base":         "#666666",
    "pop":          "#ff7f0e",
    "xquad_smooth": "#2ca02c",
    "game":         "#1f77b4",
}

MARKERS = {
    "base":         "s",
    "pop":          "^",
    "xquad_smooth": "D",
    "game":         "o",
}

LABELS = {
    "base":         "BASE",
    "pop":          "POP (static $\\lambda$)",
    "xquad_smooth": "xQuAD-Smooth (post-hoc)",
    "game":         "GAME (adaptive)",
}

DATASETS = [
    ("ml100k", "MovieLens-100K"),
    ("ml1m",   "MovieLens-1M"),
    ("yelp",   "Yelp2018"),
]

XLIMS = {
    "ml100k": (0.00, 0.5),
    "ml1m":   (0.00, 0.5),
    "yelp":   (0.00, 0.5),
}


# ============================================================
# DATA LOADING
# ============================================================

def load_runs(runs_dir: str) -> pd.DataFrame:
    rows = []
    for p in glob.glob(os.path.join(runs_dir, "*.json")):
        with open(p) as f:
            rows.append(json.load(f))
    if not rows:
        raise RuntimeError(f"No runs found in {runs_dir}")
    return pd.DataFrame(rows)


def aggregate_method(df: pd.DataFrame, method: str) -> pd.DataFrame:
    sub = df.copy()

    if method == "base":
        sub = sub[sub["variant"] == "base"]
        sub["op"] = "base"
    elif method == "pop":
        sub = sub[sub["variant"] == "pop"]
        sub["op"] = sub["static_lam_tail"].astype(float)
    elif method == "game":
        sub = sub[sub["variant"] == "game"]
        sub["op"] = sub["tail_target"].astype(float)
    elif method == "xquad_smooth":
        sub = sub[sub["variant"] == "xquad_smooth"]
        sub["op"] = sub["xquad_lambda"].astype(float)
    else:
        raise ValueError(f"Unknown method: {method}")

    if sub.empty:
        return pd.DataFrame()

    agg = (
        sub.groupby("op")[["NDCG@10", "TailExposure@10"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg.columns = ["op",
                   "ndcg_mean", "ndcg_std",
                   "tail_mean", "tail_std"]
    return agg.sort_values("tail_mean").reset_index(drop=True)


def pareto_front(points: np.ndarray) -> np.ndarray:
    n = len(points)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = (
            np.all(points >= points[i], axis=1)
            & np.any(points > points[i], axis=1)
        )
        dominated[i] = False
        if dominated.any():
            keep[i] = False
    return keep


# ============================================================
# PLOTTING
# ============================================================

def plot_panel(ax, df: pd.DataFrame, dataset_key: str, dataset_label: str):
    methods = ["base", "pop", "xquad_smooth", "game"]

    xmin, xmax = XLIMS.get(dataset_key, (None, None))

    for method in methods:
        agg = aggregate_method(df, method)
        if agg.empty:
            continue

        x  = agg["tail_mean"].to_numpy()
        y  = agg["ndcg_mean"].to_numpy()
        xe = agg["tail_std"].fillna(0).to_numpy()
        ye = agg["ndcg_std"].fillna(0).to_numpy()

        # --- Clip points for plotting ---
        if xmin is not None:
            mask = (x >= xmin) & (x <= xmax)
            x, y, xe, ye = x[mask], y[mask], xe[mask], ye[mask]

        if len(x) == 0:
            continue

        ax.errorbar(
            x, y,
            xerr=xe, yerr=ye,
            fmt=MARKERS[method],
            color=COLORS[method],
            label=LABELS[method],
            markersize=8,
            markeredgecolor="black",
            markeredgewidth=0.4,
            capsize=2.5,
            alpha=0.9,
            linestyle="none",
            zorder=3,
        )

        # --- Pareto front (on clipped points) ---
        if method != "base" and len(x) >= 2:
            pts = np.column_stack([x, y])
            mask_pf = pareto_front(pts)
            if mask_pf.sum() >= 2:
                front = pts[mask_pf]
                order = np.argsort(front[:, 0])
                front = front[order]
                ax.plot(
                    front[:, 0], front[:, 1],
                    "--",
                    color=COLORS[method],
                    alpha=0.45,
                    linewidth=1.2,
                    zorder=2,
                )

    ax.set_xlabel("Tail Exposure @10", fontsize=11)
    ax.set_ylabel("NDCG @10", fontsize=11)
    ax.set_title(dataset_label, fontsize=12, pad=8)
    ax.grid(True, alpha=0.25)

    # 🔥 Apply x-axis limits
    if xmin is not None:
        ax.set_xlim(xmin, xmax)


def make_figure(root_dir: str, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    for ax, (key, label) in zip(axes, DATASETS):
        runs_dir = os.path.join(root_dir, key, "runs_json")
        if not os.path.isdir(runs_dir):
            ax.text(0.5, 0.5, f"missing: {runs_dir}",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            continue
        df = load_runs(runs_dir)
        plot_panel(ax, df, key, label)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        fontsize=10,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    png_path = out_path + ".png"
    pdf_path = out_path + ".pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=str,
        default="pareto_runs",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="figures/pareto_3panel",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    make_figure(args.root, args.out)