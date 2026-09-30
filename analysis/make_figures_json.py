#!/usr/bin/env python3
"""
Figure generation for the ALF paper -- JSON/history-driven figures.

These need the per-epoch history that only lives in the run JSONs.

Reads the per-run JSONs in results/{ml100k,ml1m,yelp2018}/ and writes the
Online Resource 1 figures:

    FigS2  validation trajectories, BASE vs ALF-S   (fig_training)
    FigS3  soft tail-mass proxy vs discrete TailExp (fig_proxy)
    FigS4  ALF-S dual ascent dynamics               (fig_dual)

Usage (from the repository root):
    python analysis/make_figures_json.py --fig-dir figures
    python analysis/make_figures_json.py --inspect      # print JSON keys
"""

import argparse
import json
import os
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ------------------------------------------------------------------

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DATASET_DIRS = {
    "ml100k": os.path.join(_ROOT, "ml100k"),
    "ml1m": os.path.join(_ROOT, "ml1m"),
    "yelp": os.path.join(_ROOT, "yelp2018"),
}

DATASETS = ["ml100k", "ml1m", "yelp"]
PRETTY = {"ml100k": "ML-100K", "ml1m": "ML-1M", "yelp": "Yelp2018"}
SEEDS = [42, 43, 44, 45, 46]

# Targets to draw dual trajectories for, per dataset.
DUAL_TARGETS = {
    "ml100k": [0.05, 0.15, 0.35, 0.65],
    "ml1m": [0.05, 0.15, 0.35, 0.65],
    "yelp": [0.05, 0.15, 0.35, 0.65],
}

# The headline ALF run per dataset (run_id template, seed substituted).
HEADLINE = {
    "ml100k": "ml100k_ALF_seed{seed}",
    "ml1m": "ml1m_ALFsweep_t0.10_seed{seed}",
    "yelp": "yelp_ALFsweep_t0.15_seed{seed}",
}

SWEEP = "{ds}_ALFsweep_t{target:.2f}_seed{seed}"

# Candidate key names inside each history entry. First match wins.
HISTORY_KEYS = {
    "epoch": ["epoch"],
    "ndcg": ["ndcg", "ndcg_val", "val_ndcg"],
    "tail": ["tail", "tail_val", "val_tail"],
    "soft_tail": ["soft_tail", "tail_proxy", "soft_tail_proxy"],
    "lam_tail": ["lam_tail", "lambda_tail", "lam", "lambda"],
    "lam_ent": ["lam_ent", "lambda_ent", "lam_entropy"],
    "entropy": ["entropy", "ent", "soft_entropy"],
}

C = {"alf": "#0072B2", "pop": "#D55E00", "base": "#000000",
     "acc": "#009E73", "grey": "#8C8C8C"}

def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.3, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# ------------------------------------------------------------------

def load(ds, run_id):
    path = os.path.join(DATASET_DIRS[ds], f"{run_id}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def series(hist, field):
    """Pull one logical field out of a history list, trying aliases."""
    for key in HISTORY_KEYS[field]:
        if hist and key in hist[0]:
            return np.array([h.get(key, np.nan) for h in hist], dtype=float)
    return None


def inspect():
    for ds in DATASETS:
        d = DATASET_DIRS[ds]
        files = sorted(glob.glob(os.path.join(d, "*.json")))
        print(f"\n===== {ds}  ({len(files)} json) =====")
        if not files:
            print("  directory empty or missing:", d)
            continue
        with open(files[0]) as f:
            j = json.load(f)
        print("  sample file :", os.path.basename(files[0]))
        print("  top-level   :", sorted(j.keys()))
        h = j.get("history", [])
        if h:
            print("  history[0]  :", sorted(h[0].keys()))
            print("  n_epochs    :", len(h))
        print("  run_id examples:")
        for p in files[:8]:
            print("    ", os.path.basename(p)[:-5])


# ------------------------------------------------------------------
# Figure 7: dual dynamics
# ------------------------------------------------------------------

def fig_dual(fig_dir, seed=42):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4), sharex="col")

    for j, ds in enumerate(DATASETS):
        targets = DUAL_TARGETS[ds]
        cmap = plt.cm.viridis(np.linspace(0.12, 0.85, len(targets)))

        for t, col in zip(targets, cmap):
            run = SWEEP.format(ds=ds, target=t, seed=seed)
            j_ = load(ds, run)
            if j_ is None and abs(t - 0.10) < 1e-9:
                j_ = load(ds, HEADLINE[ds].format(seed=seed))
            if j_ is None:
                continue
            h = j_["history"]
            ep = series(h, "epoch")
            lam = series(h, "lam_tail")
            tail = series(h, "tail")
            if lam is not None:
                axes[0][j].plot(ep, lam, color=col, label=rf"$\tau={t:.2f}$")
            if tail is not None:
                axes[1][j].plot(ep, tail - t, color=col)

        axes[1][j].axhline(0, color="0.4", lw=0.8, ls="--")
        axes[0][j].set_title(PRETTY[ds])
        axes[1][j].set_xlabel("Epoch")
        if j == 0:
            axes[0][j].set_ylabel(r"dual variable $\lambda_{\mathrm{tail}}$")
            axes[1][j].set_ylabel(r"slack: val. TailExp@10 $-\,\tau$")
        axes[0][j].legend(frameon=False, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "FigS4.pdf"))
    fig.savefig(os.path.join(fig_dir, "FigS4.png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 8: training dynamics, BASE vs ALF
# ------------------------------------------------------------------

def fig_training(fig_dir, seed=42):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))

    for ax, ds in zip(axes, DATASETS):
        runs = [
            (f"{ds}_BASE_seed{seed}", "BASE", C["base"], "--"),
            (HEADLINE[ds].format(seed=seed), "ALF", C["alf"], "-"),
        ]
        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.spines["top"].set_visible(False)

        for run, lab, col, ls in runs:
            j = load(ds, run)
            if j is None:
                continue
            h = j["history"]
            ep, nd, tl = series(h, "epoch"), series(h, "ndcg"), series(h, "tail")
            if nd is not None:
                ax.plot(ep, nd, color=col, ls=ls, label=f"{lab} NDCG")
            if tl is not None:
                ax2.plot(ep, tl, color=col, ls=ls, alpha=0.45, lw=1.0)

            sel = j.get("selected_epoch")
            if sel is not None and nd is not None:
                ax.axvline(sel, color=col, lw=0.7, ls=":", alpha=0.7)

        ax.set_title(PRETTY[ds])
        ax.set_xlabel("Epoch")
        if ds == DATASETS[0]:
            ax.set_ylabel("Validation NDCG@10")
        ax2.set_ylabel("Validation tail exposure@10", fontsize=8, color="0.4")
        ax2.tick_params(axis="y", labelsize=7, labelcolor="0.4")
        ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "FigS2.pdf"))
    fig.savefig(os.path.join(fig_dir, "FigS2.png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 9: proxy validity
# ------------------------------------------------------------------

def fig_proxy(fig_dir):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))

    for ax, ds in zip(axes, DATASETS):
        soft_all, disc_all = [], []
        for seed in SEEDS:
            j = load(ds, HEADLINE[ds].format(seed=seed))
            if j is None:
                continue
            h = j["history"]
            s, d = series(h, "soft_tail"), series(h, "tail")
            if s is None or d is None:
                continue
            m = ~(np.isnan(s) | np.isnan(d))
            soft_all.append(s[m])
            disc_all.append(d[m])

        if not soft_all:
            ax.set_visible(False)
            continue

        s = np.concatenate(soft_all)
        d = np.concatenate(disc_all)
        ax.scatter(s, d, s=9, alpha=0.55, color=C["alf"], edgecolors="none")

        lim = [0, max(s.max(), d.max()) * 1.05]
        ax.plot(lim, lim, color="0.5", lw=0.8, ls="--")

        rho = stats.spearmanr(s, d).statistic
        r = stats.pearsonr(s, d)[0]
        ax.text(0.04, 0.94, f"$\\rho$={rho:.3f}\n$r$={r:.3f}\nn={len(s)}",
                transform=ax.transAxes, va="top", fontsize=7.5)

        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(PRETTY[ds])
        ax.set_xlabel("Soft tail-mass proxy $\\widetilde{T}$")
        if ds == DATASETS[0]:
            ax.set_ylabel("Discrete tail exposure@10")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "FigS3.pdf"))
    fig.savefig(os.path.join(fig_dir, "FigS3.png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 10: checkpoint-selection sensitivity (appendix)
# ------------------------------------------------------------------

def collect_gaps(ds, prefix_filter):
    out = []
    for path in glob.glob(os.path.join(DATASET_DIRS[ds], "*.json")):
        run = os.path.basename(path)[:-5]
        if not prefix_filter(run):
            continue
        try:
            with open(path) as f:
                j = json.load(f)
            h = j["history"]
            sel = j["selected_epoch"]
            sh = next(x for x in h if x["epoch"] == sel)
            out.append((h[-1]["tail"] - sh["tail"],
                        h[-1].get("ndcg", np.nan) - sh.get("ndcg", np.nan)))
        except Exception:
            continue
    return np.array(out) if out else np.empty((0, 2))


def fig_selection_gap(fig_dir):
    fams = [
        ("BASE", lambda r: "_BASE_" in r, C["base"]),
        ("POP", lambda r: "_POP_lam" in r, C["pop"]),
        ("ALF", lambda r: "_ALF" in r, C["alf"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)

    for ax, ds in zip(axes, DATASETS):
        data, labels, colors = [], [], []
        for name, filt, col in fams:
            g = collect_gaps(ds, filt)
            if len(g):
                data.append(g[:, 0])
                labels.append(f"{name}\n(n={len(g)})")
                colors.append(col)
        if not data:
            ax.set_visible(False)
            continue
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", lw=1.1),
                        flierprops=dict(marker=".", ms=3, alpha=0.6))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
        for thr in (0.02, -0.02):
            ax.axhline(thr, color="0.75", lw=0.7, ls=":")
        ax.set_title(PRETTY[ds])
        if ds == DATASETS[0]:
            ax.set_ylabel("tail(terminal) $-$ tail(selected)")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig10_selection_gap.pdf"))
    fig.savefig(os.path.join(fig_dir, "fig10_selection_gap.png"))
    plt.close(fig)


# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inspect", action="store_true",
                    help="print JSON key names and exit")
    ap.add_argument("--dir", action="append", default=[], metavar="DS=PATH",
                    help="override a dataset directory, e.g. "
                         "--dir yelp=/data/Yelp/patch_diff_out")
    args = ap.parse_args()

    for spec in args.dir:
        ds, _, path = spec.partition("=")
        if ds in DATASET_DIRS:
            DATASET_DIRS[ds] = path

    if args.inspect:
        inspect()
        return

    os.makedirs(args.fig_dir, exist_ok=True)
    set_style()

    fig_dual(args.fig_dir, args.seed)
    fig_training(args.fig_dir, args.seed)
    fig_proxy(args.fig_dir)

    print(f"Wrote figures to {os.path.abspath(args.fig_dir)}")


if __name__ == "__main__":
    main()