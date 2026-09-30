#!/usr/bin/env python3
"""
Figure generation for the ALF paper -- CSV-driven figures.

Reads the aggregated CSVs in results/{ml100k,ml1m,yelp2018}/ and writes

    Fig1  portability of the fairness control parameter   (fig_calibration)
    Fig2  accuracy--exposure frontiers                    (fig_pareto)
    Fig3  coverage and exposure Gini along the frontiers  (fig_secondary)
    Fig4  constraint satisfaction / target tracking       (fig_target_tracking)
    FigS1 GraphSAGE transfer (Online Resource 1)          (fig_backbone)
    table_cost.tex  wall-clock cost summary

Usage (from the repository root):
    python analysis/make_figures_csv.py --fig-dir figures
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DATASET_DIRS = {
    "ml100k": os.path.join(_ROOT, "ml100k"),
    "ml1m": os.path.join(_ROOT, "ml1m"),
    "yelp": os.path.join(_ROOT, "yelp2018"),
}

DATASETS = ["ml100k", "ml1m", "yelp"]

PRETTY = {
    "ml100k": "ML-100K",
    "ml1m": "ML-1M",
    "yelp": "Yelp2018",
}

# yelp graphsage file is misnamed in the current dump; handle both
GRAPHSAGE_FILES = {
    "ml100k": ["graphsage.csv"],
    "ml1m": ["graphsage.csv"],
    "yelp": ["graphsage.csv"],
}


C = {
    "alf": "#0072B2",
    "pop": "#D55E00",
    "xquad_b": "#009E73",
    "xquad_s": "#56B4E9",
    "simgcl": "#CC79A7",
    "base": "#000000",
    "gs": "#8C8C8C",
    "alfp": "#332288",
    "pbi": "#AA4499",
}


# ------------------------------------------------------------------
# Style
# ------------------------------------------------------------------

def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------

def _read(ds, name):
    """
    Read a CSV from the dataset-specific patch_diff_out directory.
    """
    csv_dir = DATASET_DIRS[ds]
    path = os.path.join(csv_dir, name)

    if os.path.exists(path):
        return pd.read_csv(path)

    print(f"[WARN] Missing: {path}")
    return None


def load_graphsage(ds):
    for name in GRAPHSAGE_FILES[ds]:
        df = _read(ds, name)
        if df is not None:
            return df
    return None


def agg(df, group, cols):
    """Mean and standard error over seeds."""
    g = df.groupby(group)[cols]
    out = g.mean()
    n = g.count()
    se = g.std(ddof=1) / np.sqrt(n.clip(lower=1))

    out.columns = [f"{c}_mean" for c in cols]
    se.columns = [f"{c}_se" for c in cols]

    return pd.concat([out, se], axis=1).reset_index()


def load_all():
    """Return {dataset: {source: dataframe}}."""

    data = {}

    for ds in DATASETS:
        d = {
            "pareto":
                _read(ds, f"pareto_sweep.csv"),

            "pop":
                _read(ds, f"pop_grid.csv"),

            "xquad":
                _read(ds, f"xquad_results.csv"),

            "simgcl":
                _read(ds, f"simgcl.csv"),

            "ablation":
                _read(ds, f"ablation.csv"),

            "graphsage":
                load_graphsage(ds),

            "pbi":
                _read(ds, "pbiloss.csv"),

            "alfp":
                _read(ds, "alf_pbi_eta_1_sweep.csv"),
        }

        data[ds] = d

    return data


# ------------------------------------------------------------------
# BASE
# ------------------------------------------------------------------

def base_point(d):
    """BASE = xQuAD at lambda=0, i.e. unmodified backbone scores."""

    x = d["xquad"]

    if x is None:
        return None

    b = x[(x.lam == 0.0) & (x.variant == "binary")]

    if b.empty:
        return None

    return {
        "ndcg": b["NDCG@K"].mean(),
        "ndcg_se": b["NDCG@K"].std(ddof=1) / np.sqrt(len(b)),

        "tail": b["TailExposure@K"].mean(),
        "tail_se": b["TailExposure@K"].std(ddof=1) / np.sqrt(len(b)),

        "cov": b["Coverage@K"].mean(),
        "gini": b["ExposureGini"].mean(),
    }


# ------------------------------------------------------------------
# Figure 1: Pareto frontier
# ------------------------------------------------------------------

def _curve(ax, df, key, color, marker, label, ls="-", z=5, ms=None, err=True):
    a = agg(df, key, ["ndcg_test", "tail_test"]).sort_values("tail_test_mean")
    kw = dict(color=color, marker=marker, zorder=z, ls=ls, label=label)
    if ms: kw["ms"] = ms
    if err:
        ax.errorbar(a.tail_test_mean, a.ndcg_test_mean, xerr=a.tail_test_se,
                    yerr=a.ndcg_test_se, capsize=2, elinewidth=0.7, **kw)
    else:
        ax.plot(a.tail_test_mean, a.ndcg_test_mean, **kw)
    return a


def fig_pareto(data, fig_dir):

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))

    for ax, ds in zip(axes, DATASETS):
        d = data[ds]
        a = _curve(ax, d["pareto"], "tail_target", C["alf"], "o", "ALF-S (ours)")
        _curve(ax, d["alfp"], "tail_target", C["alfp"], "h", "ALF-P (ours)", z=6)
        _curve(ax, d["pop"], "lam_tail", C["pop"], "s", r"POP (static $\lambda$)", z=4)
        _curve(ax, d["pbi"], "weight", C["pbi"], "p", r"PBiLoss (static $w$)", z=4)

        for var, col, mk, lab in [
            ("binary", C["xquad_b"], "^", "xQuAD (binary)"),
            ("smooth", C["xquad_s"], "v", "xQuAD (smooth)"),
        ]:
            q = d["xquad"][d["xquad"].variant == var]
            q = agg(q, "lam", ["NDCG@K", "TailExposure@K"]).sort_values("TailExposure@K_mean")
            ax.plot(q["TailExposure@K_mean"], q["NDCG@K_mean"], color=col, marker=mk,
                    alpha=0.85, linestyle="--", zorder=3, label=lab)

        s = d["simgcl"]
        ax.errorbar([s.tail_test.mean()], [s.ndcg_test.mean()],
                    xerr=[s.tail_test.std(ddof=1) / np.sqrt(len(s))],
                    yerr=[s.ndcg_test.std(ddof=1) / np.sqrt(len(s))],
                    color=C["simgcl"], marker="D", linestyle="none", capsize=2,
                    elinewidth=0.7, zorder=6, label="SimGCL")

        b = base_point(d)
        ax.errorbar([b["tail"]], [b["ndcg"]], xerr=[b["tail_se"]], yerr=[b["ndcg_se"]],
                    color=C["base"], marker="*", markersize=10, linestyle="none",
                    capsize=2, elinewidth=0.7, zorder=7, label="BASE (LightGCN)")
        ax.axhline(b["ndcg"], color=C["base"], lw=0.6, ls=":", alpha=0.6, zorder=1)

        # inset: operating region
        axi = ax.inset_axes([0.50, 0.50, 0.47, 0.47])
        _curve(axi, d["pareto"], "tail_target", C["alf"], "o", None, ms=3, err=False)
        _curve(axi, d["alfp"], "tail_target", C["alfp"], "h", None, ms=3, err=False, z=6)
        _curve(axi, d["pop"], "lam_tail", C["pop"], "s", None, ms=3, err=False)
        _curve(axi, d["pbi"], "weight", C["pbi"], "p", None, ms=3, err=False)
        q = agg(d["xquad"][d["xquad"].variant == "smooth"], "lam",
                ["NDCG@K", "TailExposure@K"]).sort_values("TailExposure@K_mean")
        axi.plot(q["TailExposure@K_mean"], q["NDCG@K_mean"], color=C["xquad_s"],
                 marker="v", ms=3, ls="--")
        axi.plot([b["tail"]], [b["ndcg"]], marker="*", ms=8, color=C["base"], ls="none")
        axi.set_xlim(0, 0.25)
        axi.set_xticks([0.05, 0.10, 0.15, 0.20, 0.25])
        valid = a[a.tail_test_mean <= 0.25]
        lo = min(valid.ndcg_test_mean.min(), b["ndcg"])
        hi = b["ndcg"]
        for src, key in [("alfp", "tail_target"), ("pbi", "weight")]:
            v = agg(d[src], key, ["ndcg_test", "tail_test"])
            v = v[v.tail_test_mean <= 0.25]
            if not v.empty:
                lo = min(lo, v.ndcg_test_mean.min()); hi = max(hi, v.ndcg_test_mean.max())
        axi.set_ylim(lo * 0.97, hi * 1.03)
        axi.tick_params(labelsize=6)
        axi.set_title("operating region", fontsize=6.5, pad=2)
        axi.grid(alpha=0.2)

        ax.set_title(PRETTY[ds])
        ax.set_xlabel("Tail exposure@10")
        if ds == DATASETS[0]:
            ax.set_ylabel("NDCG@10")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "Fig2.pdf"))
    fig.savefig(os.path.join(fig_dir, "Fig2.png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2: constraint satisfaction
# ------------------------------------------------------------------

def fig_target_tracking(data, fig_dir):

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))

    for ax, ds in zip(axes, DATASETS):
        d = data[ds]
        a = agg(d["pareto"], "tail_target", ["tail_test"]).sort_values("tail_target")
        p = agg(d["alfp"], "tail_target", ["tail_test"]).sort_values("tail_target")
        lim = max(a.tail_target.max(), a.tail_test_mean.max()) * 1.08
        ax.plot([0, lim], [0, lim], color="0.5", lw=0.8, ls="--", label="perfect tracking")
        ax.errorbar(a.tail_target, a.tail_test_mean, yerr=a.tail_test_se, color=C["alf"],
                    marker="o", capsize=2, elinewidth=0.7, label="ALF-S (test)")
        ax.errorbar(p.tail_target, p.tail_test_mean, yerr=p.tail_test_se, color=C["alfp"],
                    marker="h", capsize=2, elinewidth=0.7, label="ALF-P (test)")
        g = agg(d["pbi"], "weight", ["tail_test"])
        ax.axhspan(g.tail_test_mean.min(), g.tail_test_mean.max(), color=C["pbi"],
                   alpha=0.08, lw=0, label=r"PBiLoss range, $w\in[0.05,2]$")
        b = base_point(d)
        ax.axhline(b["tail"], color=C["base"], lw=0.8, ls=":", label="BASE tail")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(PRETTY[ds])
        ax.set_xlabel("Requested tail target $\\tau$")
        if ds == DATASETS[0]:
            ax.set_ylabel("Achieved tail exposure@10")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "Fig4.pdf"))
    fig.savefig(os.path.join(fig_dir, "Fig4.png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 3: ablation
# ------------------------------------------------------------------

def fig_ablation(data, fig_dir):

    conds = [
        "A1_tail_only",
        "A2_entropy_only",
        "A3_combined",
    ]

    labels = [
        "A1: tail only",
        "A2: entropy only",
        "A3: combined",
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(10.5, 5.0),
        sharex=True,
    )

    for j, ds in enumerate(DATASETS):

        d = data[ds]

        if d["ablation"] is None:
            continue

        ab = d["ablation"]
        b = base_point(d)

        for i, metric in enumerate(
            ["tail_test", "ndcg_test"]
        ):

            ax = axes[i][j]

            means = []
            errs = []

            for c in conds:

                s = ab[
                    ab.condition == c
                ][metric]

                means.append(s.mean())

                errs.append(
                    s.std(ddof=1) /
                    np.sqrt(max(len(s), 1))
                )

            xs = np.arange(len(conds))

            ax.bar(
                xs,
                means,
                yerr=errs,
                capsize=3,
                width=0.62,
                color=[
                    C["alf"],
                    C["xquad_b"],
                    C["pop"],
                ],
                edgecolor="black",
                linewidth=0.5,
            )

            if b:

                ref = (
                    b["tail"]
                    if metric == "tail_test"
                    else b["ndcg"]
                )

                ax.axhline(
                    ref,
                    color="black",
                    ls=":",
                    lw=1.0,
                )

                ax.text(
                    len(conds) - 0.45,
                    ref,
                    " BASE",
                    va="bottom",
                    ha="right",
                    fontsize=7,
                )

            if abs(means[0] - means[2]) < 1e-9:

                ax.annotate(
                    "",
                    xy=(2, means[2]),
                    xytext=(0, means[0]),
                    arrowprops=dict(
                        arrowstyle="<->",
                        lw=0.7,
                        color="0.35",
                    ),
                )

                top = max(means) * 1.22
                ax.set_ylim(top=max(ax.get_ylim()[1], top))
                ax.text(
                    1,
                    max(means) * 1.12,
                    "A1 = A3 (identical)",
                    ha="center",
                    fontsize=7,
                    color="0.35",
                )

            ax.set_xticks(xs)

            ax.set_xticklabels(
                labels,
                rotation=20,
                ha="right",
            )

            if j == 0:
                ax.set_ylabel(
                    "Tail exposure@10"
                    if metric == "tail_test"
                    else "NDCG@10"
                )

            if i == 0:
                ax.set_title(PRETTY[ds])

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            fig_dir,
            "fig3_ablation.pdf"
        )
    )

    fig.savefig(
        os.path.join(
            fig_dir,
            "fig3_ablation.png"
        )
    )

    plt.close(fig)


# ------------------------------------------------------------------
# Figure 4: secondary metrics
# ------------------------------------------------------------------

def fig_secondary(data, fig_dir):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(10.5, 5.0)
    )

    for j, ds in enumerate(DATASETS):

        d = data[ds]

        for i, (metric, ylab) in enumerate([
            ("coverage_test", "Coverage@10"),
            ("gini_test", "Exposure Gini"),
        ]):

            ax = axes[i][j]

            if d["pareto"] is not None:

                a = agg(
                    d["pareto"],
                    "tail_target",
                    ["tail_test", metric],
                )

                a = a.sort_values(
                    "tail_test_mean"
                )

                ax.errorbar(
                    a.tail_test_mean,
                    a[f"{metric}_mean"],
                    yerr=a[f"{metric}_se"],
                    color=C["alf"],
                    marker="o",
                    capsize=2,
                    elinewidth=0.7,
                    label="ALF-S",
                )

            if d["pop"] is not None:

                p = agg(
                    d["pop"],
                    "lam_tail",
                    ["tail_test", metric],
                )

                p = p.sort_values(
                    "tail_test_mean"
                )

                ax.errorbar(
                    p.tail_test_mean,
                    p[f"{metric}_mean"],
                    yerr=p[f"{metric}_se"],
                    color=C["pop"],
                    marker="s",
                    capsize=2,
                    elinewidth=0.7,
                    label="POP",
                )

            for src, key, col, mk, lab in [
                ("alfp", "tail_target", C["alfp"], "h", "ALF-P"),
                ("pbi", "weight", C["pbi"], "p", "PBiLoss"),
            ]:
                if d[src] is None:
                    continue
                q = agg(d[src], key, ["tail_test", metric]).sort_values("tail_test_mean")
                ax.errorbar(q.tail_test_mean, q[f"{metric}_mean"],
                            yerr=q[f"{metric}_se"], color=col, marker=mk,
                            capsize=2, elinewidth=0.7, label=lab)

            b = base_point(d)

            if b:

                ref = (
                    b["cov"]
                    if metric == "coverage_test"
                    else b["gini"]
                )

                ax.plot(
                    [b["tail"]],
                    [ref],
                    marker="*",
                    markersize=10,
                    color=C["base"],
                    linestyle="none",
                    label="BASE",
                )

            if j == 0:
                ax.set_ylabel(ylab)

            if i == 1:
                ax.set_xlabel("Tail exposure@10")

            if i == 0:
                ax.set_title(PRETTY[ds])

    handles, labels = (
        axes[0][0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            fig_dir,
            "Fig3.pdf"
        )
    )

    fig.savefig(
        os.path.join(
            fig_dir,
            "Fig3.png"
        )
    )

    plt.close(fig)


# ------------------------------------------------------------------
# Figure 5: backbone transfer
# ------------------------------------------------------------------

def fig_backbone(data, fig_dir):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.6, 3.2)
    )

    width = 0.35
    xs = np.arange(len(DATASETS))

    for i, (metric, ylab) in enumerate([
        ("tail_test", "Tail exposure@10"),
        ("ndcg_test", "NDCG@10"),
    ]):

        ax = axes[i]

        for k, cond in enumerate(
            ["BASE", "ALF"]
        ):

            means = []
            errs = []

            for ds in DATASETS:

                g = data[ds]["graphsage"]

                if (
                    g is None
                    or cond not in set(g.condition)
                ):
                    means.append(np.nan)
                    errs.append(0.0)
                    continue

                s = g[
                    g.condition == cond
                ][metric]

                means.append(s.mean())

                errs.append(
                    s.std(ddof=1) /
                    np.sqrt(max(len(s), 1))
                )

            ax.bar(
                xs + (k - 0.5) * width,
                means,
                width,
                yerr=errs,
                capsize=3,
                edgecolor="black",
                linewidth=0.5,
                color=[
                    C["gs"],
                    C["alf"],
                ][k],
                label=f"GraphSAGE {'ALF-S' if cond == 'ALF' else cond}",
            )

        ax.set_xticks(xs)

        ax.set_xticklabels(
            [PRETTY[d] for d in DATASETS]
        )

        ax.set_ylabel(ylab)

        if i == 0:
            ax.legend(frameon=False)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            fig_dir,
            "FigS1.pdf"
        )
    )

    fig.savefig(
        os.path.join(
            fig_dir,
            "FigS1.png"
        )
    )

    plt.close(fig)


# ------------------------------------------------------------------
# Figure 6: calibration transfer
# ------------------------------------------------------------------

def fig_calibration(data, fig_dir):

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    marks = {"ml100k": "o", "ml1m": "s", "yelp": "^"}
    cols = {"ml100k": C["alf"], "ml1m": C["pop"], "yelp": C["xquad_b"]}

    ax = axes[0]
    for ds in DATASETS:
        g = data[ds]["pop"].groupby("lam_tail").tail_test.mean()
        ax.plot(g.index, g.values, marker=marks[ds], color=cols[ds], label=PRETTY[ds])
    ax.set_xlabel(r"POP weight $\lambda_{\mathrm{POP}}$")
    ax.set_ylabel("Achieved tail exposure@10")
    ax.set_title(r"(a) POP: exposure vs. weight")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)

    ax = axes[1]
    for ds in DATASETS:
        g = data[ds]["pbi"].groupby("weight").tail_test.mean()
        ax.plot(g.index, g.values, marker=marks[ds], color=cols[ds], label=PRETTY[ds])
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.set_xlabel(r"PBiLoss weight $w$ (log scale)")
    ax.set_title(r"(b) PBiLoss: exposure vs. weight")
    ax.set_ylim(0, 1.02)

    ax = axes[2]
    lim = 1.02
    ax.plot([0, lim], [0, lim], color="0.5", lw=0.9, ls="--", label="$y=x$")
    for ds in DATASETS:
        g = data[ds]["pareto"].groupby("tail_target").tail_test.mean()
        ax.plot(g.index, g.values, marker=marks[ds], color=cols[ds],
                label=f"{PRETTY[ds]} ALF-S")
        g = data[ds]["alfp"].groupby("tail_target").tail_test.mean()
        ax.plot(g.index, g.values, marker=marks[ds], color=cols[ds], ls=":",
                mfc="white", label=f"{PRETTY[ds]} ALF-P")
    ax.set_xlabel(r"requested target $\tau$")
    ax.set_title(r"(c) ALF: exposure vs. target")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=6.5, ncol=1, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "Fig1.pdf"))
    fig.savefig(os.path.join(fig_dir, "Fig1.png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Cost table
# ------------------------------------------------------------------

def table_cost(data, fig_dir):

    rows = []

    for ds in DATASETS:

        d = data[ds]

        base_s = np.nan

        if d["pop"] is not None:

            lo = d["pop"].lam_tail.min()

            base_s = d["pop"][
                d["pop"].lam_tail == lo
            ].wall_sec.mean()

        alf_s = (
            d["pareto"].wall_sec.mean()
            if d["pareto"] is not None
            else np.nan
        )

        sim_s = (
            d["simgcl"].wall_sec.mean()
            if d["simgcl"] is not None
            else np.nan
        )

        rows.append(
            (
                PRETTY[ds],
                base_s,
                alf_s,
                alf_s / base_s
                if base_s
                else np.nan,
                sim_s,
            )
        )

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Dataset & BASE (s) & ALF (s) & Overhead & SimGCL (s) \\",
        r"\midrule",
    ]

    for name, b, a, r, s in rows:

        lines.append(
            f"{name} & {b:.0f} & {a:.0f} "
            f"& {r:.2f}$\\times$ & {s:.0f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
    ]

    with open(
        os.path.join(fig_dir, "table_cost.tex"),
        "w"
    ) as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--fig-dir",
        default="figures",
    )

    args = ap.parse_args()

    os.makedirs(
        args.fig_dir,
        exist_ok=True,
    )

    set_style()

    # --------------------------------------------------------------
    # Load all datasets automatically
    # --------------------------------------------------------------

    data = load_all()

    print("\n=== DATA LOADING ===")

    for ds in DATASETS:

        found = [
            k
            for k, v in data[ds].items()
            if v is not None
        ]

        print(
            f"{ds:<8} loaded: "
            f"{', '.join(found) if found else 'NOTHING'}"
        )

    # --------------------------------------------------------------
    # Generate figures
    # --------------------------------------------------------------

    print("\n=== GENERATING FIGURES ===")

    fig_pareto(data, args.fig_dir)
    print("  [OK] Fig2 (frontiers)")

    fig_target_tracking(data, args.fig_dir)
    print("  [OK] Fig4 (target tracking)")


    fig_secondary(data, args.fig_dir)
    print("  [OK] Fig3 (coverage/Gini)")

    fig_backbone(data, args.fig_dir)
    print("  [OK] FigS1 (GraphSAGE)")

    fig_calibration(data, args.fig_dir)
    print("  [OK] Fig1 (portability)")

    table_cost(data, args.fig_dir)
    print("  [OK] table_cost")

    print(
        f"\nWrote figures to "
        f"{os.path.abspath(args.fig_dir)}"
    )


if __name__ == "__main__":
    main()