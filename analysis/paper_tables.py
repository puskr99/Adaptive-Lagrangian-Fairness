#!/usr/bin/env python3
"""
Recompute the paper's quantitative tables from the released results.

    Table 3  common-range hypervolume with bootstrap 95% CIs
    Table 4  NDCG@10 at matched tail exposure
    Table 5  target-control error (|tau - mean attained TailExp|, sd over seeds)
    Sect. 4.5  checkpoint-rule audit (validation-rule epoch vs final state)
    ESM        ALF-S checkpoint sensitivity on ML-1M / Yelp2018

Usage (from the repository root):
    python analysis/paper_tables.py                 # everything
    python analysis/paper_tables.py --only hv       # hv | matched | target | audit | sensitivity
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DATASETS = ["ml100k", "ml1m", "yelp"]
PRETTY = {"ml100k": "ML-100K", "ml1m": "ML-1M", "yelp": "Yelp2018"}
# NDCG reference level r of the hypervolume (area above r); per dataset
HV_REF = {"ml100k": 0.010, "ml1m": 0.001, "yelp": 0.0005}
N_BOOT = 1000


DIRNAME = {"ml100k": "ml100k", "ml1m": "ml1m", "yelp": "yelp2018"}


def csv(ds, name):
    return pd.read_csv(os.path.join(ROOT, DIRNAME[ds], name))


# ----------------------------------------------------------------------------
# Hypervolume
# ----------------------------------------------------------------------------
def curves(df, key, tcol="tail_test", ncol="ndcg_test"):
    """{operating point: (per-seed tail array, per-seed ndcg array)}"""
    return {k: (g[tcol].values, g[ncol].values) for k, g in df.groupby(key)}


def points(c, rng=None):
    """Mean (tail, ndcg) per operating point; seeds resampled if rng given."""
    out = []
    for t, n in c.values():
        if rng is not None:
            i = rng.integers(0, len(t), len(t))
            t, n = t[i], n[i]
        out.append((t.mean(), n.mean()))
    return out


def window_hv(P, r, lo, hi):
    """Area above r under the attainment staircase of P, restricted to [lo, hi]."""
    xs = sorted(set([lo, hi] + [x for x, _ in P if lo < x < hi]))
    a = 0.0
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ys = [y for x, y in P if x >= x1 - 1e-15]
        a += (x1 - x0) * max((max(ys) if ys else r) - r, 0)
    return a


def compare(A, B, r, B_boot=N_BOOT):
    pa, pb = points(A), points(B)
    lo = max(min(p[0] for p in pa), min(p[0] for p in pb))
    hi = min(max(p[0] for p in pa), max(p[0] for p in pb))
    ha, hb = window_hv(pa, r, lo, hi), window_hv(pb, r, lo, hi)
    rng = np.random.default_rng(0)
    ba, bb = [], []
    for _ in range(B_boot):
        ba.append(window_hv(points(A, rng), r, lo, hi))
        bb.append(window_hv(points(B, rng), r, lo, hi))
    rng = np.random.default_rng(1)
    dd = [window_hv(points(A, rng), r, lo, hi) - window_hv(points(B, rng), r, lo, hi)
          for _ in range(B_boot)]
    return dict(lo=lo, hi=hi, A=ha, B=hb,
                A_ci=np.percentile(ba, [2.5, 97.5]), B_ci=np.percentile(bb, [2.5, 97.5]),
                D=ha - hb, D_ci=np.percentile(dd, [2.5, 97.5]))


def load_frontiers(ds):
    return {
        "ALF-S": curves(csv(ds, "pareto_sweep.csv"), "tail_target"),
        "POP": curves(csv(ds, "pop_grid.csv"), "lam_tail"),
        "ALF-P": curves(csv(ds, "alf_pbi_eta_1_sweep.csv"), "tail_target"),
        "PBiLoss": curves(csv(ds, "pbiloss.csv"), "weight"),
    }


def table_hv():
    print("\n=== Table 3: common-range hypervolume (x1e3), 95% bootstrap CI ===")
    for ds in DATASETS:
        F, r = load_frontiers(ds), HV_REF[ds]
        for a, b in [("ALF-S", "POP"), ("ALF-P", "PBiLoss"), ("ALF-P", "ALF-S")]:
            o = compare(F[a], F[b], r)
            k = 1e3
            print(f"{PRETTY[ds]:<9} {a:>5} vs {b:<7} [{o['lo']:.3f}, {o['hi']:.3f}]  "
                  f"{o['A']*k:.3f} [{o['A_ci'][0]*k:.3f}, {o['A_ci'][1]*k:.3f}]  "
                  f"{o['B']*k:.3f} [{o['B_ci'][0]*k:.3f}, {o['B_ci'][1]*k:.3f}]  "
                  f"diff {o['D']*k:+.3f} [{o['D_ci'][0]*k:+.3f}, {o['D_ci'][1]*k:+.3f}]  "
                  f"({100*(o['A']/o['B']-1):+.1f}%)")


# ----------------------------------------------------------------------------
# Matched exposure
# ----------------------------------------------------------------------------
def mean_curve(df, key, tcol="tail_test", ncol="ndcg_test"):
    m = df.groupby(key).agg(tx=(tcol, "mean"), n=(ncol, "mean")).sort_values("tx")
    return m.tx.values, m.n.values


def table_matched(levels=(0.10, 0.20, 0.35, 0.50)):
    print("\n=== Table 4: NDCG@10 at matched TailExp@10 (linear interpolation) ===")
    print(f"{'':<9} {'TailExp':>7} {'ALF-S':>8} {'POP':>8} {'ALF-P':>8} {'PBiLoss':>8} {'xQuAD-S':>8}")
    for ds in DATASETS:
        x = csv(ds, "xquad_results.csv")
        xs = x[x.variant == "smooth"]
        C = {
            "ALF-S": mean_curve(csv(ds, "pareto_sweep.csv"), "tail_target"),
            "POP": mean_curve(csv(ds, "pop_grid.csv"), "lam_tail"),
            "ALF-P": mean_curve(csv(ds, "alf_pbi_eta_1_sweep.csv"), "tail_target"),
            "PBiLoss": mean_curve(csv(ds, "pbiloss.csv"), "weight"),
            "xQuAD-S": mean_curve(xs, "lam", "TailExposure@K", "NDCG@K"),
        }
        for lv in levels:
            vals = [np.interp(lv, *C[m], left=np.nan, right=np.nan) for m in C]
            print(f"{PRETTY[ds]:<9} {lv:>7.2f} " +
                  " ".join(f"{v:8.5f}" if np.isfinite(v) else f"{'--':>8}" for v in vals))


# ----------------------------------------------------------------------------
# Target control
# ----------------------------------------------------------------------------
def table_target():
    print("\n=== Table 5: target-control error x1e3 (|tau - mean attained| +- sd) ===")
    rows = {}
    for ds in DATASETS:
        for inst, f in [("ALF-S", "pareto_sweep.csv"), ("ALF-P", "alf_pbi_eta_1_sweep.csv")]:
            g = csv(ds, f).groupby("tail_target").tail_test.agg(["mean", "std"])
            for t, rw in g.iterrows():
                rows.setdefault(round(t, 2), {})[(ds, inst)] = \
                    f"{1e3*abs(rw['mean']-t):.1f}+-{1e3*rw['std']:.1f}"
    cols = [(ds, i) for ds in DATASETS for i in ("ALF-S", "ALF-P")]
    print(f"{'tau':<5}" + "".join(f"{PRETTY[d][:7]+' '+i:>16}" for d, i in cols))
    for t in sorted(rows):
        print(f"{t:<5.2f}" + "".join(f"{rows[t].get(c, '--'):>16}" for c in cols))


# ----------------------------------------------------------------------------
# Checkpoint-rule audit (Sect. 4.5)
# ----------------------------------------------------------------------------
def rule_pick(h, tol=0.05, gain=0.01):
    """The validation checkpoint rule used for all methods except ALF-S on ML-1M/Yelp."""
    best = max(x["ndcg"] for x in h)
    band = [x for x in h if x["ndcg"] >= (1 - tol) * best]
    if h[-1] not in band:
        band.append(h[-1])
    am = max(h, key=lambda x: x["ndcg"])
    pk = max(band, key=lambda x: x["tail"])
    return pk if pk["tail"] - am["tail"] >= gain else am


FAMILIES = {
    "ALF-S": r"_ALF(?:sweep_t[\d.]+|dual_t[\d.]+)?_seed\d+\.json$",
    "ALF-P": r"_ALFPBi_eta1_t[\d.]+_seed\d+\.json$",
    "POP": r"_POP_lam[\d.]+_seed\d+\.json$",
    "PBiLoss": r"_PBiLoss_poppos(?:_w[\d.]+)?_seed\d+\.json$",
    "BASE": r"_BASE_seed\d+\.json$",
}


def table_audit():
    print("\n=== Sect. 4.5: validation-rule checkpoint vs final training state ===")
    print(f"{'':<9} {'method':<8} {'runs':>5} {'rule!=final':>11} "
          f"{'mean|dTail|':>11} {'max|dTail|':>10}  reported checkpoint")
    pool = []
    for ds in DATASETS:
        files = glob.glob(os.path.join(ROOT, DIRNAME[ds], f"{ds}_*.json"))
        for fam, pat in FAMILIES.items():
            runs = [json.load(open(f)) for f in files
                    if re.match(rf"{ds}{pat}", os.path.basename(f))]
            runs = [r for r in runs if r.get("history")]
            if not runs:
                continue
            diff = [abs(rule_pick(r["history"])["tail"] - r["history"][-1]["tail"]) for r in runs]
            moved = sum(rule_pick(r["history"])["epoch"] != r["history"][-1]["epoch"] for r in runs)
            # ALFdual runs (ALF-S on ML-1M / Yelp2018) report the final state in the paper;
            # their <run>.json holds the rule checkpoint, <run>.final.json the final state
            final_rep = fam == "ALF-S" and ds in ("ml1m", "yelp")
            pool.extend(diff if (fam == "ALF-S" and final_rep) else [])
            print(f"{PRETTY[ds]:<9} {fam:<8} {len(runs):>5} {moved:>11} "
                  f"{np.mean(diff):>11.3f} {np.max(diff):>10.3f}  "
                  f"{'final state' if final_rep else 'validation rule'}")
    print(f"ALF-S on ML-1M + Yelp2018 pooled: mean |dTail| {np.mean(pool):.3f}, max {np.max(pool):.3f}")


# ----------------------------------------------------------------------------
# ALF-S checkpoint sensitivity (Online Resource 1): final state vs rule checkpoint
# ----------------------------------------------------------------------------
def table_sensitivity():
    print("\n=== ALF-S on ML-1M / Yelp2018: final state (paper) vs validation-rule checkpoint ===")
    for ds in ("ml1m", "yelp"):
        F = load_frontiers(ds)
        pop, alfp, r = F["POP"], F["ALF-P"], HV_REF[ds]
        for which, f in [("final", "pareto_sweep.csv"), ("rule", "pareto_sweep_rule.csv")]:
            df = csv(ds, f)
            S = curves(df, "tail_target")
            o, o2 = compare(S, pop, r), compare(alfp, S, r)
            g = df.groupby("tail_target").tail_test.mean()
            err = (g - g.index.values).abs()
            mid = err[(err.index >= 0.15) & (err.index <= 0.65)]
            print(f"{PRETTY[ds]:<9} {which:<5}  HV vs POP {100*(o['A']/o['B']-1):+5.1f}% "
                  f"diff [{o['D_ci'][0]*1e3:+.3f}, {o['D_ci'][1]*1e3:+.3f}]  "
                  f"ALF-P vs ALF-S {100*(o2['A']/o2['B']-1):+5.1f}%  "
                  f"|tau - TailExp| for tau 0.15-0.65: {mid.min():.3f}-{mid.max():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["hv", "matched", "target", "audit", "sensitivity"])
    a = ap.parse_args()
    for k, f in [("hv", table_hv), ("matched", table_matched),
                 ("target", table_target), ("audit", table_audit),
                 ("sensitivity", table_sensitivity)]:
        if a.only in (None, k):
            f()


if __name__ == "__main__":
    main()
