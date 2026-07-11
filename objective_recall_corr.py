"""E2.11 -- objective-recall (anti)correlation. Referee response plan, Step 3.

The question this settles
-------------------------
The paper claims objective mismatch: optimizing the flow-aware density
objective does not optimize detection. That claim needs one number attached
to it. This script computes it from the frozen grid, with no new solves.

Two different correlations, reported separately because they answer
different questions:

  WITHIN-INSTANCE (the headline). For each grid instance
  (amount_ratio, background_density, n_decoys, seed), Spearman rho between
  objective and recall ACROSS METHODS. If the objective were a good proxy
  for detection, methods achieving higher objective on an instance would
  also achieve higher recall on it, and rho would be positive. A clearly
  negative mean rho, with a stratified-bootstrap CI excluding zero, is the
  quantitative form of the objective-mismatch claim.

  WITHIN-METHOD (the control). For each method, Spearman rho between
  objective and recall ACROSS INSTANCES. This mostly tracks instance
  difficulty (easy instances give both high objective and high recall) and
  is expected to be positive. Reporting it prevents the two questions from
  being conflated.

Decision rule (pre-registered in REFEREE_RESPONSE_PLAN.md, Step 3): if the
mean within-instance rho is not clearly negative with a CI excluding zero,
the objective-mismatch reframing is wrong and the plan changes.

Inputs   results/benchmark_results.csv   (frozen; 36 cells x 20 seeds x methods)
Outputs  results/objective_recall_corr.csv          per-instance rho
         results/objective_recall_corr_summary.csv  means + stratified bootstrap CIs
         figures/fig_objective_vs_recall.png        scatter, one point per
                                                    (method, instance)

Usage
-----
    python objective_recall_corr.py
    python objective_recall_corr.py --input results/benchmark_results.csv --boot 10000
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

CELL_KEYS = ["amount_ratio", "background_density", "n_decoys"]
INSTANCE_KEYS = CELL_KEYS + ["seed"]


# ---------------------------------------------------------------------------
# Spearman rho without scipy (average ranks for ties)
# ---------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties share the mean of their rank block."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # average tied blocks
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def spearman_rho(x, y) -> float:
    """Spearman rank correlation. NaN when either input is constant or n < 3."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


# ---------------------------------------------------------------------------
# within-instance rho: across methods, one rho per grid instance
# ---------------------------------------------------------------------------
def within_instance_rho(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(INSTANCE_KEYS, sort=True):
        rho = spearman_rho(g["objective"].to_numpy(), g["recall"].to_numpy())
        rows.append(dict(zip(INSTANCE_KEYS, keys),
                         n_methods=int(g["method"].nunique()),
                         rho=rho))
    out = pd.DataFrame(rows)
    n_nan = int(out["rho"].isna().sum())
    if n_nan:
        warnings.warn(f"{n_nan}/{len(out)} instances have undefined rho "
                      "(constant objective or recall across methods); "
                      "they are excluded from the mean and the bootstrap.")
    return out


# ---------------------------------------------------------------------------
# stratified bootstrap over instances (seeds within cell, then cells)
# ---------------------------------------------------------------------------
def stratified_bootstrap_mean(per_instance: pd.DataFrame, value_col: str = "rho",
                              n_boot: int = 10_000, rng_seed: int = 0):
    """Mean of `value_col` with a two-level stratified bootstrap CI.

    Within each replicate: resample cells with replacement, and within each
    drawn cell resample its per-seed values with replacement. This respects
    the grid structure instead of pooling 36 heterogeneous cells into one bag.
    Returns (mean, lo, hi) at 95%.
    """
    d = per_instance.dropna(subset=[value_col])
    cells = {k: g[value_col].to_numpy()
             for k, g in d.groupby(CELL_KEYS, sort=True)}
    cell_arrays = list(cells.values())
    n_cells = len(cell_arrays)
    if n_cells == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(np.mean([a.mean() for a in cell_arrays]))

    rng = np.random.default_rng(rng_seed)
    reps = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_cells, size=n_cells)
        means = np.empty(n_cells, dtype=float)
        for i, ci in enumerate(idx):
            a = cell_arrays[ci]
            means[i] = a[rng.integers(0, len(a), size=len(a))].mean()
        reps[b] = means.mean()
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return point, float(lo), float(hi)


# ---------------------------------------------------------------------------
# within-method rho: across instances, one rho per method (the control)
# ---------------------------------------------------------------------------
def within_method_rho(df: pd.DataFrame, n_boot: int = 10_000,
                      rng_seed: int = 1) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(rng_seed)
    for method, g in df.groupby("method", sort=True):
        g = g.dropna(subset=["objective", "recall"])
        rho = spearman_rho(g["objective"].to_numpy(), g["recall"].to_numpy())
        # bootstrap over instances, stratified by cell
        cells = {k: gg[["objective", "recall"]].to_numpy()
                 for k, gg in g.groupby(CELL_KEYS, sort=True)}
        arrays = list(cells.values())
        reps = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(arrays), size=len(arrays))
            chunks = []
            for ci in idx:
                a = arrays[ci]
                chunks.append(a[rng.integers(0, len(a), size=len(a))])
            samp = np.vstack(chunks)
            reps.append(spearman_rho(samp[:, 0], samp[:, 1]))
        reps = np.asarray(reps, dtype=float)
        reps = reps[np.isfinite(reps)]
        lo, hi = (np.percentile(reps, [2.5, 97.5]) if len(reps)
                  else (float("nan"), float("nan")))
        rows.append(dict(method=method, rho=rho,
                         rho_lo=float(lo), rho_hi=float(hi),
                         n_instances=int(len(g))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def plot_scatter(df: pd.DataFrame, path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    methods = sorted(df["method"].unique())
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(methods):
        g = df[df["method"] == m]
        ax.scatter(g["objective"], g["recall"], s=14, alpha=0.45,
                   color=cmap(i % 10), label=m, linewidths=0)
    ax.set_xlabel("objective (induced anomaly weight)")
    ax.set_ylabel("recall")
    ax.set_title("Objective vs recall, one point per (method, instance)")
    ax.legend(fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default="results/benchmark_results.csv",
                    help="frozen grid CSV (one row per cell x seed x method)")
    ap.add_argument("--boot", type=int, default=10_000,
                    help="bootstrap replicates for the CIs")
    ap.add_argument("--rng-seed", type=int, default=0, dest="rng_seed")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"missing {src}; run the grid first "
                 "(python benchmark_run.py --full ...)")
    df = pd.read_csv(src)
    need = set(INSTANCE_KEYS + ["method", "objective", "recall"])
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"{src} lacks required columns: {sorted(missing)}")

    for _d in ("results", "figures"):
        Path(_d).mkdir(parents=True, exist_ok=True)

    n_cells = df.groupby(CELL_KEYS).ngroups
    n_seeds = df["seed"].nunique()
    methods = sorted(df["method"].unique())
    print(f"grid: {n_cells} cells x {n_seeds} seeds x {len(methods)} methods "
          f"({len(df)} rows)\nmethods: {methods}")

    # ---- within-instance (headline) ----
    per_inst = within_instance_rho(df)
    per_inst.to_csv("results/objective_recall_corr.csv", index=False)
    mean_rho, lo, hi = stratified_bootstrap_mean(per_inst, "rho",
                                                 n_boot=args.boot,
                                                 rng_seed=args.rng_seed)
    frac_neg = float((per_inst["rho"].dropna() < 0).mean())
    print("\n== within-instance Spearman rho (objective vs recall, "
          "across methods) ==")
    print(f"mean rho = {mean_rho:+.3f}   95% stratified bootstrap CI "
          f"[{lo:+.3f}, {hi:+.3f}]   ({args.boot} replicates)")
    print(f"fraction of instances with rho < 0: {frac_neg:.3f} "
          f"(n = {int(per_inst['rho'].notna().sum())})")

    # ---- within-method (control) ----
    per_method = within_method_rho(df, n_boot=max(1000, args.boot // 5),
                                   rng_seed=args.rng_seed + 1)
    print("\n== within-method Spearman rho (objective vs recall, "
          "across instances; difficulty control) ==")
    print(per_method.round(3).to_string(index=False))

    # ---- summary CSV ----
    summary = pd.concat([
        pd.DataFrame([dict(scope="within_instance", method="all",
                           rho=mean_rho, rho_lo=lo, rho_hi=hi,
                           n_instances=int(per_inst["rho"].notna().sum()))]),
        per_method.assign(scope="within_method")[
            ["scope", "method", "rho", "rho_lo", "rho_hi", "n_instances"]],
    ], ignore_index=True)
    summary.to_csv("results/objective_recall_corr_summary.csv", index=False)

    # ---- figure ----
    plot_scatter(df, "figures/fig_objective_vs_recall.png")

    print("\nwrote results/objective_recall_corr.csv, "
          "results/objective_recall_corr_summary.csv, "
          "figures/fig_objective_vs_recall.png")

    # ---- pre-registered decision rule ----
    if np.isfinite(hi) and hi < 0:
        print("\nDECISION RULE: mean within-instance rho is negative with a CI "
              "excluding zero. The objective-mismatch framing is supported.")
    elif np.isfinite(lo) and lo > 0:
        print("\nDECISION RULE: mean within-instance rho is POSITIVE with a CI "
              "excluding zero. The objective-mismatch framing is NOT supported; "
              "stop and reassess (REFEREE_RESPONSE_PLAN.md, Step 3).")
    else:
        print("\nDECISION RULE: CI includes zero. The correlation evidence is "
              "inconclusive on its own; rely on the exact-optimum experiment "
              "(E2.10) and state this number as-is.")
