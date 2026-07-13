"""Regenerate the public (Variant B) figures from the frozen CSVs.

Strips every ORBIT row and produces title-free figures with the SAME filenames
the manuscript includes. Run after any re-freeze and before pushing figures to
the public repository or Zenodo.

Inputs (frozen, read-only)
--------------------------
  results/benchmark_results.csv         E1 grid (orbit rows dropped here)
  results/sampler_benchmark.csv         per-seed sampler benchmark (preferred)
  results/sampler_benchmark_summary.csv fallback if the per-seed file is absent
  results/scaling_results.csv           E4 scaling

Outputs (same names as before)
------------------------------
  figures/fig_phase_recall.png          3 panels by decoy count, recall vs ratio
  figures/fig_phase_f1.png              same, F1
  figures/fig_phase_objective.png       same, objective
  figures/fig_paired_stats.png          paired sa - comparator forest plot
  results/paired_stats_recall.csv       the numbers behind fig_paired_stats
  figures/fig_sampler_scaling.png       sampler recall vs N
  figures/fig_scaling_phases.png        method recall and wall time vs N

NOT regenerated on purpose: fig_confidence_orbit.png and fig_diversity_orbit.png
are wholly ORBIT figures; delete them from the public tree instead.

Usage
-----
    python regen_public_figures.py
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXCLUDE = {"orbit"}
RNG = np.random.default_rng(0)
GRID_CSV = "results/benchmark_results.csv"
SAMPLER_CSV = "results/sampler_benchmark.csv"
SAMPLER_SUMMARY_CSV = "results/sampler_benchmark_summary.csv"
SCALING_CSV = "results/scaling_results.csv"
FIGDIR = Path("figures")

METHOD_ORDER = ["topk_degree", "greedy", "local_search", "milp", "sa", "flowscope"]
PAIRED_COMPARATORS = ["topk_degree", "milp", "greedy", "local_search", "flowscope"]
INSTANCE_KEY = ["amount_ratio", "background_density", "n_decoys", "seed"]


def _ci95(x: np.ndarray, boot: int = 5000):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    m = RNG.choice(x, size=(boot, x.size), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _save(fig, name: str) -> None:
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


# ---------------------------------------------------------------------------
# 1. PHASE FIGURES (recall / f1 / objective vs amount ratio, by decoy count)
# ---------------------------------------------------------------------------
def phase_figure(df: pd.DataFrame, value: str, fname: str) -> None:
    decoys = sorted(df.n_decoys.unique())
    ratios = sorted(df.amount_ratio.unique())
    methods = [m for m in METHOD_ORDER if m in set(df.method)] + sorted(
        set(df.method) - set(METHOD_ORDER))
    fig, axes = plt.subplots(1, len(decoys), figsize=(3.6 * len(decoys), 3.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, nd in zip(axes, decoys):
        sub = df[df.n_decoys == nd]
        for m in methods:
            g = sub[sub.method == m]
            mu = [g[g.amount_ratio == r][value].mean() for r in ratios]
            lo, hi = zip(*[_ci95(g[g.amount_ratio == r][value].values)
                           for r in ratios])
            ax.plot(ratios, mu, marker="o", ms=4, label=m)
            ax.fill_between(ratios, lo, hi, alpha=0.15)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ratios)
        ax.set_xticklabels([f"{r:g}" for r in ratios])
        ax.set_xlabel("illicit / honest amount ratio")
        label = {0: "0 decoys", 1: "1 decoy"}.get(nd, f"{nd} decoys")
        ax.text(0.03, 0.97, label, transform=ax.transAxes, va="top", fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(value.replace("_", " "))
    axes[-1].legend(fontsize=7, frameon=False, loc="lower right")
    _save(fig, fname)


# ---------------------------------------------------------------------------
# 2. PAIRED FOREST PLOT (sa - comparator) + CSV
# ---------------------------------------------------------------------------
def paired_stats(df: pd.DataFrame) -> None:
    from scipy.stats import wilcoxon
    piv = df.pivot_table(index=INSTANCE_KEY, columns="method", values="recall")
    rows = []
    for m in PAIRED_COMPARATORS:
        if m not in piv or "sa" not in piv:
            continue
        d = (piv["sa"] - piv[m]).dropna().values
        lo, hi = _ci95(d, boot=10_000)
        try:
            p = float(wilcoxon(d).pvalue)
        except Exception:
            p = float("nan")
        rows.append(dict(contrast=f"sa - {m}", mean_diff=float(d.mean()),
                         ci_lo=lo, ci_hi=hi,
                         d_z=float(d.mean() / d.std(ddof=1)),
                         wilcoxon_p=p, n=int(d.size)))
    tab = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    tab.to_csv("results/paired_stats_recall.csv", index=False)
    print("  -> results/paired_stats_recall.csv")

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ys = np.arange(len(tab))[::-1]
    ax.axvline(0.0, color="gray", lw=1, ls="--")
    ax.errorbar(tab.mean_diff, ys,
                xerr=[tab.mean_diff - tab.ci_lo, tab.ci_hi - tab.mean_diff],
                fmt="o", ms=5, capsize=3, lw=1.4)
    for y, (_, r) in zip(ys, tab.iterrows()):
        ax.annotate(f"$d_z$ = {r.d_z:+.2f}",
                    (max(r.ci_hi, 0.003) + 0.006, y), va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([c.replace("sa - ", "sa $-$ ") for c in tab.contrast])
    ax.set_xlabel("paired recall difference (sa $-$ comparator)")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, "fig_paired_stats.png")


# ---------------------------------------------------------------------------
# 3. SAMPLER SCALING (recall vs N per sampler)
# ---------------------------------------------------------------------------
def sampler_figure() -> None:
    per_seed = Path(SAMPLER_CSV).exists()
    df = pd.read_csv(SAMPLER_CSV if per_seed else SAMPLER_SUMMARY_CSV)
    df = df[~df.sampler.isin(EXCLUDE)]
    samplers = sorted(df.sampler.unique())
    Ns = sorted(df.N.unique())
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for s in samplers:
        g = df[df.sampler == s]
        mu = [g[g.N == n].recall.mean() for n in Ns]
        ax.plot(Ns, mu, marker="o", ms=4, label=s.replace("dwave_", ""))
        if per_seed:
            lo, hi = zip(*[_ci95(g[g.N == n].recall.values) for n in Ns])
            ax.fill_between(Ns, lo, hi, alpha=0.12)
    ax.set_xlabel("network size $N$")
    ax.set_ylabel("recall")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    _save(fig, "fig_sampler_scaling.png")


# ---------------------------------------------------------------------------
# 4. SCALING PHASES (method recall and wall time vs N)
# ---------------------------------------------------------------------------
def scaling_figure() -> None:
    df = pd.read_csv(SCALING_CSV)
    df = df[~df.method.isin(EXCLUDE)]
    methods = [m for m in ["local_search", "milp", "sa"] if m in set(df.method)] \
        + sorted(set(df.method) - {"local_search", "milp", "sa"})
    Ns = sorted(df.N.unique())
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for m in methods:
        g = df[df.method == m]
        mu = [g[g.N == n].recall.mean() for n in Ns]
        lo, hi = zip(*[_ci95(g[g.N == n].recall.values) for n in Ns])
        axA.plot(Ns, mu, marker="o", ms=4, label=m)
        axA.fill_between(Ns, lo, hi, alpha=0.15)
        w = [g[g.N == n].wall_s_median.median() for n in Ns]
        axB.plot(Ns, w, marker="o", ms=4, label=m)
    axA.set_xlabel("network size $N$")
    axA.set_ylabel("recall")
    axA.set_ylim(-0.02, 1.02)
    axA.grid(alpha=0.25)
    axA.legend(fontsize=8, frameon=False)
    axA.text(0.02, 0.96, "(a)", transform=axA.transAxes, va="top", fontsize=11)
    axB.set_yscale("log")
    axB.set_xlabel("network size $N$")
    axB.set_ylabel("median wall time (s)")
    axB.grid(alpha=0.25, which="both")
    axB.text(0.02, 0.96, "(b)", transform=axB.transAxes, va="top", fontsize=11)
    _save(fig, "fig_scaling_phases.png")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("regenerating public figures (ORBIT stripped, no titles)")
    grid = pd.read_csv(GRID_CSV)
    n_orbit = int((grid.method.isin(EXCLUDE)).sum())
    grid = grid[~grid.method.isin(EXCLUDE)]
    print(f"  grid: {len(grid)} rows kept, {n_orbit} orbit rows dropped")
    phase_figure(grid, "recall", "fig_phase_recall.png")
    phase_figure(grid, "f1", "fig_phase_f1.png")
    obj_col = "objective_median" if "objective_median" in grid.columns else "objective"
    phase_figure(grid.rename(columns={obj_col: "objective"})
                 if obj_col != "objective" else grid,
                 "objective", "fig_phase_objective.png")
    paired_stats(grid)
    if Path(SAMPLER_CSV).exists() or Path(SAMPLER_SUMMARY_CSV).exists():
        sampler_figure()
    else:
        print("  sampler CSV not found; skipping fig_sampler_scaling.png")
    if Path(SCALING_CSV).exists():
        scaling_figure()
    else:
        print("  scaling CSV not found; skipping fig_scaling_phases.png")
    print("done. Remember: delete fig_confidence_orbit.png and "
          "fig_diversity_orbit.png from the public tree; do not regenerate them.")