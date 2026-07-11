"""C3 -- alpha (cardinality-penalty) sensitivity: the 1-D recall-vs-alpha curve.

alpha weights the |S| = k penalty against the density objective. Too small and the
cardinality constraint breaks (|S| != k); too large and the penalty swamps the flow
signal so every k-subset looks alike and recall collapses. The frozen choice is
signal_alpha (alpha set just above the (k+1)-th highest weighted degree). This sweep
draws recall as alpha moves away from signal_alpha in both directions and marks two
reference points: alpha = signal_alpha (the frozen operating point, recall ~0.99) and
alpha = N (the theoretical worst-case bound, ~40x larger, recall ~0.39).

Design (frozen, matches the rest of the pipeline)
-------------------------------------------------
- The x-axis is a MULTIPLIER on signal_alpha, not an absolute alpha. That is the
  size-transferable axis calibrate_solver already uses, so signal_alpha sits at 1.0
  on every instance regardless of k. alpha = N lands at a different multiplier per
  instance; its mean position (mean of N / signal_alpha) is drawn as a marker.
- One solve per (alpha, instance) via calibrate_solver.setting_quality, at the frozen
  default beta (beta_scale = 1.0). No new solve path -- byte-identical machinery to the
  calibration sweep, so the curve is consistent with the calibration heatmap.
- Reportable numbers: a single representative cell (2.0, 0.10, 1) averaged over
  TEST_SEEDS (the same seed pool as the E1 results).

Out: results/alpha_sweep.csv, figures/fig_alpha_sensitivity.png

Usage
-----
# fast smoke test (few seeds, tiny anneals)
python sweep_alpha.py --nseeds 3 --reads 150 --sweeps 800
# full C3 figure
python sweep_alpha.py --nseeds 20 --reads 300 --sweeps 2000
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

from benchmark import Cell, make_instance
from calibrate_solver import setting_quality
from qubo import signal_alpha

DEFAULT_CELL = Cell(2.0, 0.10, 1)   # the representative cell used for calibration
DEFAULT_ALPHA_MULTS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def sweep(cell=DEFAULT_CELL, seeds=range(100, 120),
          alpha_mults=DEFAULT_ALPHA_MULTS, backend="sa", objective="anomaly",
          reads=300, sweeps=2000, solve_seed=0, beta_scale=1.0, verbose=True):
    """Recall + feasible-rate vs alpha_mult, averaged over the cell's instances.
    Returns (df, alpha_N_mult, mean_signal): the sweep frame, the mean multiplier at
    which alpha == N (for the reference marker), and the mean signal_alpha (so the
    CSV can carry the absolute alpha for each multiplier)."""
    insts = [make_instance(cell, s) for s in seeds]

    # where does alpha = N sit, measured in units of signal_alpha, on average?
    sigs, ratios = [], []
    for inst in insts:
        a = signal_alpha(inst.objective(objective), inst.k)
        sigs.append(a)
        ratios.append(inst.toy.params.N / a if a > 0 else float("nan"))
    mean_signal = float(np.nanmean(sigs))
    alpha_N_mult = float(np.nanmean(ratios))

    rows = []
    for am in alpha_mults:
        q = setting_quality(backend, insts, am, beta_scale, objective=objective,
                            reads=reads, sweeps=sweeps, seed=solve_seed)
        q["alpha_value"] = am * mean_signal
        rows.append(q)
        if verbose:
            print(f"  alpha_mult={am:>6g}  recall={q['recall']:.3f}  "
                  f"feasible={q['feasible_rate']:.2f}  |S|~{q['mean_size']:.1f}",
                  flush=True)
    return pd.DataFrame(rows), alpha_N_mult, mean_signal


def plot_alpha_sensitivity(df: pd.DataFrame, alpha_N_mult: float, path=None,
                           backend="sa"):
    """Recall (solid) and cardinality feasible-rate (dashed) vs alpha_mult on a log
    x-axis. Two vertical references: alpha = signal_alpha at multiplier 1.0 (the
    frozen operating point) and alpha = N at its mean multiplier (the washed-out
    worst-case bound). The recall plateau around 1.0 and its collapse toward the
    alpha = N marker are the figure's message."""
    import matplotlib.pyplot as plt

    d = df.sort_values("alpha_mult")
    x = d["alpha_mult"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot(x, d["recall"], "o-", color="#1f77b4", lw=1.9, label="recall")
    ax.plot(x, d["feasible_rate"], "s--", color="#7f7f7f", lw=1.3, alpha=0.8,
            label="feasible rate |S|=k")

    ax.axvline(1.0, ls="--", color="#2ca02c", lw=1.2, alpha=0.9)
    ax.text(1.0, 1.02, r"$\alpha=\mathrm{signal\_alpha}$", color="#2ca02c",
            fontsize=8.5, ha="center", va="bottom")
    if np.isfinite(alpha_N_mult):
        ax.axvline(alpha_N_mult, ls="--", color="#d62728", lw=1.2, alpha=0.9)
        ax.text(alpha_N_mult, 1.02, r"$\alpha=N$", color="#d62728",
                fontsize=8.5, ha="center", va="bottom")

    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel(r"$\alpha$  (multiple of signal\_alpha)")
    ax.set_ylabel("recall  /  feasible rate")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(f"Alpha sensitivity ({backend.upper()}): recall peaks at "
                 r"signal\_alpha and washes out toward $\alpha=N$", fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sa", choices=["sa", "orbit"])
    ap.add_argument("--nseeds", type=int, default=20,
                    help="number of TEST_SEEDS to average over (full C3 uses 20).")
    ap.add_argument("--alpha-mults", dest="alpha_mults", type=float, nargs="+",
                    default=DEFAULT_ALPHA_MULTS,
                    help="alpha multipliers relative to signal_alpha.")
    ap.add_argument("--reads", type=int, default=300)
    ap.add_argument("--sweeps", type=int, default=2000)
    ap.add_argument("--solve-seed", dest="solve_seed", type=int, default=0)
    ap.add_argument("--objective", default="anomaly", choices=["anomaly", "raw"])
    args = ap.parse_args()

    from seeds import TEST_SEEDS
    seeds = list(TEST_SEEDS)[:args.nseeds]

    print(f"alpha sweep: cell={DEFAULT_CELL}, {len(seeds)} seeds, "
          f"{len(args.alpha_mults)} alpha multipliers, backend={args.backend}")
    t0 = time.perf_counter()
    df, alpha_N_mult, mean_signal = sweep(
        DEFAULT_CELL, seeds, alpha_mults=args.alpha_mults, backend=args.backend,
        objective=args.objective, reads=args.reads, sweeps=args.sweeps,
        solve_seed=args.solve_seed)

    for _d in ("results", "figures"):
        Path(_d).mkdir(parents=True, exist_ok=True)
    df.to_csv("results/alpha_sweep.csv", index=False)
    plot_alpha_sensitivity(df, alpha_N_mult, "figures/fig_alpha_sensitivity.png",
                           backend=args.backend)

    print(f"\nmean signal_alpha={mean_signal:.3f}; alpha=N sits at "
          f"~{alpha_N_mult:.1f}x signal_alpha")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df[["alpha_mult", "alpha_value", "recall", "feasible_rate",
                  "mean_size"]].round(3).to_string(index=False))
    print(f"\nwrote results/alpha_sweep.csv, figures/fig_alpha_sensitivity.png "
          f"({time.perf_counter()-t0:.0f}s)")