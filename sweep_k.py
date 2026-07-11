"""E3 -- wrong-k robustness sweep (analyst budget != true ring size).

For each (cell, seed) the true ring size k* is known. An analyst rarely knows it:
they pick a budget k. This sweep solves the frozen anomaly QUBO at
k = round(mult * k*) for mult in {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} and records how
detection degrades on either side of k*. The two failure modes are opposite:

  * under-budget (mult < 1): |S| < |ring|, so recall is capped below 1 by
    construction -- you cannot recover the whole ring with too small a budget.
  * over-budget (mult > 1): recall recovers (S can now contain the whole ring)
    but precision collapses, because the surplus slots fill with honest/decoy
    accounts. This is the "over-budget recovery vs precision collapse" trade-off.

Design decisions (frozen for this sweep)
----------------------------------------
- alpha recalibration: RECOMPUTE per k. The frozen pipeline sets
  alpha = signal_alpha(W, k) at the *operative* k, so an analyst who chooses
  budget k also calibrates the penalty to k. run_method computes alpha internally
  from inst.k via solvers._alpha_for(alpha=None), so injecting a wrong k through a
  k-swapped Instance recalibrates alpha automatically -- no override, no plumbing.
- k injection: build the instance ONCE per (cell, seed), then evaluate each k on a
  shallow dataclasses.replace(inst, k=k) copy. W / W_anom / ring / decoy / G are
  shared (read-only); only k changes. This keeps every metric byte-identical to the
  E1 path because it goes through the same benchmark_run.run_method.
- recall / precision are measured against the TRUE ring (size k*), never against k.
  So recall plateaus at 1 once k >= k* and S covers the ring; precision falls as the
  denominator |S| = k grows past k*.
- method set: topk_degree, greedy, sa, milp. flowscope is omitted (its k-binding is
  ambiguous -- it routes G, not a hard cardinality k). MILP is kept but may hit its
  time limit at the largest k on dense W; that shows up honestly as reduced
  feasibility / larger opt_gap rather than being hidden.

Out: results/k_sweep.csv, figures/fig_k_sensitivity.png

Usage
-----
# fast smoke test (1 cell, 2 seeds, tiny anneals)
python sweep_k.py
# full E3 run
python sweep_k.py --cells 3 --nseeds 20 --k-mult 0.5 0.75 1.0 1.25 1.5 2.0
"""
from __future__ import annotations
import time
from dataclasses import replace
import numpy as np
import pandas as pd

from benchmark import Cell, make_instance
from benchmark_run import run_method

# Same 3 curated cells as the epsilon sweep, so the ablations share a difficulty
# axis in the paper: density 0.10 / 1 decoy, amount ratios hardest -> easy-magnitude.
DEFAULT_CELLS = [Cell(1.0, 0.10, 1), Cell(2.0, 0.10, 1), Cell(8.0, 0.10, 1)]
DEFAULT_KMULT = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
# flowscope intentionally excluded (ambiguous k-binding); milp kept but may cap out.
DEFAULT_METHODS = ["topk_degree", "greedy", "sa", "milp"]


def _round_k(mult: float, kstar: int, N: int) -> int:
    """Deterministic half-up rounding (avoids numpy/py banker's rounding surprises
    at *.5), clamped to the feasible budget range [1, N]."""
    k = int(np.floor(mult * kstar + 0.5))
    return max(1, min(k, N))


def _k_grid(kstar: int, N: int, mults):
    """Map multipliers -> concrete k values, clamp to [1, N], drop duplicates that
    collapse after rounding while preserving (mult, k) provenance and order."""
    seen, grid = set(), []
    for m in mults:
        k = _round_k(m, kstar, N)
        if k in seen:
            continue
        seen.add(k)
        grid.append((m, k))
    return grid


def sweep(cells, seeds, k_mults=DEFAULT_KMULT, methods=DEFAULT_METHODS,
          objective="anomaly", reads=200, sweeps=1200, repeats=3,
          milp_time_limit=10.0, verbose=True) -> pd.DataFrame:
    """For each (cell, seed): build once, sweep the budget k around the true k*,
    solve with each method (alpha recomputed at each k), record detection quality."""
    rows = []
    for ci, cell in enumerate(cells):
        cell_id = f"r{cell.amount_ratio:g}_d{cell.background_density:g}_k{cell.n_decoys}"
        if verbose:
            print(f"  cell {ci+1}/{len(cells)}  {cell_id} ...", flush=True)
        for seed in seeds:
            inst = make_instance(cell, seed)
            kstar = inst.k
            N = inst.toy.params.N
            for mult, k in _k_grid(kstar, N, k_mults):
                inst_k = replace(inst, k=k)   # shallow copy, only k changes
                ctx = {
                    "cell_id": cell_id,
                    "amount_ratio": cell.amount_ratio,
                    "background_density": cell.background_density,
                    "n_decoys": cell.n_decoys,
                    "seed": seed, "k_star": kstar, "k_mult": mult, "k": k,
                }
                for m in methods:
                    r = run_method(m, inst_k, objective=objective,
                                   repeats=repeats, reads=reads, sweeps=sweeps,
                                   milp_time_limit=milp_time_limit)
                    r.pop("_tts_cache", None)
                    r.pop("S", None)
                    r.update(ctx)
                    rows.append(r)
    return pd.DataFrame(rows)


def plot_k_sensitivity(df: pd.DataFrame, path=None):
    """Two-row grid: recall (top) and precision (bottom) vs budget multiplier k/k*,
    one column per cell, one line per method. A dashed vertical at k/k* = 1 marks the
    true ring size; the region to its right is over-budget. The intended read is the
    diagonal contrast -- recall climbs to a plateau as the budget crosses k* (top),
    while precision falls away on the same crossing (bottom)."""
    import matplotlib.pyplot as plt

    cell_order = (df[["cell_id", "amount_ratio"]].drop_duplicates()
                  .sort_values("amount_ratio")["cell_id"].tolist())
    methods = list(df["method"].unique())
    cmap = plt.get_cmap("tab10")
    color = {m: cmap(i % 10) for i, m in enumerate(methods)}

    g = (df.groupby(["cell_id", "k_mult", "method"])
           .agg(recall=("recall", "mean"), precision=("precision", "mean"))
           .reset_index())

    ncols = len(cell_order)
    fig, axes = plt.subplots(2, ncols, figsize=(4.6 * ncols, 7.4),
                             squeeze=False, sharex=True, sharey=True)

    for cj, cid in enumerate(cell_order):
        gc = g[g["cell_id"] == cid]
        for row, metric in enumerate(("recall", "precision")):
            ax = axes[row][cj]
            for m in methods:
                s = gc[gc["method"] == m].sort_values("k_mult")
                if not len(s):
                    continue
                ax.plot(s["k_mult"], s[metric], marker="o", lw=1.7,
                        color=color[m], label=m)
            ax.axvline(1.0, ls="--", color="#555555", lw=1, alpha=0.8)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_title(cid, fontsize=10)
            if row == 1:
                ax.set_xlabel(r"budget multiplier $k / k^{*}$")
            if cj == 0:
                ax.set_ylabel(f"{metric}")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Wrong-k robustness: over-budget recall recovery (top) vs "
                 "precision collapse (bottom); dashed = true ring size", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=1,
                    help="number of curated cells (1..3). Full E3 uses 3.")
    ap.add_argument("--nseeds", type=int, default=2,
                    help="number of TEST_SEEDS. Full E3 uses 20.")
    ap.add_argument("--k-mult", dest="k_mult", type=float, nargs="+",
                    default=DEFAULT_KMULT,
                    help="budget multipliers relative to the true ring size k*.")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--reads", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=1200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--milp-time-limit", dest="milp_time_limit", type=float,
                    default=10.0)
    args = ap.parse_args()

    from seeds import TEST_SEEDS
    cells = DEFAULT_CELLS[:max(1, min(args.cells, len(DEFAULT_CELLS)))]
    seeds = list(TEST_SEEDS)[:args.nseeds]

    print(f"k sweep: {len(cells)} cells x {len(seeds)} seeds x "
          f"{len(args.k_mult)} multipliers x {len(args.methods)} methods "
          f"(mults={args.k_mult})")
    t0 = time.perf_counter()
    df = sweep(cells, seeds, k_mults=args.k_mult, methods=args.methods,
               reads=args.reads, sweeps=args.sweeps, repeats=args.repeats,
               milp_time_limit=args.milp_time_limit)

    for _d in ("results", "figures"):
        Path(_d).mkdir(parents=True, exist_ok=True)
    df.to_csv("results/k_sweep.csv", index=False)
    plot_k_sensitivity(df, "figures/fig_k_sensitivity.png")

    summ = (df.groupby(["cell_id", "method", "k_mult"])
              .agg(recall=("recall", "mean"), precision=("precision", "mean"),
                   f1=("f1", "mean"), feasible_rate=("feasible_rate", "mean"),
                   decoy_caught=("decoy_caught", "mean"))
              .reset_index())
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summ.round(3).to_string(index=False))
    print(f"\nwrote results/k_sweep.csv, figures/fig_k_sensitivity.png "
          f"({time.perf_counter()-t0:.0f}s)")