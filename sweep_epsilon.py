"""E2 -- preprocessing-leak (epsilon) sensitivity sweep.

Rebuilds G' across a range of prune thresholds epsilon under both normalisation
schemes (robust = frozen pipeline, global_max = leaky legacy), solves the frozen
anomaly QUBO, and records detection quality alongside G' composition (how many
honest vs illicit accounts still have any incident edge). The honest-survivor
fraction collapsing toward 0 as epsilon rises -- fastest under global_max -- is
the leak; this turns it into a controlled curve.

Notes
-----
- Uses make_instance(cell, seed, epsilon=eps, norm=norm): make_instance DOES take
  epsilon and correctly propagates it into the anomaly objective W_anom (built from
  the pruned G'). Rebuilding the pipeline by hand would drop W_anom or default to
  the leaky norm.
- Per-method metrics reuse benchmark_run.run_method, so recall/precision/f1/objective
  match the E1 main table exactly.
- Structural stats come from the objective matrix W, not the full QUBO Q: the
  cardinality penalty makes every off-diagonal of Q nonzero, so Q density is
  epsilon-invariant; W's couplings are what epsilon prunes.

Out: results/epsilon_sweep.csv, figures/fig_epsilon_tradeoff.png

Usage
-----
# fast smoke test (1 cell, 2 seeds, tiny anneals, both norms)
python sweep_epsilon.py
# full E2 run
python sweep_epsilon.py --cells 3 --nseeds 20 --eps 0.0 0.01 0.02 0.05 0.1 0.2
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

from benchmark import Cell, make_instance
from benchmark_run import run_method
from leak_repro import survivor_counts

# 3 curated cells: density 0.10 / 1 decoy, amount ratios hardest -> easy-magnitude.
DEFAULT_CELLS = [Cell(1.0, 0.10, 1), Cell(2.0, 0.10, 1), Cell(8.0, 0.10, 1)]
DEFAULT_EPS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
DEFAULT_NORMS = ["robust", "global_max"]
DEFAULT_METHODS = ["topk_degree", "sa", "milp"]


def _matrix_stats(W: np.ndarray):
    """Coupling structure of the objective matrix W (epsilon-sensitive):
    (n_couplings, density, dyn_range) over the upper triangle."""
    N = W.shape[0]
    off = W[np.triu_indices(N, k=1)]
    nz = off[off != 0]
    n_couplings = int(nz.size)
    possible = N * (N - 1) // 2
    density = n_couplings / possible if possible else 0.0
    if nz.size:
        amag = np.abs(nz)
        dyn_range = float(amag.max() / amag.min()) if amag.min() > 0 else float("inf")
    else:
        dyn_range = float("nan")
    return n_couplings, density, dyn_range


def sweep(cells, seeds, eps_values, norms=DEFAULT_NORMS, methods=DEFAULT_METHODS,
          objective="anomaly", reads=200, sweeps=1200, repeats=3,
          milp_time_limit=10.0, verbose=True) -> pd.DataFrame:
    """For each (cell, seed, norm, epsilon): rebuild G' at that threshold, solve the
    frozen anomaly QUBO with each method, record detection + composition."""
    rows = []
    for ci, cell in enumerate(cells):
        cell_id = f"r{cell.amount_ratio:g}_d{cell.background_density:g}_k{cell.n_decoys}"
        if verbose:
            print(f"  cell {ci+1}/{len(cells)}  {cell_id} ...", flush=True)
        for seed in seeds:
            for norm in norms:
                for eps in eps_values:
                    inst = make_instance(cell, seed, epsilon=eps, norm=norm)
                    N = inst.toy.params.N
                    W = inst.objective(objective)
                    n_c, dens, dyn = _matrix_stats(W)
                    sc = survivor_counts(inst.Gp, inst.ring, N)
                    honest_frac = sc["honest_surviving"] / max(sc["honest_total"], 1)
                    illicit_frac = sc["illicit_surviving"] / max(sc["illicit_total"], 1)
                    ctx = {
                        "cell_id": cell_id,
                        "amount_ratio": cell.amount_ratio,
                        "background_density": cell.background_density,
                        "n_decoys": cell.n_decoys,
                        "seed": seed, "norm": norm, "epsilon": eps, "k": inst.k,
                        "gp_edges": sc["edges"],
                        "w_couplings": n_c, "w_density": dens, "w_dyn_range": dyn,
                        "honest_surviving": sc["honest_surviving"],
                        "honest_total": sc["honest_total"],
                        "honest_surv_frac": honest_frac,
                        "illicit_surviving": sc["illicit_surviving"],
                        "illicit_total": sc["illicit_total"],
                        "illicit_surv_frac": illicit_frac,
                    }
                    for m in methods:
                        r = run_method(m, inst, objective=objective,
                                       repeats=repeats, reads=reads, sweeps=sweeps,
                                       milp_time_limit=milp_time_limit)
                        r.pop("_tts_cache", None)
                        r.pop("S", None)
                        r.update(ctx)
                        rows.append(r)
    return pd.DataFrame(rows)


def plot_epsilon_tradeoff(df: pd.DataFrame, path=None, quality_method="sa",
                          leak_method="topk_degree", honest_thresh=0.5):
    """Grid of panels: one row per normalisation scheme, one column per cell.

    Averaging across cells hides the leak -- a non-leaky low-ratio cell cancels a
    leaky high-ratio one, flattening the honest-survivor curve above honest_thresh
    so the shaded leak-zone never fires. Each cell is therefore shown on its own.
    Left axis: recall (quality + trivial leak method) and precision (quality).
    Right axis: honest survivor fraction. A shaded band marks the epsilon range
    where THAT panel's honest survivors fall below honest_thresh (the over-prune /
    leak zone). One shared legend sits in the figure's lower-left corner."""
    import matplotlib.pyplot as plt

    norms = [n for n in ("robust", "global_max") if n in df["norm"].unique()]
    # order columns by leak severity (amount_ratio), not lexical cell_id
    cell_order = (df[["cell_id", "amount_ratio"]].drop_duplicates()
                  .sort_values("amount_ratio")["cell_id"].tolist())

    q = (df.groupby(["norm", "cell_id", "epsilon", "method"])
           .agg(recall=("recall", "mean"), precision=("precision", "mean"))
           .reset_index())
    # one honest-frac per (norm, cell, epsilon): dedupe method-duplicated rows first
    comp = (df.drop_duplicates(["norm", "cell_id", "epsilon", "seed"])
              .groupby(["norm", "cell_id", "epsilon"])["honest_surv_frac"]
              .mean().reset_index())

    nrows, ncols = len(norms), len(cell_order)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.0 * nrows),
                             squeeze=False, sharex=True)

    for ri, norm in enumerate(norms):
        for cj, cid in enumerate(cell_order):
            ax = axes[ri][cj]
            qn = q[(q["norm"] == norm) & (q["cell_id"] == cid)]
            cn = (comp[(comp["norm"] == norm) & (comp["cell_id"] == cid)]
                  .sort_values("epsilon"))
            eps = cn["epsilon"].to_numpy()
            hf = cn["honest_surv_frac"].to_numpy()

            def series(method, col):
                s = qn[qn["method"] == method].sort_values("epsilon")
                return s["epsilon"].to_numpy(), s[col].to_numpy()

            xq, rq = series(quality_method, "recall")
            l1, = ax.plot(xq, rq, "o-", color="#1f77b4", lw=1.8,
                          label=f"recall ({quality_method})")
            xp, pq = series(quality_method, "precision")
            l2, = ax.plot(xp, pq, "s--", color="#1f77b4", lw=1.2, alpha=0.7,
                          label=f"precision ({quality_method})")
            xl, rl = series(leak_method, "recall")
            l3, = ax.plot(xl, rl, "^-", color="#d62728", lw=1.8,
                          label=f"recall ({leak_method}, trivial)")

            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.25)
            if ri == nrows - 1:
                ax.set_xlabel(r"prune threshold $\epsilon$")
            if cj == 0:
                ax.set_ylabel(f"{norm}\nrecall / precision")
            if ri == 0:
                ax.set_title(cid, fontsize=10)

            ax2 = ax.twinx()
            l4, = ax2.plot(eps, hf, "d:", color="#2ca02c", lw=1.8,
                           label="honest survivor frac")
            ax2.set_ylim(-0.05, 1.05)
            ax2.tick_params(axis="y", labelcolor="#2ca02c")
            if cj == ncols - 1:
                ax2.set_ylabel("honest survivor fraction", color="#2ca02c")
            else:
                ax2.set_yticklabels([])

            leak_eps = eps[hf < honest_thresh]
            if leak_eps.size:
                ax.axvspan(leak_eps.min(), eps.max(), color="#d62728", alpha=0.07)

            sub_handles = [l1, l2, l3, l4]
            ax.legend(sub_handles, [h.get_label() for h in sub_handles],
                      loc="lower left", frameon=True, framealpha=0.9, fontsize=7)

    fig.suptitle("Preprocessing-leak sensitivity by cell: quality vs prune "
                 "threshold, with G' honest-survivor fraction "
                 f"(shaded = honest survivors < {honest_thresh:g})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=1,
                    help="number of curated cells (1..3). Full E2 uses 3.")
    ap.add_argument("--nseeds", type=int, default=2,
                    help="number of TEST_SEEDS. Full E2 uses 20.")
    ap.add_argument("--eps", type=float, nargs="+", default=DEFAULT_EPS,
                    help="prune thresholds to sweep (normalised scale).")
    ap.add_argument("--norms", nargs="+", default=DEFAULT_NORMS,
                    choices=["robust", "global_max"])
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

    print(f"epsilon sweep: {len(cells)} cells x {len(seeds)} seeds x "
          f"{len(args.norms)} norms x {len(args.eps)} eps x {len(args.methods)} methods")
    t0 = time.perf_counter()
    df = sweep(cells, seeds, args.eps, norms=args.norms, methods=args.methods,
               reads=args.reads, sweeps=args.sweeps, repeats=args.repeats,
               milp_time_limit=args.milp_time_limit)

    for _d in ("results", "figures"):
        Path(_d).mkdir(parents=True, exist_ok=True)
    df.to_csv("results/epsilon_sweep.csv", index=False)
    plot_epsilon_tradeoff(df, "figures/fig_epsilon_tradeoff.png")

    summ = (df.drop_duplicates(["norm", "epsilon", "cell_id", "seed"])
              .groupby(["norm", "epsilon"])
              .agg(honest_surv_frac=("honest_surv_frac", "mean"),
                   gp_edges=("gp_edges", "mean"))
              .reset_index())
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summ.round(3).to_string(index=False))
    print(f"\nwrote results/epsilon_sweep.csv, figures/fig_epsilon_tradeoff.png "
          f"({time.perf_counter()-t0:.0f}s)")