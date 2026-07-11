"""Quality + wall-clock vs subproblem size N (the scaling study).

Functions
---------
scaling_instance(N, seed, objective, epsilon, return_timing) -> tuple : one
    growing-background single-ring instance (W, k, ring, G); with
    return_timing=True it also returns a per-phase timing dict
    {t_aggregate, t_project} (build_network vs projection cost).
scaling_sweep(Ns, seeds, methods, repeats, ...) -> pd.DataFrame : recall,
    cardinality feasible-rate, objective, wall-clock, and the three phase timers
    (t_aggregate / t_project / t_solve) for each method across N.
scaling_summary(df) -> pd.DataFrame : means per (N, method).
plot_scaling(df, path) -> None : detection / feasibility / wall-clock panels vs N.
plot_scaling_phases(df, path, solve_method) -> None : the three phase-cost curves
    vs N (E4); identifies the crossover N where O(N^2) projection, not the solver,
    becomes the ceiling.

Phase instrumentation (runbook 1.4)
-----------------------------------
The runbook framed three perf_counter blocks "in scaling_instance", but the solve
does not happen there -- it is per-method in scaling_sweep. So the split is:
  * t_aggregate = build_network            (per instance; measured in scaling_instance)
  * t_project   = build_gprime + build W   (per instance; measured in scaling_instance)
  * t_solve     = the method's solve wall   (per method; already captured as the
                  median solve wall-clock in scaling_sweep)
t_aggregate / t_project are instance-level, so they are copied onto every method row
for that (N, seed); dedupe on (N, seed) before averaging them. The timers are cheap
(they wrap calls that already run), so they are ALWAYS recorded; the --phases flag
only controls whether the phase figure is emitted and the extended-N grid is used.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

from data_generator import scatter_only, generate
from to_network import build_network
from graph import build_gprime
from anomaly import build_anomaly_matrix
from qubo import signal_alpha
from solvers import solve, induced, SolveResult


# ---------------------------------------------------------------------------
# 1. ONE SCALING INSTANCE (single ring, growing background) -----------------
# ---------------------------------------------------------------------------
def scaling_instance(N: int, seed: int, objective="anomaly", epsilon=0.05,
                     return_timing=False):
    """A single scatter-gather ring in an N-account honest background -> anomaly
    objective W~, ring set, k. k is the ring size (constant ~13), so recall is
    unambiguous and only the background (the distractor count) grows with N.

    Returns (W, k, ring, G) by default. When return_timing=True, appends the
    per-phase timing dict as a fifth element: (W, k, ring, G, timing) where
    timing = {t_aggregate, t_project}:
      t_aggregate -- generate + build_network (transaction -> flow graph);
      t_project   -- build_gprime + weight/anomaly matrix (the O(N^2) projection
                     onto the dense objective matrix that the solver consumes).

    The 4-tuple default is the backward-compatible contract every external caller
    (sampler_benchmark, run_confidence, verify_solver_benchmarks) unpacks; only
    scaling_sweep, which draws the phase-figure timers, opts into the 5-tuple."""
    t0 = time.perf_counter()
    toy = generate(seed=seed, params=scatter_only(N=N))
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    t_aggregate = time.perf_counter() - t0

    t1 = time.perf_counter()
    Gp = build_gprime(G, epsilon=epsilon, normalize=True, norm="robust")
    if objective == "raw":
        from graph import weight_matrix
        W = weight_matrix(Gp, N)
    else:
        W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=2.0)
    t_project = time.perf_counter() - t1

    ring = {a for a, l in toy.labels.items() if l == 1}
    if return_timing:
        timing = {"t_aggregate": t_aggregate, "t_project": t_project}
        return W, len(ring), ring, G, timing
    return W, len(ring), ring, G


# ---------------------------------------------------------------------------
# 2. SCALING SWEEP -----------------------------------------------------------
# ---------------------------------------------------------------------------
def scaling_sweep(Ns=(20, 30, 50, 80, 120), seeds=(100, 101, 102),
                  methods=("local_search", "milp", "sa"), objective="anomaly",
                  reads=300, sweeps=2000, milp_time_limit=10.0,
                  repeats=3, verbose=True, phases=False) -> pd.DataFrame:
    """Quality + wall-clock for each method across N. Stochastic solvers (sa,
    orbit) are run `repeats` times per instance; the row carries the median
    objective + feasible-rate and the best run's recall. opt_gap is computed only
    where MILP proved the optimum at this N.

    Each row also carries the instance-level phase timers t_aggregate / t_project
    (shared across methods for that N, seed) and the per-method t_solve (= median
    solve wall). `phases` is accepted for interface symmetry; the timers are always
    recorded regardless, so it currently has no effect on the returned frame."""
    rows = []
    for N in Ns:
        if verbose:
            print(f"  N={N} ...", flush=True)
        for seed in seeds:
            W, k, ring, G, timing = scaling_instance(N, seed, objective,
                                                     return_timing=True)
            a = signal_alpha(W, k)
            # MILP target (proved?) for the gap
            mi = solve("milp", W, k, time_limit=milp_time_limit)
            proved = bool(mi.info.get("optimal"))
            tgt = mi.objective if proved else None

            for m in methods:
                objs, feas, walls, recs = [], [], [], []
                n_runs = repeats if m in ("sa", "orbit") else 1
                for ri in range(n_runs):
                    try:
                        if m == "sa":
                            res = solve("sa", W, k, num_reads=reads,
                                        num_sweeps=sweeps, seed=ri)
                        elif m == "orbit":
                            res = solve("orbit", W, k, full_sweeps=sweeps, seed=ri)
                        elif m == "milp":
                            res = mi
                        elif m == "flowscope":
                            res = solve("flowscope", W, k, G=G)
                        else:
                            res = solve(m, W, k)
                    except Exception as e:
                        res = SolveResult(m, [], float("nan"), k, False,
                                          float("nan"), info={"error": str(e)})
                    objs.append(res.objective); feas.append(float(res.feasible))
                    walls.append(res.wall_time_s)
                    S = set(res.S)
                    recs.append(len(S & ring) / len(ring) if ring else 0.0)
                med_obj = float(np.nanmedian(objs))
                gap = ((tgt - med_obj) / tgt
                       if (tgt not in (None, 0) and np.isfinite(med_obj))
                       else float("nan"))
                t_solve = float(np.nanmedian(walls))
                rows.append({
                    "N": N, "seed": seed, "method": m, "k": k,
                    "recall": float(np.nanmax(recs)),
                    "feasible_rate": float(np.nanmean(feas)),
                    "objective_median": med_obj,
                    "opt_gap": gap, "milp_proved": proved,
                    "wall_s_median": t_solve,
                    # --- phase timers (1.4) ---
                    "t_aggregate": timing["t_aggregate"],
                    "t_project": timing["t_project"],
                    "t_solve": t_solve,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. AGGREGATE + FIGURES -----------------------------------------------------
# ---------------------------------------------------------------------------
def scaling_summary(df: pd.DataFrame) -> pd.DataFrame:
    """mean per (N, method) across seeds."""
    g = df.groupby(["method", "N"], as_index=False).agg(
        recall=("recall", "mean"),
        feasible_rate=("feasible_rate", "mean"),
        opt_gap=("opt_gap", "mean"),
        wall_s=("wall_s_median", "mean"),
        milp_proved=("milp_proved", "mean"))
    return g.sort_values(["method", "N"]).reset_index(drop=True)


def plot_scaling(df: pd.DataFrame, path=None):
    """Three panels vs N: recall, feasible-rate, and wall-clock (log y). The
    wall-clock panel shows MILP's exponential blow-up against the near-flat
    heuristic/annealer curves; the feasible-rate panel shows ORBIT's cardinality
    satisfaction degrading where SA's holds."""
    import matplotlib.pyplot as plt
    s = scaling_summary(df)
    methods = list(s["method"].unique())
    cmap = plt.get_cmap("tab10")
    color = {m: cmap(i % 10) for i, m in enumerate(methods)}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for m in methods:
        sm = s[s["method"] == m].sort_values("N")
        axes[0].plot(sm["N"], sm["recall"], marker="o", label=m, color=color[m])
        axes[1].plot(sm["N"], sm["feasible_rate"], marker="o", label=m, color=color[m])
        axes[2].plot(sm["N"], sm["wall_s"], marker="o", label=m, color=color[m])
    axes[0].set_ylabel("recall (best of repeats)"); axes[0].set_title("Detection vs N")
    axes[1].set_ylabel("feasible rate |S|=k"); axes[1].set_title("Cardinality satisfaction vs N")
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_ylabel("wall-clock (s)"); axes[2].set_yscale("log")
    axes[2].set_title("Wall-clock vs N (log)")
    for ax in axes:
        ax.set_xlabel("subgraph size N"); ax.grid(alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Scaling study: quality holds, ORBIT cardinality degrades with N, "
                 "MILP wall-clock explodes", fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def plot_scaling_phases(df: pd.DataFrame, path=None, solve_method="sa"):
    """The three phase-cost curves vs N on a log-y axis (E4): aggregation
    (build_network), projection (build_gprime + dense objective matrix), and the
    solver's own wall-clock. t_aggregate and t_project are instance-level, so they
    are deduped on (N, seed) before averaging; t_solve is drawn from a single
    representative solver (default `sa`, the frozen main annealer) -- MILP is a poor
    choice for this curve because at large N it plots its time-limit cap rather than
    a real solve cost. Where the projection curve crosses above the solve curve is
    the N beyond which preprocessing, not the solver, is the bottleneck."""
    import matplotlib.pyplot as plt

    inst = (df.drop_duplicates(["N", "seed"])
              .groupby("N", as_index=False)
              .agg(t_aggregate=("t_aggregate", "mean"),
                   t_project=("t_project", "mean"))
              .sort_values("N"))
    solv = (df[df["method"] == solve_method]
              .groupby("N", as_index=False)
              .agg(t_solve=("t_solve", "mean"))
              .sort_values("N"))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(inst["N"], inst["t_aggregate"], marker="o", lw=1.8,
            color="#1f77b4", label="aggregate (build_network)")
    ax.plot(inst["N"], inst["t_project"], marker="s", lw=1.8,
            color="#d62728", label="project (G' + objective matrix)")
    if len(solv):
        ax.plot(solv["N"], solv["t_solve"], marker="^", lw=1.8,
                color="#2ca02c", label=f"solve ({solve_method})")

    # mark the crossover N where projection first overtakes solve (if it does)
    if len(solv):
        merged = inst.merge(solv, on="N", how="inner").sort_values("N")
        dom = merged[merged["t_project"] > merged["t_solve"]]
        if len(dom):
            xc = float(dom["N"].iloc[0])
            ax.axvline(xc, ls="--", color="#555555", lw=1, alpha=0.8)
            ax.annotate(f"projection dominates\nN >= {xc:g}",
                        xy=(xc, ax.get_ylim()[0]), xytext=(4, 6),
                        textcoords="offset points", fontsize=8, color="#555555")

    ax.set_xlabel("subgraph size N")
    ax.set_ylabel("wall-clock (s)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Phase-separated scaling: aggregation vs projection vs solve "
                 f"(solve = {solve_method}); crossover marks the projection ceiling",
                 fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", type=int, default=250)
    ap.add_argument("--sweeps", type=int, default=1500)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--nseeds", type=int, default=2)
    ap.add_argument("--Ns", type=int, nargs="+", default=[20, 30, 50, 80],
                    help="subgraph sizes to sweep. Full E4 uses "
                         "--Ns 20 30 50 80 120 200 300.")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="override method set (space-separated). e.g. --methods orbit (E5).")
    ap.add_argument("--phases", action="store_true",
                    help="emit the phase-separated figure fig_scaling_phases.png "
                         "(t_aggregate/t_project/t_solve are always recorded in the "
                         "CSV regardless; this flag controls the figure).")
    ap.add_argument("--solve-method", dest="solve_method", default="sa",
                    help="which method's solve wall drives the t_solve curve in the "
                         "phase figure (default: sa, the frozen main annealer).")
    args = ap.parse_args()

    methods = ["local_search", "milp", "sa"]
    try:
        import orbit  # noqa
        methods.append("orbit")
    except ImportError:
        pass
    if args.methods:
        methods = list(args.methods)

    seeds = list(range(100, 100 + args.nseeds))
    print(f"scaling sweep: N={args.Ns}, seeds={seeds}, methods={methods}, "
          f"phases={args.phases}")
    t0 = time.perf_counter()
    df = scaling_sweep(Ns=tuple(args.Ns), seeds=tuple(seeds), methods=tuple(methods),
                       reads=args.reads, sweeps=args.sweeps, repeats=args.repeats,
                       phases=args.phases)

    Path("results").mkdir(parents=True, exist_ok=True)
    Path("figures").mkdir(parents=True, exist_ok=True)
    # write under results/ and figures/ so the outputs match environment_check.py
    # (which looks for results/scaling_results.csv and figures/fig_scaling.png) and
    # the runbook E2.5 output path -- ready for the paper/artifacts freeze.
    df.to_csv("results/scaling_results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(scaling_summary(df).round(3).to_string(index=False))
    plot_scaling(df, "figures/fig_scaling.png")
    wrote = "results/scaling_results.csv, figures/fig_scaling.png"
    if args.phases:
        plot_scaling_phases(df, "figures/fig_scaling_phases.png",
                            solve_method=args.solve_method)
        wrote += ", figures/fig_scaling_phases.png"
    print(f"\nwrote {wrote} ({time.perf_counter()-t0:.0f}s)")