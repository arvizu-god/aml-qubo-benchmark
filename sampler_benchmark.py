"""ORBIT vs the D-Wave Ocean sampler family on identical QUBO instances.

All samplers see the same offset-free Q, so energies are directly comparable.

Functions
---------
build_bqm(W, k, alpha) -> dimod.BinaryQuadraticModel : BQM for the Ocean samplers.
run_one(name, W, k, alpha, ring, reads, sweeps, ...) -> dict : one sampler on one
    instance; out: recall, objective, feasible-rate, opt_gap, diversity, wall-clock.
bench_subgraph(W, k, ring, samplers, ...) -> pd.DataFrame : per-subproblem call (the
    exact call a decomposition pipeline makes); ring optional (recall omitted if None).
benchmark(Ns, seeds, samplers, ...) -> pd.DataFrame : sweep all samplers across N.
summarize(df) -> pd.DataFrame : means per (sampler, N).
plot_scaling_panels(summ, path) -> None : opt-gap/feasibility/wall-clock/diversity vs N.
plot_quality_bars(df, N_focus, path) -> None : per-sampler bars at one N.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import dimod

from qubo import qubo_matrix, auto_beta_range, signal_alpha
from solvers import induced, solve as classical_solve
from calibrate_solver import solve_backend, matrix_energy
from confidence import elite_states, autocorrelation_diagnostic
from scaling import scaling_instance

import dwave.samplers as _ocean

# ---- sampler registry ------------------------------------------------------
# annealers share (beta_range, num_reads, num_sweeps, seed); the rest are simpler.
_ANNEALERS = {
    "dwave_sa":    _ocean.SimulatedAnnealingSampler,
    "dwave_sqa":   _ocean.PathIntegralAnnealingSampler,
    "dwave_rotor": _ocean.RotorModelAnnealingSampler,
}
_DIRECT = {
    "dwave_steepest": _ocean.SteepestDescentSampler,
    "dwave_tabu":     _ocean.TabuSampler,
    "dwave_random":   _ocean.RandomSampler,
}
ALL_SAMPLERS = ["orbit", "dwave_sa", "dwave_sqa", "dwave_rotor",
                "dwave_tabu", "dwave_steepest", "dwave_random"]
# a sensible lean set when you want a fast run
LEAN_SAMPLERS = ["orbit", "dwave_sa", "dwave_sqa", "dwave_tabu"]

SAMPLER_KIND = {
    "orbit": "p-bit probabilistic annealer",
    "dwave_sa": "classical SA",
    "dwave_sqa": "simulated quantum annealing (PIMC)",
    "dwave_rotor": "rotor/semiclassical annealing",
    "dwave_tabu": "tabu search",
    "dwave_steepest": "greedy descent",
    "dwave_random": "random baseline",
}


def build_bqm(W, k, alpha):
    """Offset-free use-case QUBO as a dimod BQM (variables 0..N-1)."""
    Q = qubo_matrix(W, k, alpha)
    return dimod.BinaryQuadraticModel.from_qubo(Q), Q


def _ss_to_matrix(ss: dimod.SampleSet, N: int):
    """SampleSet -> (X int8 [num_samples, N] in 0..N-1 order, energies, occurrences)."""
    order = list(ss.variables)
    rec = ss.record
    X = np.asarray(rec.sample, dtype=np.int8)
    # reorder columns to canonical 0..N-1
    col = np.argsort(order)
    X = X[:, col]
    E = np.asarray(rec.energy, dtype=float)
    occ = np.asarray(rec.num_occurrences, dtype=int)
    return X, E, occ


def _best_feasible(X, E, k):
    """Lowest-energy FEASIBLE (|S|=k) sample; falls back to lowest-energy overall."""
    sizes = X.sum(axis=1)
    feas = np.where(sizes == k)[0]
    if len(feas):
        i = feas[np.argmin(E[feas])]
        return [int(j) for j in np.where(X[i] == 1)[0]], float(E[i]), True
    i = int(np.argmin(E))
    return [int(j) for j in np.where(X[i] == 1)[0]], float(E[i]), False


def run_one(name, W, k, alpha, ring=None, reads=200, sweeps=1500,
            beta_scale=1.0, seed=0, n_replicas=8, elite_frac=0.1):
    """Run ONE sampler on ONE instance; return a metrics dict + the sample matrix.

    `ring` may be None (real data with no labels): recall is reported as NaN, every
    structural/energy metric is still computed.
    """
    N = W.shape[0]
    t0 = time.time()

    if name == "orbit":
        r = solve_backend("orbit", W, k, alpha, beta_scale=beta_scale, seed=seed,
                           reads=reads, sweeps=sweeps, n_replicas=n_replicas)
        X = np.asarray(r.samples, dtype=np.int8)
        E = np.array([matrix_energy(W, k, alpha, [j for j in np.where(x == 1)[0]])
                      if x.sum() == k else np.nan for x in X])
        # energy for infeasible rows: compute full xᵀQx so best_feasible fallback works
        Q = qubo_matrix(W, k, alpha)
        nanmask = np.isnan(E)
        if nanmask.any():
            E[nanmask] = np.array([float(x @ Q @ x) for x in X[nanmask].astype(float)])
        occ = (r.occurrences if getattr(r, "occurrences", None) is not None
               else np.ones(len(X), dtype=int))
        S, bestE, feas = _best_feasible(X, E, k)
        wall = time.time() - t0
    elif name in _ANNEALERS:
        bqm, _ = build_bqm(W, k, alpha)
        br = list(np.asarray(auto_beta_range(W, k, alpha)) * beta_scale)
        ss = _ANNEALERS[name]().sample(bqm, num_reads=reads, num_sweeps=sweeps,
                                       beta_range=br, beta_schedule_type="geometric",
                                       seed=seed)
        X, E, occ = _ss_to_matrix(ss, N)
        S, bestE, feas = _best_feasible(X, E, k)
        wall = time.time() - t0
    elif name in _DIRECT:
        bqm, _ = build_bqm(W, k, alpha)
        kw = {"num_reads": reads, "seed": seed}
        ss = _DIRECT[name]().sample(bqm, **kw)
        X, E, occ = _ss_to_matrix(ss, N)
        S, bestE, feas = _best_feasible(X, E, k)
        wall = time.time() - t0
    else:
        raise ValueError(f"unknown sampler {name!r}")

    sizes = X.sum(axis=1)
    feasible_rate = float(np.mean(sizes == k))
    obj = induced(W, S) if feas else float("nan")
    recall = (len(set(S) & set(ring)) / len(ring)) if (ring and feas) else float("nan")

    # sampling diversity (the probabilistic-computing differentiator) -- counted
    # over FEASIBLE elite states only. If the sampler never holds |S|=k the honest
    # diversity is 0, not a count of malformed (wrong-cardinality) states.
    n_distinct = 0
    if feasible_rate > 0:
        try:
            el = elite_states(X, W, k, occurrences=occ, elite_frac=elite_frac,
                              feasible_only=True)
            # guard: keep only genuinely feasible rows
            good = [s for s in el.states if int(np.asarray(s).sum()) == k]
            n_distinct = len(good)
        except Exception:
            n_distinct = 0
    try:
        ac = autocorrelation_diagnostic(X, n_replicas=(n_replicas if name == "orbit" else None))
        autocorr = ac["autocorr_ratio"]
    except Exception:
        autocorr = float("nan")

    return {
        "sampler": name, "kind": SAMPLER_KIND.get(name, name),
        "N": N, "k": k, "seed": seed,
        "best_energy": bestE, "objective": obj, "feasible": feas,
        "feasible_rate": feasible_rate, "recall": recall,
        "n_distinct_elite": n_distinct, "autocorr_ratio": autocorr,
        "n_samples": int(len(X)), "wall_s": wall,
    }, X


def bench_subgraph(W, k, ring=None, samplers=LEAN_SAMPLERS, reads=200, sweeps=1500,
                   beta_scale=1.0, seed=0, milp_reference=True,
                   milp_time_limit=10.0):
    """Benchmark every sampler on ONE subgraph (the per-subproblem entry point a real
    decomposition pipeline calls). Adds opt_gap against the MILP-proven optimum where
    MILP proves it (small subproblems), else against the best objective found."""
    alpha = signal_alpha(W, k)
    rows = []
    for s in samplers:
        row, _X = run_one(s, W, k, alpha, ring=ring, reads=reads, sweeps=sweeps,
                          beta_scale=beta_scale, seed=seed)
        rows.append(row)

    # reference optimum for opt_gap
    proved = False
    ref_obj = np.nanmax([r["objective"] for r in rows]) if rows else float("nan")
    if milp_reference:
        try:
            m = classical_solve("milp", W, k, time_limit=milp_time_limit)
            if m.info.get("optimal", False):
                ref_obj = induced(W, list(m.S)); proved = True
            else:
                ref_obj = max(ref_obj, induced(W, list(m.S)))
        except Exception:
            pass
    for r in rows:
        r["opt_gap"] = ((ref_obj - r["objective"]) / ref_obj
                        if (ref_obj and not np.isnan(r["objective"])) else float("nan"))
        r["target_proved"] = proved
    return rows


def benchmark(Ns=(20, 30, 50, 80), seeds=(100, 101, 102), samplers=LEAN_SAMPLERS,
              objective="anomaly", reads=200, sweeps=1500, beta_scale=1.0,
              milp_time_limit=10.0, verbose=True) -> pd.DataFrame:
    """Sweep subproblem size N: each (N, seed) is one use-case anomaly QUBO instance,
    every sampler runs on it. This is the scalability chart the decomposition layer
    reads to pick its cut size."""
    rows = []
    for N in Ns:
        if verbose:
            print(f"  N={N} ...", flush=True)
        for seed in seeds:
            W, k, ring, _G = scaling_instance(N, seed, objective=objective)
            rows.extend(bench_subgraph(W, k, ring=ring, samplers=samplers,
                                       reads=reads, sweeps=sweeps,
                                       beta_scale=beta_scale, seed=seed,
                                       milp_time_limit=milp_time_limit))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per (sampler, N) means for the headline metrics."""
    g = (df.groupby(["sampler", "kind", "N"])
           .agg(recall=("recall", "mean"),
                feasible_rate=("feasible_rate", "mean"),
                objective=("objective", "mean"),
                opt_gap=("opt_gap", "mean"),
                n_distinct_elite=("n_distinct_elite", "mean"),
                autocorr_ratio=("autocorr_ratio", "mean"),
                wall_s=("wall_s", "median"))
           .reset_index())
    order = {s: i for i, s in enumerate(ALL_SAMPLERS)}
    g["_o"] = g["sampler"].map(lambda s: order.get(s, 9))
    return g.sort_values(["N", "_o"]).drop(columns="_o").reset_index(drop=True)


# ---- plots -----------------------------------------------------------------
def _series(summ, sampler, x="N", y="recall"):
    s = summ[summ["sampler"] == sampler].sort_values(x)
    return s[x].to_numpy(), s[y].to_numpy()


def plot_scaling_panels(summ: pd.DataFrame, path=None):
    """4 panels vs subproblem size N: opt_gap, feasibility, wall-clock(log), diversity."""
    import matplotlib.pyplot as plt
    samplers = [s for s in ALL_SAMPLERS if s in summ["sampler"].unique()]
    cmap = plt.get_cmap("tab10")
    color = {s: cmap(i % 10) for i, s in enumerate(samplers)}

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
    panels = [("opt_gap", "objective gap vs optimum (lower=better)", False),
              ("feasible_rate", "feasible rate |S|=k (higher=better)", False),
              ("wall_s", "wall-clock s (log)", True),
              ("n_distinct_elite", "distinct elite rings (diversity)", False)]
    for ax, (metric, title, logy) in zip(axes, panels):
        for s in samplers:
            x, y = _series(summ, s, "N", metric)
            ax.plot(x, y, "o-", color=color[s], label=s, linewidth=1.8, markersize=5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("subproblem size N")
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("ORBIT vs D-Wave Ocean samplers on the use-case anomaly QUBO "
                 "(scaling per subproblem size)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if path:
        fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig


def plot_quality_bars(df: pd.DataFrame, N_focus: int, path=None):
    """Grouped bars at one N: recall, feasibility, opt_gap, diversity per sampler."""
    import matplotlib.pyplot as plt
    sub = df[df["N"] == N_focus]
    summ = (sub.groupby("sampler")
               .agg(recall=("recall", "mean"),
                    feasible_rate=("feasible_rate", "mean"),
                    opt_gap=("opt_gap", "mean"),
                    n_distinct_elite=("n_distinct_elite", "mean"))
               .reindex([s for s in ALL_SAMPLERS if s in sub["sampler"].unique()]))
    metrics = [("recall", "recall"), ("feasible_rate", "feasible rate"),
               ("opt_gap", "opt gap (lower better)"), ("n_distinct_elite", "diversity")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    cmap = plt.get_cmap("tab10")
    for ax, (m, title) in zip(axes, metrics):
        vals = summ[m].to_numpy()
        ax.bar(range(len(summ)), vals,
               color=[cmap(i % 10) for i in range(len(summ))])
        ax.set_xticks(range(len(summ)))
        ax.set_xticklabels(summ.index, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{title} @ N={N_focus}", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Sampler quality at one subproblem size (N={N_focus})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if path:
        fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ns", type=int, nargs="+", default=[20, 30, 50])
    ap.add_argument("--nseeds", type=int, default=3)
    ap.add_argument("--full", action="store_true", help="all 7 samplers (slower)")
    ap.add_argument("--reads", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=1500)
    args = ap.parse_args()
    seeds = tuple(range(100, 100 + args.nseeds))
    samplers = ALL_SAMPLERS if args.full else LEAN_SAMPLERS
    # ORBIT is a proprietary optional backend and is not part of the public
    # package: include it only where the import resolves, mirroring
    # benchmark_run.py. Everything else runs on the Ocean stack.
    try:
        import orbit  # noqa: F401
    except ImportError:
        if "orbit" in samplers:
            samplers = [s for s in samplers if s != "orbit"]
            print("note: ORBIT backend not importable; running the classical "
                  "Ocean sampler family only:", ", ".join(samplers))
    df = benchmark(Ns=tuple(args.Ns), seeds=seeds, samplers=samplers,
                   reads=args.reads, sweeps=args.sweeps)
    df.to_csv("sampler_benchmark.csv", index=False)
    summ = summarize(df)
    print(summ.round(3).to_string(index=False))
    summ.to_csv("sampler_benchmark_summary.csv", index=False)
    plot_scaling_panels(summ, "fig_sampler_scaling.png")
    plot_quality_bars(df, N_focus=args.Ns[0], path="fig_sampler_quality.png")
    print("wrote sampler_benchmark.csv, sampler_benchmark_summary.csv, "
          "fig_sampler_scaling.png, fig_sampler_quality.png")
