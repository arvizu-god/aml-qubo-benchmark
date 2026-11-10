"""Three-way quality benchmark across the difficulty grid with bootstrap CIs.

Functions
---------
bootstrap_ci(values, stat, n_boot, alpha) -> (float,float) : percentile CI.
tts99(t_single, p_success, target) -> float : time-to-solution at 99% confidence.
run_method(method, inst, objective, repeats, reads, sweeps, ...) -> dict :
    one solver on one instance; out: metrics row (recall, objective, feasible-rate,
    wall-clock, cached sample energies for TTS).
run_cell(cell, seeds, methods, ...) -> pd.DataFrame : all methods over seeds for one
    cell, with a shared per-instance TTS/gap target.
run_grid(cells, seeds, methods, ...) -> pd.DataFrame : run_cell over the grid.
master_table(df, metrics) -> pd.DataFrame : per-method means with bootstrap CIs.
plot_phase_diagram(df, metric, path) -> None : performance vs difficulty figure.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

from benchmark import Cell, make_instance, grid_cells, AMOUNT_RATIOS
from qubo import qubo_matrix, signal_alpha
from solvers import solve, induced, SolveResult


# ---------------------------------------------------------------------------
# 0. STATISTICS helpers ------------------------------------------------------
# ---------------------------------------------------------------------------
def bootstrap_ci(values, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0):
    """Percentile bootstrap CI for a statistic over a sample. Returns
    (point, lo, hi). NaNs are dropped first."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)],
                   dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(stat(v)), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(v, v.size, replace=True)) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(v)), float(lo), float(hi)


def tts99(t_single: float, p_success: float, target: float = 0.99) -> float:
    """Time-to-solution at `target` confidence: the wall time to hit the target
    state at least once with probability `target`, given a per-anneal success
    probability p and time-per-anneal t_single. Standard QC benchmark formula
    TTS = t_single * ln(1-target)/ln(1-p). p>=1 -> one anneal suffices; p<=0 ->
    inf (never observed)."""
    if not np.isfinite(t_single) or t_single <= 0:
        return float("nan")
    if p_success >= 1.0:
        return float(t_single)
    if p_success <= 0.0:
        return float("inf")
    return float(t_single * np.log(1 - target) / np.log(1 - p_success))


def _sample_energies(samples, occurrences, W, k, alpha):
    """Matrix-convention energy x^T Q x for every sampled row (offset-free), each
    weighted by its occurrence count. Returns (energies, weights)."""
    Q = qubo_matrix(W, k, alpha)
    X = np.asarray(samples, dtype=float)
    E = np.einsum("ij,jk,ik->i", X, Q, X)        # row-wise x^T Q x
    w = (np.asarray(occurrences, dtype=float) if occurrences is not None
         else np.ones(len(E)))
    return E, w


# ---------------------------------------------------------------------------
# 1. ONE METHOD ON ONE INSTANCE ---------------------------------------------
# ---------------------------------------------------------------------------
STOCHASTIC = ("sa", "orbit")


def run_method(method: str, inst, objective="anomaly", repeats: int = 5,
               reads: int = 300, sweeps: int = 2000, milp_time_limit: float = 8.0,
               beta_range=None, ms_starts: int = 8, **kw) -> dict:
    """Run one solver on one instance and return its metrics row. For stochastic
    solvers, `repeats` independent solves give median objective + feasible-rate;
    the LAST run's full sample matrix is cached so run_cell can compute TTS99
    against a target chosen once for the whole instance (proven optimum if
    available, else best-known objective across all methods)."""
    W = inst.objective(objective)
    k, ring, decoy = inst.k, inst.ring, inst.decoy
    a = signal_alpha(W, k)

    objs, feas, walls, recs, last = [], [], [], [], None
    precs, f1s, decoys, sizes = [], [], [], []
    n_runs = repeats if method in STOCHASTIC else 1
    for r in range(n_runs):
        mk = dict(kw)
        if method == "milp":
            mk["time_limit"] = milp_time_limit
        try:
            if method == "sa":
                res = solve("sa", W, k, num_reads=reads, num_sweeps=sweeps,
                            seed=r, beta_range=beta_range)
            elif method == "sa_multistart":
                # NOT in STOCHASTIC: a single call, whose n_starts internal
                # restarts ARE the multi-start. Reported objective is best-of.
                res = solve("sa_multistart", W, k, n_starts=ms_starts,
                            num_reads=reads, num_sweeps=sweeps, seed=0,
                            beta_range=beta_range)
            elif method == "orbit":
                res = solve("orbit", W, k, full_sweeps=sweeps, seed=r, **kw)
            elif method == "flowscope":
                res = solve("flowscope", W, k, G=inst.G)
            else:
                res = solve(method, W, k, **mk)
        except Exception as e:
            res = SolveResult(method, [], float("nan"), k, False, float("nan"),
                              info={"error": str(e)})
        objs.append(res.objective)
        feas.append(float(res.feasible))
        walls.append(res.wall_time_s)
        # Reviewer C2: every set metric is computed per repeat and averaged, as
        # recall always was. Before this, precision, f1 and decoy_caught came from
        # the LAST repeat only, so for sa they did not match the mean recall.
        S = set(res.S)
        r_hit = len(S & ring) / len(ring) if ring else 0.0
        p_hit = len(S & ring) / len(res.S) if res.S else 0.0
        recs.append(r_hit)
        precs.append(p_hit)
        f1s.append(2 * r_hit * p_hit / (r_hit + p_hit) if (r_hit + p_hit) else 0.0)
        decoys.append(len(S & decoy))
        sizes.append(len(res.S))
        last = res

    rec = float(np.nanmean(recs))
    prec_hit = float(np.nanmean(precs))
    f1 = float(np.nanmean(f1s))

    # cache the last stochastic run's sample energies for the TTS pass in run_cell
    cache = None
    if ((method in STOCHASTIC or method == "sa_multistart")
            and last is not None and last.samples is not None):
        E, wsamp = _sample_energies(last.samples, last.occurrences, W, k, a)
        # per-candidate time from the ACTUAL number of drawn configurations:
        # sa -> ~reads; sa_multistart -> ~n_starts*reads (pooled). This keeps sa
        # identical (occurrences sum to reads) and makes multistart TTS correct.
        n_cand = float(wsamp.sum()) if wsamp is not None and wsamp.size else float(reads)
        t_single = (last.wall_time_s / n_cand
                    if last.wall_time_s and n_cand else float("nan"))
        cache = {"E": E, "w": wsamp, "t_single": t_single}

    decoy_caught = float(np.nanmean(decoys))
    return {
        "method": method,
        "feasible_rate": float(np.nanmean(feas)),
        "objective_best": float(np.nanmax(objs)) if np.isfinite(objs).any() else float("nan"),
        "objective_median": float(np.nanmedian(objs)),
        "recall": rec, "precision": prec_hit, "f1": f1,
        "decoy_caught": decoy_caught,
        # share of repeats with |S| == k, and mean |S| over repeats (C2)
        "size_ok_rate": float(np.mean([s == k for s in sizes])),
        "size_mean": float(np.mean(sizes)),
        # proved optimum flag from the MILP certificate; NaN for non-MILP methods
        "milp_proved": (bool(last.info.get("optimal", False))
                        if method == "milp" else float("nan")),
        "wall_s_median": float(np.nanmedian(walls)),
        "S": sorted(last.S) if last else [],
        "objective": last.objective if last else float("nan"),
        "feasible": bool(last.feasible) if last else False,
        "_tts_cache": cache,
        "note": (last.info.get("error") or last.info.get("status") or "")
        if last else "",
    }


# ---------------------------------------------------------------------------
# 2. ONE CELL (all methods, paired across seeds) ----------------------------
# ---------------------------------------------------------------------------
def _opt_target(inst, objective, milp_time_limit=15.0):
    """A target objective + energy for TTS99 / gap. Prefers a MILP-PROVEN optimum;
    if MILP cannot prove it at this size, returns (None, None) and run_cell falls
    back to the best-known objective across all solvers (still a valid TTS target,
    just labelled as best-known rather than proven-optimal)."""
    from calibrate_solver import matrix_energy
    W = inst.objective(objective)
    a = signal_alpha(W, inst.k)
    mi = solve("milp", W, inst.k, time_limit=milp_time_limit)
    if mi.info.get("optimal"):
        return mi.objective, matrix_energy(W, inst.k, a, mi.S), True
    return None, None, False


def run_cell(cell: Cell, seeds, methods, objective="anomaly", repeats: int = 5,
             reads: int = 300, sweeps: int = 2000, beta_range=None,
             milp_time_limit: float = 15.0, tol: float = 1e-6,
             ms_starts: int = 8, instance_builder=make_instance) -> pd.DataFrame:
    """Run every method on every seed of one grid cell. Per (cell, seed) a single
    TTS / gap target is chosen and shared across solvers: the MILP-proven optimum
    if available, else the best feasible objective any solver found (best-known).
    Using the feasible-set identity E = -alpha*k^2 - induced, the target energy is
    derived from the target objective, so TTS99 is computable even where MILP is
    intractable -- with a `target_proved` flag marking which case it is."""
    rows = []
    for seed in seeds:
        inst = instance_builder(cell, seed)
        W = inst.objective(objective)
        a = signal_alpha(W, inst.k)
        tgt_obj, tgt_E, proved = _opt_target(inst, objective, milp_time_limit)

        cell_rows = [run_method(m, inst, objective=objective, repeats=repeats,
                                reads=reads, sweeps=sweeps, beta_range=beta_range,
                                milp_time_limit=milp_time_limit,
                                ms_starts=ms_starts)
                     for m in methods]

        if tgt_obj is None:   # best-known fallback among feasible solutions
            feas_objs = [r["objective"] for r in cell_rows
                         if r.get("feasible") and np.isfinite(r["objective"])]
            tgt_obj = max(feas_objs) if feas_objs else float("nan")
            tgt_E = (-a * inst.k * inst.k - tgt_obj
                     if np.isfinite(tgt_obj) else None)

        for r in cell_rows:
            # TTS99 against the shared target energy
            tts, p_succ = float("nan"), float("nan")
            cache = r.pop("_tts_cache", None)
            if cache is not None and tgt_E is not None:
                E, w = cache["E"], cache["w"]
                total = w.sum()
                thr = tgt_E + tol * max(1.0, abs(tgt_E))
                p_succ = float(w[E <= thr].sum() / total) if total else 0.0
                tts = tts99(cache["t_single"], p_succ)
            gap = ((tgt_obj - r["objective"]) / tgt_obj
                   if (tgt_obj not in (None, 0) and np.isfinite(tgt_obj)
                       and np.isfinite(r["objective"])) else float("nan"))
            r.update(amount_ratio=cell.amount_ratio,
                     background_density=cell.background_density,
                     n_decoys=cell.n_decoys, seed=seed, k=inst.k,
                     p_success=p_succ, tts99_s=tts, opt_gap=gap,
                     target_proved=proved)
            rows.append(r)
    return pd.DataFrame(rows)


def run_grid(cells, seeds, methods, objective="anomaly", repeats: int = 5,
             reads: int = 300, sweeps: int = 2000, beta_range=None,
             milp_time_limit: float = 15.0, verbose: bool = True,
             ms_starts: int = 8, instance_builder=make_instance) -> pd.DataFrame:
    """The full benchmark: every method on every (cell, seed). Returns a long
    DataFrame (one row per method x seed x cell)."""
    frames = []
    cells = list(cells)
    for ci, cell in enumerate(cells):
        if verbose:
            print(f"  cell {ci+1}/{len(cells)} "
                  f"ratio={cell.amount_ratio:g} dens={cell.background_density:g} "
                  f"decoys={cell.n_decoys} ...", flush=True)
        frames.append(run_cell(cell, seeds, methods, objective=objective,
                               repeats=repeats, reads=reads, sweeps=sweeps,
                               beta_range=beta_range,
                               milp_time_limit=milp_time_limit,
                               ms_starts=ms_starts,
                               instance_builder=instance_builder))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. AGGREGATION -- master table with bootstrap CIs -------------------------
# ---------------------------------------------------------------------------
def master_table(df: pd.DataFrame, metrics=("recall", "f1", "objective",
                 "opt_gap", "feasible_rate", "wall_s_median", "tts99_s",
                 "decoy_caught")) -> pd.DataFrame:
    """One row per method: mean + 95% bootstrap CI for each metric across all
    instances. tts99 is summarised by its median (it is heavy-tailed / can be
    inf), the rest by the mean."""
    out = []
    for m, g in df.groupby("method"):
        row = {"method": m, "n": len(g)}
        for met in metrics:
            if met not in g:
                continue
            vals = g[met].to_numpy()
            if met == "tts99_s":
                finite = vals[np.isfinite(vals)]
                row[f"{met}_median"] = (float(np.median(finite))
                                        if finite.size else float("inf"))
                row[f"{met}_solved_frac"] = float(np.isfinite(vals).mean())
            else:
                pt, lo, hi = bootstrap_ci(vals)
                row[f"{met}"] = pt
                row[f"{met}_lo"] = lo
                row[f"{met}_hi"] = hi
        out.append(row)
    cols_order = ["method", "n", "recall", "recall_lo", "recall_hi",
                  "f1", "objective", "opt_gap", "feasible_rate",
                  "decoy_caught", "wall_s_median", "tts99_s_median",
                  "tts99_s_solved_frac"]
    res = pd.DataFrame(out)
    keep = [c for c in cols_order if c in res.columns]
    rest = [c for c in res.columns if c not in keep]
    return res[keep + rest].sort_values("recall", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. PHASE DIAGRAM -- performance vs difficulty (the central figure) --------
# ---------------------------------------------------------------------------
def plot_phase_diagram(df: pd.DataFrame, metric="recall", path=None):
    """One panel per decoy count: `metric` vs amount-ratio difficulty, one line
    per method (mean over seeds & density, with a shaded bootstrap band). Reading
    right-to-left is reading harder-to-easier: every method falls as the amount
    ratio -> 1 (magnitude stops separating rings); the gaps between methods at
    fixed difficulty are the headline."""
    import matplotlib.pyplot as plt

    decoys = sorted(df["n_decoys"].unique())
    methods = list(df["method"].unique())
    cmap = plt.get_cmap("tab10")
    color = {m: cmap(i % 10) for i, m in enumerate(methods)}

    fig, axes = plt.subplots(1, len(decoys), figsize=(4.8 * len(decoys), 4.2),
                             sharey=True, squeeze=False)
    axes = axes[0]
    ratios = sorted(df["amount_ratio"].unique())
    for ax, nd in zip(axes, decoys):
        sub = df[df["n_decoys"] == nd]
        for m in methods:
            xs, ys, los, his = [], [], [], []
            for r in ratios:
                cell = sub[(sub["method"] == m) & (sub["amount_ratio"] == r)]
                if not len(cell):
                    continue
                pt, lo, hi = bootstrap_ci(cell[metric].to_numpy())
                xs.append(r); ys.append(pt); los.append(lo); his.append(hi)
            if xs:
                ax.plot(xs, ys, marker="o", label=m, color=color[m], lw=1.6)
                ax.fill_between(xs, los, his, color=color[m], alpha=0.15)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ratios); ax.set_xticklabels([f"{r:g}" for r in ratios])
        ax.set_xlabel("illicit / honest amount ratio  (<- harder)")
        ax.set_title(f"{nd} decoy communit{'y' if nd == 1 else 'ies'}", fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(metric)
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Difficulty phase diagram: {metric} vs amount-ratio "
                 "(shaded = 95% bootstrap CI)", fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", default="anomaly", choices=["anomaly", "raw"])
    ap.add_argument("--reads", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=1200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--nseeds", type=int, default=3)
    ap.add_argument("--ms-starts", type=int, default=8, dest="ms_starts",
                    help="independent SA restarts for sa_multistart (best-of-n). "
                         "Match to ORBIT via solvers.matched_starts for Variant A.")
    ap.add_argument("--full", action="store_true",
                    help="full 36-cell grid x 20 seeds (run in an ORBIT-enabled environment for ORBIT)")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="override the method set (space-separated). Default = the "
                         "frozen 6 classical methods (+orbit if importable). "
                         "e.g. --methods orbit  runs ORBIT only (E5).")
    ap.add_argument("--instance-family", dest="instance_family",
                    choices=("standard", "mixed"), default="standard",
                    help="'standard' = 36-cell difficulty grid (make_instance); "
                         "'mixed' = overlapping/multi-ring hard family (E6; "
                         "requires make_hard_mixed.py from Phase 1.5).")
    args = ap.parse_args()

    from seeds import TEST_SEEDS
    # E1 method set (runbook D1): trivial floor, greedy, multi-start local_search
    # (already greedy-seeded with restarts=5, so it subsumes a separate
    # sa_multistart), exact MILP, plain SA, and FlowScope -> 6 classical methods.
    # sa_multistart stays in solvers.py but is intentionally omitted here. ORBIT is
    # auto-appended only where importable (Variant A); its absence is Variant B.
    # --methods overrides the whole set (e.g. E5: --methods orbit).
    methods = ["topk_degree", "greedy", "local_search", "milp", "sa", "flowscope"]
    try:
        import orbit  # noqa
        methods.append("orbit")
    except ImportError:
        pass
    if args.methods:
        methods = list(args.methods)

    # instance family: the standard difficulty grid, or the mixed hard family (E6).
    if args.instance_family == "mixed":
        try:
            from make_hard_mixed import mixed_cells, make_mixed_instance
        except ImportError as e:
            raise SystemExit(
                "--instance-family mixed needs make_hard_mixed.py (Phase 1.5), "
                f"not yet present: {e}")
        instance_builder = make_mixed_instance
        family_cells = list(mixed_cells())
    else:
        instance_builder = make_instance
        family_cells = None

    if args.full:
        cells = family_cells if family_cells is not None else list(grid_cells())
        seeds = list(TEST_SEEDS)
    else:   # fast validation slice: 3 amount ratios x 1 density x {0,1} decoys
        cells = (family_cells if family_cells is not None
                 else [Cell(r, 0.10, nd) for r in (1.0, 2.0, 4.0) for nd in (0, 1)])
        seeds = list(TEST_SEEDS)[:args.nseeds]

    print(f"benchmark: {len(cells)} cells x {len(seeds)} seeds x {len(methods)} "
          f"methods, objective={args.objective}, family={args.instance_family}")
    t0 = time.perf_counter()
    df = run_grid(cells, seeds, methods, objective=args.objective,
                  repeats=args.repeats, reads=args.reads, sweeps=args.sweeps,
                  ms_starts=args.ms_starts, instance_builder=instance_builder)
    # E1 outputs go to results/ and figures/ (repo convention: run_benchmark.py
    # writes results/master_table.csv and environment_check.py reads it). Create the
    # dirs here so a direct `--full` run is self-sufficient (Phase 0 step 5).
    from pathlib import Path
    for _d in ("results", "figures"):
        Path(_d).mkdir(parents=True, exist_ok=True)

    # output filenames depend on the family: the mixed run (E6) MUST NOT overwrite
    # the E1 standard-grid artifacts, so it gets its own names.
    is_mixed = (args.instance_family == "mixed")
    res_csv = ("results/benchmark_mixed.csv" if is_mixed
               else "results/benchmark_results.csv")
    mt_csv = ("results/master_table_mixed.csv" if is_mixed
              else "results/master_table.csv")
    recall_png = ("figures/fig_phase_mixed_recall.png" if is_mixed
                  else "figures/fig_phase_recall.png")
    f1_png = ("figures/fig_phase_mixed_f1.png" if is_mixed
              else "figures/fig_phase_f1.png")

    df.drop(columns=["S"]).to_csv(res_csv, index=False)
    print(f"\n== master table (objective={args.objective}, "
          f"family={args.instance_family}) ==")
    mt = master_table(df)
    with pd.option_context("display.width", 240, "display.max_columns", None):
        print(mt.round(3).to_string(index=False))
    mt.to_csv(mt_csv, index=False)
    plot_phase_diagram(df, "recall", recall_png)
    plot_phase_diagram(df, "f1", f1_png)
    wrote = f"{res_csv}, {mt_csv}, {recall_png}, {f1_png}"

    # per-typology recall breakdown (E6): computed from the in-memory frame while it
    # still carries 'S'; run_method is untouched. This is what makes the mixed
    # family's low aggregate recall interpretable (which typology each method saw).
    if is_mixed:
        from make_hard_mixed import topology_recall_breakdown
        long_df, pivot = topology_recall_breakdown(df, cells, seeds,
                                                   objective=args.objective)
        long_df.to_csv("results/mixed_topology_recall_long.csv", index=False)
        pivot.to_csv("results/mixed_topology_recall.csv")
        print("\n== per-typology recall (mixed family; legit_community = "
              "decoy-capture rate) ==")
        with pd.option_context("display.width", 240, "display.max_columns", None):
            print(pivot.round(3).to_string())
        wrote += (", results/mixed_topology_recall.csv, "
                  "results/mixed_topology_recall_long.csv")

    print(f"\nwrote {wrote}  ({time.perf_counter()-t0:.0f}s)")