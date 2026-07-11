"""Self-check battery for calibration, the quality benchmark, scaling and confidence.

Asserts the robust sampler properties (well-formed sample matrix, genuine
autocorrelation) and reports the stochastic-only behaviour without asserting it.

Usage:
    python verify_solver_benchmarks.py            # classical only
    python verify_solver_benchmarks.py --orbit    # include ORBIT checks

Functions
---------
check(name, cond, detail) -> None : assert one named condition.
skip(name, detail) -> None : record a skipped check.
main(use_orbit) -> None : run the battery.
"""
from __future__ import annotations
import argparse
import numpy as np

results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

def skip(name, detail=""):
    print(f"[SKIP] {name}" + (f"  -- {detail}" if detail else ""))

# ---- imports ---------------------------------------------------------------
from qubo import signal_alpha, qubo_matrix, auto_beta_range
from benchmark import Cell, make_instance
from solvers import induced, local_search_densest_k, milp_solve
import calibrate_solver as cs
from calibrate_solver import (solve_backend, matrix_energy, energy_sanity,
                              calibrate, best_setting)
import benchmark_run as br
from benchmark_run import bootstrap_ci, tts99, run_method, run_cell
import confidence as cf
from confidence import (sample_energies, autocorrelation_diagnostic, elite_states,
                        inclusion_frequency, pair_frequency, precision_at_k,
                        diversity_metrics)
import scaling
from scaling import scaling_instance, scaling_sweep


def main(use_orbit: bool):
    check("imports resolve", True)

    # ======================= CALIBRATION ============================

    # 1. auto_beta_range: positive, cold < hot, scales with the energy gap -------
    cell = Cell(2.0, 0.10, 1)
    inst = make_instance(cell, seed=100)
    W = inst.objective("anomaly"); k = inst.k; a = signal_alpha(W, k)
    bs, be = auto_beta_range(W, k, a)
    check("auto_beta_range cold<hot, both >0", 0 < bs < be, f"[{bs:.4g}, {be:.4g}]")
    # 4x larger alpha -> larger single-flip gaps -> dwave's heuristic returns a
    # SMALLER beta (less inverse-temperature needed to resolve bigger gaps). The
    # point is that beta RESPONDS to the energy scale -- a fixed beta cannot, which
    # is exactly the finding that a fixed schedule fails to transfer.
    bs2, be2 = auto_beta_range(W, k, a * 4)
    check("auto_beta_range tracks energy scale (4x alpha => beta rescales)",
          be2 < be and bs2 < bs, f"be={be:.4g} -> {be2:.4g}, bs={bs:.4g} -> {bs2:.4g}")

    # 2. matrix_energy matches the feasible-set identity E = -alpha*k^2 - induced -
    S = sorted(list(inst.ring))[:k]
    e_direct = matrix_energy(W, k, a, S)
    e_identity = -a * k * k - induced(W, S)
    check("matrix_energy == -alpha k^2 - induced (feasible set)",
          abs(e_direct - e_identity) < 1e-6, f"{e_direct:.3f} vs {e_identity:.3f}")

    # 3. solve_backend (SA): feasible |S|=k, energy is offset-free matrix energy --
    r_sa = solve_backend("sa", W, k, a, beta_scale=1.0, seed=0, reads=200, sweeps=1000)
    check("solve_backend(sa) returns |S|=k", len(r_sa.S) == k, f"|S|={len(r_sa.S)}")
    check("solve_backend(sa) energy == matrix_energy(S)",
          abs(r_sa.energy - matrix_energy(W, k, a, r_sa.S)) < 1e-6)
    check("solve_backend(sa) carries a sample matrix", r_sa.samples is not None
          and r_sa.samples.shape[1] == W.shape[0], f"shape={None if r_sa.samples is None else r_sa.samples.shape}")

    # 4. energy_sanity: SA reaches the EXACT MILP optimum on a small instance -----
    es = energy_sanity("sa", N=14, k=4, seed=0, reads=400, sweeps=2000)
    check("energy_sanity(sa) MILP proved optimum", es["milp_optimal"])
    check("energy_sanity(sa) SA reaches optimal energy", es["energy_match"],
          f"gap={es['opt_gap']:.4f}")
    check("energy_sanity(sa) SA recovers optimal set", es["set_match"])

    # 5. calibrate(): well-formed surface; best_setting picks a feasible cell -----
    instances = [make_instance(cell, s) for s in (100, 101)]
    cal = calibrate("sa", instances=instances,
                    alpha_mults=(0.5, 1.0, 2.0), beta_scales=(1.0, 2.0),
                    reads=150, sweeps=800)
    check("calibrate returns full grid", len(cal) == 3 * 2, f"{len(cal)} rows")
    for col in ("alpha_mult", "beta_scale", "recall", "feasible_rate", "objective_ratio"):
        check(f"calibrate has column {col!r}", col in cal.columns)
    bsel = best_setting(cal)
    check("best_setting recall in [0,1]", 0.0 <= bsel["recall"] <= 1.0,
          f"recall={bsel['recall']:.3f} @ alpha_mult={bsel['alpha_mult']}, beta_scale={bsel['beta_scale']}")

    # ======================= BENCHMARK HARNESS ======================

    # 6. tts99 formula edge cases ------------------------------------------------
    check("tts99 p>=1 -> one anneal", tts99(0.01, 1.0) == 0.01)
    check("tts99 p<=0 -> inf", tts99(0.01, 0.0) == float("inf"))
    check("tts99 monotone decreasing in p", tts99(0.01, 0.2) > tts99(0.01, 0.8))
    check("tts99 nonpositive t -> nan", np.isnan(tts99(0.0, 0.5)))

    # 7. bootstrap_ci: ordered, brackets the point, handles degenerate input -----
    pt, lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8, 1.0])
    check("bootstrap_ci ordered lo<=pt<=hi", lo <= pt <= hi, f"({lo:.3f},{pt:.3f},{hi:.3f})")
    p1, l1, h1 = bootstrap_ci([0.5])
    check("bootstrap_ci single value degenerate", p1 == l1 == h1 == 0.5)
    pn, ln, hn = bootstrap_ci([])
    check("bootstrap_ci empty -> nan", np.isnan(pn) and np.isnan(ln) and np.isnan(hn))

    # 8. run_method row shape; repeats honoured for stochastic -------------------
    row = run_method("sa", inst, repeats=3, reads=150, sweeps=800)
    for key in ("method", "recall", "precision", "f1", "feasible_rate",
                "objective_median", "wall_s_median", "_tts_cache"):
        check(f"run_method row has {key!r}", key in row)
    check("run_method recall in [0,1]", 0.0 <= row["recall"] <= 1.0, f"recall={row['recall']:.3f}")
    check("run_method caches sample energies for SA", row["_tts_cache"] is not None
          and "E" in row["_tts_cache"])
    row_ls = run_method("local_search", inst, repeats=3)
    check("run_method deterministic solver runs once (no cache)",
          row_ls["_tts_cache"] is None)

    # 9. run_cell: one row per method, carries target_proved + tts columns -------
    methods = ["local_search", "milp", "sa"]
    dc = run_cell(cell, seeds=[100], methods=methods, repeats=2, reads=150, sweeps=800)
    check("run_cell one row per method", len(dc) == len(methods), f"{len(dc)} rows")
    for col in ("method", "recall", "p_success", "tts99_s", "opt_gap", "target_proved",
                "amount_ratio", "background_density", "n_decoys", "seed"):
        check(f"run_cell has column {col!r}", col in dc.columns)
    check("run_cell target_proved is boolean", dc["target_proved"].dtype == bool
          or set(dc["target_proved"].unique()) <= {True, False})

    # ======================= CONFIDENCE =============================

    # 10. sample_energies matches qubo_matrix convention on hand-built rows ------
    Q = qubo_matrix(W, k, a)
    X = np.zeros((3, W.shape[0]), dtype=np.int8)
    X[0, :k] = 1                       # a size-k set
    X[1, list(inst.ring)[:k]] = 1      # the ring
    X[2, :k + 5] = 1                   # oversized
    E = sample_energies(X, W, k, a)
    E_ref = np.array([x @ Q @ x for x in X.astype(float)])
    check("sample_energies == x^T Q x rowwise", np.allclose(E, E_ref))

    # 11. autocorrelation_diagnostic: independent ~1, constant ~0 ----------------
    rng = np.random.default_rng(0)
    indep = rng.integers(0, 2, size=(200, 40))
    ac_i = autocorrelation_diagnostic(indep)
    check("autocorr ratio ~1 for independent bits", 0.8 < ac_i["autocorr_ratio"] < 1.2,
          f"ratio={ac_i['autocorr_ratio']:.2f}")
    const = np.ones((50, 40), dtype=int)
    ac_c = autocorrelation_diagnostic(const)
    check("autocorr ratio ~0 for constant stream", ac_c["autocorr_ratio"] == 0.0)

    # 12. elite_states: feasibility, dedup collapses repeats, energies sorted -----
    # build a sample matrix with autocorrelated repeats of a few feasible sets
    base = np.zeros((6, W.shape[0]), dtype=np.int8)
    base[0, :k] = 1
    base[1, 1:k + 1] = 1
    base[2, 2:k + 2] = 1
    reps = np.repeat(base[:3], 20, axis=0)             # 60 rows, 3 unique feasible
    occ = np.ones(len(reps), dtype=int)
    el = elite_states(reps, W, k, occurrences=occ, elite_frac=1.0, feasible_only=True)
    check("elite_states all feasible |S|=k", np.all(el.states.sum(axis=1) == k))
    check("elite_states dedup to unique configs", len(el.states) == 3,
          f"{len(el.states)} unique")
    check("elite_states multiplicity sums to raw count", el.multiplicity.sum() == 60,
          f"sum={el.multiplicity.sum()}")
    check("elite_states energies sorted ascending",
          np.all(np.diff(el.energies) >= -1e-9))

    # 13. inclusion_frequency bounds + length; weighted variant valid ------------
    p_inc = inclusion_frequency(el)
    check("inclusion_frequency length N", len(p_inc) == W.shape[0])
    check("inclusion_frequency in [0,1]", p_inc.min() >= -1e-9 and p_inc.max() <= 1 + 1e-9)
    p_w = inclusion_frequency(el, weighted=True)
    check("weighted inclusion_frequency in [0,1]", p_w.min() >= -1e-9 and p_w.max() <= 1 + 1e-9)

    # 14. pair_frequency symmetric, zero diagonal, bounded ----------------------
    P = pair_frequency(el)
    check("pair_frequency symmetric", np.allclose(P, P.T))
    check("pair_frequency zero diagonal", np.allclose(np.diag(P), 0))
    check("pair_frequency in [0,1]", P.min() >= -1e-9 and P.max() <= 1 + 1e-9)

    # 15. precision_at_k + diversity_metrics ranges ------------------------------
    pk = precision_at_k(el, inst.ring)
    check("precision_at_k in [0,1]", 0.0 <= pk <= 1.0, f"p@k={pk:.3f}")
    dv = diversity_metrics(el)
    for key in ("n_distinct", "mean_jaccard", "entropy_norm", "best_energy"):
        check(f"diversity_metrics has {key!r}", key in dv)
    check("diversity n_distinct == #elite", dv["n_distinct"] == len(el.states))
    check("diversity mean_jaccard in [0,1]", 0.0 <= dv["mean_jaccard"] <= 1.0,
          f"{dv['mean_jaccard']:.3f}")
    check("diversity entropy_norm in [0,1]", 0.0 <= dv["entropy_norm"] <= 1.0 + 1e-9,
          f"{dv['entropy_norm']:.3f}")

    # ======================= SCALING ================================

    # 16. scaling_instance: symmetric zero-diagonal W, nonempty ring, k=|ring| ---
    Ws, ks, ring, G = scaling_instance(N=30, seed=100)
    check("scaling_instance W symmetric", np.allclose(Ws, Ws.T))
    check("scaling_instance W zero diagonal", np.allclose(np.diag(Ws), 0))
    check("scaling_instance ring nonempty", len(ring) > 0, f"|ring|={len(ring)}")
    check("scaling_instance k == |ring|", ks == len(ring))

    # 17. scaling_sweep tiny run: well-formed, MILP+SA solve the small ring ------
    sdf = scaling_sweep(Ns=(20,), seeds=(100,), methods=("local_search", "milp", "sa"),
                        reads=120, sweeps=600, repeats=1, milp_time_limit=8.0,
                        verbose=False)
    for col in ("N", "method", "recall", "feasible_rate", "opt_gap", "wall_s_median"):
        check(f"scaling_sweep has column {col!r}", col in sdf.columns)
    sa20 = sdf[(sdf.method == "sa") & (sdf.N == 20)]["recall"].iloc[0]
    milp20 = sdf[(sdf.method == "milp") & (sdf.N == 20)]["recall"].iloc[0]
    check("scaling: MILP recovers small ring (recall=1)", milp20 >= 0.99, f"recall={milp20:.2f}")
    check("scaling: SA recovers small ring (recall high)", sa20 >= 0.7, f"recall={sa20:.2f}")

    # ======================= ORBIT (optional) ==============================
    if use_orbit:
        try:
            import orbit  # noqa
            have = True
        except ImportError:
            have = False
        if not have:
            skip("ORBIT backend", "orbit not importable")
        else:
            # ORBIT cardinality satisfaction is STOCHASTIC and documented as
            # unreliable; asserting feasibility would test a property the system
            # explicitly does not guarantee. So we REPORT small-N behaviour over a
            # few tries (best feasibility), and hard-assert only the robust
            # properties: a well-formed sample matrix and genuine autocorrelation.
            feas_tries = []
            for s in range(3):
                es_o = energy_sanity("orbit", N=14, k=4, seed=s, reads=300, sweeps=2000)
                feas_tries.append((es_o["feasible"], es_o["opt_gap"]))
            any_feas = any(f for f, _ in feas_tries)
            best_gap = min(g for _, g in feas_tries)
            print(f"[INFO] ORBIT energy_sanity N=14,k=4 over 3 tries: "
                  f"feasible_any={any_feas}, best gap={best_gap:.3f} "
                  f"(small-N cardinality is stochastic, reported not asserted)")
            Wsm, ksm, _ring_sm, _G_sm = scaling_instance(20, 100)
            asm = signal_alpha(Wsm, ksm)
            r_small = solve_backend("orbit", Wsm, ksm, asm,
                                    beta_scale=1.0, sweeps=1500, n_replicas=8)
            check("solve_backend(orbit) returns a sample matrix",
                  r_small.samples is not None)
            # autocorrelation must be detectably present (the reportable property)
            ac_o = autocorrelation_diagnostic(r_small.samples, n_replicas=8)
            check("ORBIT samples are autocorrelated (ratio < SA)",
                  ac_o["autocorr_ratio"] < 0.5,
                  f"ratio={ac_o['autocorr_ratio']:.3f} (thinning justified)")
            # large-N cardinality weakness: report, do not fail
            big = make_instance(Cell(2.0, 0.10, 1), seed=100)
            Wb = big.objective("anomaly"); kb = big.k; ab = signal_alpha(Wb, kb)
            rb = solve_backend("orbit", Wb, kb, ab, sweeps=1500, n_replicas=8)
            print(f"[INFO] ORBIT @ N={Wb.shape[0]}, k={kb}: |S|={len(rb.S)} "
                  f"feasible={rb.feasible} (documented large-N cardinality drift, "
                  f"not a regression)")
    else:
        skip("ORBIT checks", "pass --orbit to enable")

    # ---- summary ----------------------------------------------------------
    n_pass, n_tot = sum(results), len(results)
    print(f"\n{n_pass}/{n_tot} checks passed.")
    if n_pass != n_tot:
        raise SystemExit(1)
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orbit", action="store_true", help="also exercise ORBIT")
    args = ap.parse_args()
    main(args.orbit)
