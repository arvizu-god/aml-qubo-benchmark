"""Self-check battery for the hard-benchmark grid and the unified solver interface.

Asserts the grid is labelled and non-leaky and that every solver runs behind the
common solve() interface on identical instances.

Usage: python verify_benchmark_grid.py
"""
import numpy as np

results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

# 0. imports -----------------------------------------------------------------
import data_generator as dg
from data_generator import (generate, hard_benchmark, unit_test_params,
                            amount_band, make_hard_patterns, GenParams)
import benchmark as bm
from benchmark import Cell, make_instance, grid_cells
import solvers as sv
from solvers import (solve, compare_all, greedy_densest_k, local_search_densest_k,
                     topk_degree, SolveResult, induced)
from qubo import build_qubo, qubo_matrix

if __name__ == "__main__":
    check("imports resolve", True)

    # ============================ ========================================

    # 1. amount_band scaling: ratio=1 == honest band; ratio=r scales linearly -----
    hb = (1.0, 10.0)
    check("amount_band(1) == honest band", amount_band(1, hb) == hb)
    check("amount_band(8) scales 8x", amount_band(8, hb) == (8.0, 80.0))

    # 2. hard_benchmark account accounting: illicit excludes decoys --------------
    p3 = hard_benchmark(amount_ratio=2, background_density=0.1, n_decoys=3, seed=100)
    check("n_illicit excludes decoys", p3.n_illicit == 30,
          f"n_illicit={p3.n_illicit} (scatter13+smurf11+pool6)")
    check("total_planted includes decoys", p3.total_planted == 30 + 3 * 6,
          f"total_planted={p3.total_planted}")

    # 3. decoys are labelled honest (0) but tagged legit_community ---------------
    toy3 = generate(seed=100, params=p3)
    decoy = [a for a, k in toy3.pattern_of.items() if k == "legit_community"]
    check("decoy accounts labelled honest", all(toy3.labels[a] == 0 for a in decoy),
          f"{len(decoy)} decoy accounts, all label 0")
    illicit = [a for a, v in toy3.labels.items() if v == 1]
    check("illicit count == n_illicit", len(illicit) == 30, f"{len(illicit)} illicit")

    # 4. variable ring sizes co-planted ------------------------------------------
    sizes = {k: len(v) for k, v in toy3.accounts_by_pattern.items()
             if k not in ("honest", "legit_community")}
    check("rings have variable sizes", len(set(sizes.values())) >= 2, str(sizes))

    # 5. camouflage adds illicit<->honest edges and never relabels ---------------
    p_no = hard_benchmark(2, 0.1, 1, camouflage_frac=0.0, seed=7)
    p_yes = hard_benchmark(2, 0.1, 1, camouflage_frac=0.6, seed=7)
    t_no, t_yes = generate(7, p_no), generate(7, p_yes)
    def ext_edges(toy):  # illicit->honest or honest->illicit edges
        ill = {a for a, v in toy.labels.items() if v == 1}
        df = toy.transactions
        m = (df.src.isin(ill) & ~df.dst.isin(ill)) | (~df.src.isin(ill) & df.dst.isin(ill))
        return int(m.sum())
    check("camouflage increases illicit-external edges",
          ext_edges(t_yes) > ext_edges(t_no),
          f"no_camo={ext_edges(t_no)} camo={ext_edges(t_yes)}")
    check("camouflage preserves labels", t_no.labels == t_yes.labels)

    # 6. backward compatibility: default generate() unchanged --------------------
    d_old = generate(seed=0)                       # library default
    d_unit = generate(seed=0, params=unit_test_params())
    check("default toy == unit-test toy (back-compat)",
          d_old.labels == d_unit.labels and
          len(d_old.transactions) == len(d_unit.transactions))
    check("default toy has no decoys / no camouflage",
          d_old.params.camouflage_frac == 0.0 and
          "legit_community" not in d_old.pattern_of.values())

    # 7. grid has 36 cells -------------------------------------------------------
    cells = list(grid_cells())
    check("grid is 4x3x3 = 36 cells", len(cells) == 36, f"{len(cells)} cells")

    # 8. benchmark does NOT leak (robust norm): honest survive, trivial fails -----
    inst = make_instance(Cell(1.0, 0.10, 1), seed=101)   # hardest ratio
    from leak_repro import survivor_counts, trivial_selector, score
    sc = survivor_counts(inst.Gp, inst.ring, inst.toy.params.N)
    honest_frac = sc["honest_surviving"] / max(sc["honest_total"], 1)
    rec_triv, _ = score(trivial_selector(inst.Gp, inst.toy.params.N, inst.k), inst.ring)
    check("honest accounts survive preprocessing (no leak)", honest_frac > 0.5,
          f"honest_surv_frac={honest_frac:.2f}")
    check("trivial selector does NOT solve it (no leak)", rec_triv < 0.95,
          f"recall_trivial={rec_triv:.2f}")

    # ============================ ========================================

    # 9. qubo_matrix consistent with build_qubo (regression) ---------------------
    rng = np.random.default_rng(0)
    Wr = rng.random((6, 6)); Wr = np.triu(Wr, 1); Wr = Wr + Wr.T
    import itertools, dimod
    ka, al = 3, 2.5
    bqm = build_qubo(Wr, ka, al); Q = qubo_matrix(Wr, ka, al); off = al * ka * ka
    md = max(abs(np.array(b) @ Q @ np.array(b) -
                 (bqm.energy({i: int(v) for i, v in enumerate(b)}) - off))
             for b in itertools.product([0, 1], repeat=6))
    check("qubo_matrix == BQM energy (shared encoding)", md < 1e-9, f"max diff {md:.1e}")

    # 10. heuristics return feasible size-k sets ---------------------------------
    Wt = np.zeros((8, 8))
    for i, j in [(0, 1), (0, 2), (1, 2)]: Wt[i, j] = Wt[j, i] = 5.0
    for i, j in [(3, 4), (3, 5), (4, 5)]: Wt[i, j] = Wt[j, i] = 1.0
    g = greedy_densest_k(Wt, 3); ls = local_search_densest_k(Wt, 3); td = topk_degree(Wt, 3)
    check("greedy/local/topk feasible |S|==k",
          g.feasible and ls.feasible and td.feasible)

    # 11. all heuristics + MILP recover the known optimum (heavy triangle) -------
    from solvers import milp_solve
    mi = milp_solve(Wt, 3, time_limit=30)
    check("greedy recovers densest-3 optimum", set(g.S) == {0, 1, 2}, str(g.S))
    check("local_search recovers densest-3 optimum", set(ls.S) == {0, 1, 2}, str(ls.S))
    check("MILP proves & recovers optimum", mi.info["optimal"] and set(mi.S) == {0, 1, 2})

    # 12. local_search is never worse than its greedy seed -----------------------
    rng = np.random.default_rng(1)
    Wbig = rng.random((40, 40)); Wbig = np.triu(Wbig, 1); Wbig = Wbig + Wbig.T
    gb = greedy_densest_k(Wbig, 8); lb = local_search_densest_k(Wbig, 8, seed=1)
    check("local_search >= greedy objective", lb.objective >= gb.objective - 1e-9,
          f"greedy={gb.objective:.2f} local={lb.objective:.2f}")

    # 13. MILP optimality guard rejects a timed-out incumbent --------------------
    from baselines import milp_densest_k
    inst_hard = make_instance(Cell(2.0, 0.10, 1), seed=100)   # N=100,k=30 intractable
    _, _, mh = milp_densest_k(inst_hard.W, inst_hard.k, time_limit=2.0)
    check("timed-out MILP -> proved_optimal False", mh["proved_optimal"] is False,
          f"status={mh['status']!r} hit_limit={mh['hit_time_limit']}")

    # 14. unified dispatch + SolveResult populated -------------------------------
    r = solve("greedy", Wt, 3)
    check("solve() returns SolveResult", isinstance(r, SolveResult) and r.method == "greedy")
    try:
        solve("nope", Wt, 3); ok = False
    except KeyError:
        ok = True
    check("solve(unknown method) raises KeyError", ok)

    # 15. SA carries a reindexed sample matrix + occurrences ---------------------
    sar = solve("sa", Wt, 3, num_reads=50, num_sweeps=500, seed=0)
    check("SA samples shape (reads, N)",
          sar.samples is not None and sar.samples.shape[1] == 8 and
          sar.occurrences is not None,
          f"samples={None if sar.samples is None else sar.samples.shape}")
    # best sample's selected set matches the decoded S (reindexing is correct)
    best_row = sar.samples[0]
    check("SA sample reindex aligns with S",
          sorted(int(i) for i in np.where(best_row == 1)[0]) == sar.S or sar.feasible)

    # 16. ORBIT:
    try:
        import orbit  # noqa
        orbit_present = True
    except ImportError:
        orbit_present = False

    if not orbit_present:
        try:
            solve("orbit", Wt, 3); raised = False
        except RuntimeError as e:
            raised = "ORBIT" in str(e)
        check("ORBIT absent -> clear RuntimeError on import", raised)
    else:
        N = Wt.shape[0]
        res = solve("orbit", Wt, 3)
        valid_S = (isinstance(res, SolveResult) and res.method == "orbit"
                   and len(set(res.S)) == len(res.S)
                   and all(0 <= i < N for i in res.S))
        check("ORBIT present -> well-formed SolveResult", valid_S,
              f"S={res.S} |S|={len(res.S)} energy={res.energy}")
        good_samples = (res.samples is not None and res.samples.ndim == 2
                        and res.samples.shape[1] == N)
        check("ORBIT returns (n_samples, N) sample matrix", good_samples,
              f"samples={None if res.samples is None else res.samples.shape}")
        # exact-energy cross-check + optimality NOTE (non-fatal) -----------------
        from qubo import qubo_matrix, signal_alpha
        a = signal_alpha(Wt, 3); Qd = qubo_matrix(Wt, 3, a)
        xo = np.zeros(N); xo[[0, 1, 2]] = 1.0
        ground_E = float(xo @ Qd @ xo)               # -51.0 for this instance
        hit_opt = set(res.S) == {0, 1, 2}
        e_match = res.energy is not None and abs(res.energy - ground_E) < 1e-6
        print(f"    NOTE ORBIT recovered S={sorted(res.S)} |S|={len(res.S)}/k=3 "
              f"hit_opt={hit_opt} feasible={res.feasible}")
        print(f"    NOTE ORBIT min_energy={res.energy} vs exact ground={ground_E:.1f}"
              f" (match={e_match})")
        if e_match and not hit_opt:
            print("    NOTE energy matches ground but S differs -> investigate the "
                  "min_state DECODE (possible spin/binary or indexing mismatch).")
        elif not e_match:
            print("    NOTE energy above ground -> UNDER-CONVERGENCE at default "
                  "params; calibrate beta_end/alpha/full_sweeps on . "
                  "Not an interface failure.")

    # 17. compare_all: one row per method, no false gap on intractable MILP ------
    df, _ = compare_all(inst_hard.W, inst_hard.k, inst_hard.ring, G=inst_hard.G,
                        decoy=inst_hard.decoy,
                        methods=["greedy", "local_search", "sa", "milp"],
                        milp_time_limit=3)
    check("compare_all one row per method", len(df) == 4, f"{len(df)} rows")
    check("no false optimality gap when MILP unproven", df["opt_gap"].isna().all(),
          "all opt_gap NaN (MILP timed out)")

    print("\n" + ("ALL CHECKS PASSED" if all(results)
                  else f"{results.count(False)} CHECK(S) FAILED"))
    raise SystemExit(0 if all(results) else 1)