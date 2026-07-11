"""Classical baselines: exact MILP densest-k and a FlowScope-style detector.

Functions
---------
milp_densest_k(W, k, time_limit) -> (set, float, bool) : exact densest-k via PuLP/CBC.
    in: weight matrix, budget, time cap; out: (selected set, objective, optimal flag).
flowscope_topk(G, k, imbalance_penalty) -> set : pass-through-flow ranking detector.
compare_methods(params, seeds, k, ...) -> pd.DataFrame : run SA-QUBO vs MILP vs
    FlowScope across seeds/N; out: tidy per-run metrics frame.
compare_summary(df) -> pd.DataFrame : mean metrics per method.
jaccard(A, B) -> float : set overlap.
"""

from __future__ import annotations
import time
import numpy as np
import networkx as nx


# ---------------------------------------------------------------------------
# 1. MILP -- exact densest-k via PuLP + CBC ---------------------------------
# ---------------------------------------------------------------------------
def milp_densest_k(W: np.ndarray, k: int, time_limit: float | None = 60.0):
    """Exact densest-k on the symmetric weight matrix W. Returns
    (S, objective, info) with info carrying wall time and the CBC status.

    SIGNED-SAFE (): the anomaly objective W~ has NEGATIVE entries. With only
    y_ij <= x_i, y_ij <= x_j the solver would set y_ij = 0 on a negative pair even
    when both endpoints are selected, hiding the penalty and REPORTING AN INFLATED
    optimum -- so every optimality gap computed against it would be wrong. We
    therefore (a) create y_ij for every NONZERO pair (not only W>0) and (b) add
    the full product lower bound y_ij >= x_i + x_j - 1, which forces y_ij = 1 when
    both are selected. On a nonnegative W' this returns the same answer as before;
    the extra constraints are just inactive."""
    import pulp

    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if W[i, j] != 0]
    signed = bool((W < 0).any())

    prob = pulp.LpProblem("densest_k", pulp.LpMaximize)
    x = {i: pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n)}
    y = {(i, j): pulp.LpVariable(f"y_{i}_{j}", lowBound=0, upBound=1)
         for (i, j) in pairs}

    prob += pulp.lpSum(W[i, j] * y[(i, j)] for (i, j) in pairs)   # objective
    prob += pulp.lpSum(x.values()) == k                           # |S| = k
    for (i, j) in pairs:
        prob += y[(i, j)] <= x[i]
        prob += y[(i, j)] <= x[j]
        if signed:                       # needed only when negatives are present
            prob += y[(i, j)] >= x[i] + x[j] - 1

    t0 = time.perf_counter()
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    wall = time.perf_counter() - t0

    S = sorted(i for i in range(n) if x[i].value() is not None
               and x[i].value() > 0.5)
    # CBC reports status "Optimal" even when it merely returned the incumbent at
    # the time limit (verified on the N=100,k=30 hard benchmark). PuLP's status
    # therefore CANNOT be trusted alone: optimality is credited ONLY when CBC
    # also terminated comfortably before the wall. A timed-out incumbent gets
    # proved_optimal=False so no false optimality gap is ever reported.
    hit_limit = time_limit is not None and wall >= 0.9 * time_limit
    proved_optimal = (pulp.LpStatus[prob.status] == "Optimal") and not hit_limit
    info = {"wall_time_s": wall, "status": pulp.LpStatus[prob.status],
            "proved_optimal": proved_optimal, "hit_time_limit": hit_limit,
            "n_pairs": len(pairs), "signed": signed}
    return S, float(pulp.value(prob.objective) or 0.0), info


# ---------------------------------------------------------------------------
# 2. FlowScope -- compact flow-anomaly detector -----------------------------
# ---------------------------------------------------------------------------
def flowscope_topk(G: nx.DiGraph, k: int, imbalance_penalty: float = 1.0):
    """Greedily assemble a source->middle->destination flow block, FlowScope-style,
    then return its top-k accounts. Uses the per-node flow quantities annotated by
    to_network (in_weight, out_weight, f = min(in,out), imbalance = |in-out|).

    Procedure (compact, honestly NOT the full AAAI-20 algorithm):
      * middle score m(v) = f(v) - penalty * imbalance(v)   (high pass-through,
        low retention -> mule-like). Seed with the best middles.
      * for each chosen middle, pull in its strongest in-neighbour (a source leg)
        and strongest out-neighbour (a destination leg), since a laundering block
        is the middle PLUS the accounts feeding/draining it.
      * keep adding until k accounts are collected; rank ties by incident flow.
    """
    t0 = time.perf_counter()
    nodes = list(G.nodes)
    f = {v: G.nodes[v].get("f", 0.0) for v in nodes}
    imb = {v: G.nodes[v].get("imbalance", 0.0) for v in nodes}
    middle_score = {v: f[v] - imbalance_penalty * imb[v] for v in nodes}

    order = sorted(nodes, key=lambda v: middle_score[v], reverse=True)
    chosen: list = []
    seen: set = set()

    def add(v):
        if v not in seen:
            seen.add(v); chosen.append(v)

    for m in order:
        if len(chosen) >= k:
            break
        add(m)
        # strongest in-neighbour (source leg) and out-neighbour (dest leg)
        ins = [(u, G[u][m]["amount"]) for u in G.predecessors(m)]
        outs = [(w, G[m][w]["amount"]) for w in G.successors(m)]
        if ins:
            add(max(ins, key=lambda t: t[1])[0])
        if len(chosen) < k and outs:
            add(max(outs, key=lambda t: t[1])[0])

    # if still short of k, top up by raw pass-through f
    if len(chosen) < k:
        for v in sorted(nodes, key=lambda v: f[v], reverse=True):
            if len(chosen) >= k:
                break
            add(v)

    S = sorted(chosen[:k])
    info = {"wall_time_s": time.perf_counter() - t0}
    return S, info


# ---------------------------------------------------------------------------
# 3. SCORING helpers --------------------------------------------------------
# ---------------------------------------------------------------------------
def _score(S, ring, Gp):
    from interpret import induced_weight
    S, ring = set(S), set(ring)
    hit = S & ring
    rec = len(hit) / len(ring) if ring else 0.0
    prec = len(hit) / len(S) if S else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    return {"recall": rec, "precision": prec, "f1": f1,
            "induced_weight": induced_weight(Gp, S)}


def jaccard(A, B) -> float:
    A, B = set(A), set(B)
    return len(A & B) / len(A | B) if (A | B) else 1.0


# ---------------------------------------------------------------------------
# 4. HEAD-TO-HEAD HARNESS ---------------------------------------------------
# ---------------------------------------------------------------------------
def compare_methods(params, seeds=None, k: int | None = None,
                    epsilon: float = 0.05, num_reads: int = 300,
                    num_sweeps: int = 2500, milp_time_limit: float = 60.0):
    """Run SA-QUBO, MILP, and FlowScope on the SAME instances; return a tidy
    DataFrame (one row per method per seed) plus the SA-vs-MILP optimality gap
    and set overlap. Intended for a single recoverable pattern (use
    data_generator.scatter_only) so recall and the optimum are unambiguous."""
    import pandas as pd
    from seeds import TEST_SEEDS
    if seeds is None:
        seeds = TEST_SEEDS
    from data_generator import generate
    from to_network import build_network
    from graph import build_gprime, weight_matrix
    from qubo import build_qubo, signal_alpha
    from solve import solve_qubo
    from interpret import interpret_run

    if k is None:
        k = params.total_illicit

    rows = []
    for seed in seeds:
        toy = generate(seed=seed, params=params)
        G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
        Gp = build_gprime(G, epsilon=epsilon, normalize=True)
        W = weight_matrix(Gp, params.N)
        ring = toy.illicit_accounts

        # --- SA-QUBO ---
        a = signal_alpha(W, k)
        ss = solve_qubo(build_qubo(W, k, a), num_reads=num_reads,
                        num_sweeps=num_sweeps, seed=seed)
        r = interpret_run(ss, Gp, toy.labels, k)
        sa_S = r["S_star"]
        sa = _score(sa_S, ring, Gp)
        sa.update(method="SA-QUBO", seed=seed, N=params.N, k=k,
                  wall_time_s=ss.info.get("wall_time_s"))

        # --- MILP (exact) ---
        milp_S, milp_obj, milp_info = milp_densest_k(W, k, milp_time_limit)
        mi = _score(milp_S, ring, Gp)
        mi.update(method="MILP", seed=seed, N=params.N, k=k,
                  wall_time_s=milp_info["wall_time_s"])

        # --- FlowScope ---
        fs_S, fs_info = flowscope_topk(G, k)
        fs = _score(fs_S, ring, Gp)
        fs.update(method="FlowScope-inspired", seed=seed, N=params.N, k=k,
                  wall_time_s=fs_info["wall_time_s"])

        # SA-vs-MILP solver-quality fields (attached to the SA row).
        # opt_gap is only a TRUE optimality gap when CBC proved optimality;
        # if it hit the time limit, report NaN rather than a fake "gap".
        milp_optimal = milp_info["status"] == "Optimal"
        opt = mi["induced_weight"] or 1.0
        def _gap(w):
            return (opt - w) / opt if milp_optimal else float("nan")
        sa["opt_gap"] = _gap(sa["induced_weight"])
        sa["jaccard_vs_milp"] = jaccard(sa_S, milp_S)
        mi["opt_gap"] = 0.0 if milp_optimal else float("nan")
        mi["jaccard_vs_milp"] = 1.0
        fs["opt_gap"] = _gap(fs["induced_weight"])
        fs["jaccard_vs_milp"] = jaccard(fs_S, milp_S)
        for row in (sa, mi, fs):
            row["milp_status"] = milp_info["status"]

        rows += [sa, mi, fs]

    cols = ["method", "N", "seed", "k", "recall", "precision", "f1",
            "induced_weight", "opt_gap", "jaccard_vs_milp", "milp_status",
            "wall_time_s"]
    return pd.DataFrame(rows)[cols]


def compare_summary(df):
    """mean per method across seeds (for the report's head-to-head table)."""
    import pandas as pd
    g = df.groupby("method")
    return g[["recall", "precision", "f1", "induced_weight", "opt_gap",
              "jaccard_vs_milp", "wall_time_s"]].mean().round(3)