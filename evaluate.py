"""Multi-seed evaluation harness and penalty/prune/budget sweeps.

Functions
---------
run_components(params, seed, epsilon) -> (G, Gp, W, ring) : build one instance.
evaluate(params, seeds, num_reads, num_sweeps) -> pd.DataFrame : per-seed recall/
    precision/F1/weight-ratio for the single-ring pipeline.
summarise(df) -> pd.DataFrame : mean +/- std over seeds.
sweep_alpha / sweep_epsilon / sweep_k(params, seeds, ...) -> pd.DataFrame :
    document each failure mode by sweeping one knob; out: metric-vs-knob table.
evaluate_multipattern(params, seeds, k, deflate, ...) -> pd.DataFrame :
    averaged per-typology recall via deflation across seeds.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from seeds import TUNING_SEEDS, TEST_SEEDS
from data_generator import GenParams, generate, scatter_only
from to_network import build_network
from graph import build_gprime, weight_matrix
from qubo import build_qubo, signal_alpha
from solve import solve_qubo
from interpret import interpret_run, induced_weight, per_pattern_recovery
from deflation import extract_multiple


# ---------------------------------------------------------------------------
# 1. ONE INSTANCE -> reusable components ------------------------------------
# ---------------------------------------------------------------------------
def run_components(params: GenParams, seed: int, epsilon: float):
    """Generate one toy and build G' + weight matrix + ground truth."""
    toy = generate(seed=seed, params=params)
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=epsilon, normalize=True)
    W = weight_matrix(Gp, params.N)
    return toy, Gp, W, toy.illicit_accounts


def _f1(recall: float, precision: float) -> float:
    return (2 * recall * precision / (recall + precision)
            if (recall + precision) > 0 else 0.0)


def evaluate_one(Gp, W, labels, ring, k, alpha, num_reads, num_sweeps,
                 seed) -> dict:
    """Solve one prepared instance and return its metrics row."""
    bqm = build_qubo(W, k, alpha)
    ss = solve_qubo(bqm, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
    r = interpret_run(ss, Gp, labels, k)
    opt = induced_weight(Gp, ring)                 # planted ring's G' weight
    r["f1"] = _f1(r["recall"], r["precision"])
    r["ring_opt_weight"] = opt
    r["weight_gap"] = opt - r["induced_weight"]    # 0 means optimum recovered
    r["weight_ratio"] = (r["induced_weight"] / opt) if opt > 0 else 0.0
    r["alpha"] = alpha
    r["seed"] = seed
    return r


# ---------------------------------------------------------------------------
# 2. -- multi-seed single-extraction evaluation -----------------------
# ---------------------------------------------------------------------------
_METRIC_COLS = ["seed", "recall", "precision", "f1", "cardinality_ok",
                "induced_weight", "ring_opt_weight", "weight_ratio",
                "weight_gap", "reads_at_best", "num_reads", "wall_time_s"]


def evaluate(params: GenParams | None = None, seeds=TEST_SEEDS,
             k: int | None = None, epsilon: float = 0.05,
             alpha: float | None = None, num_reads: int = 400,
             num_sweeps: int = 3000) -> pd.DataFrame:
    """Run the single-extraction pipeline over several seeds; tidy DataFrame."""
    params = params or scatter_only(N=100)
    if k is None:
        k = params.total_illicit

    rows = []
    for seed in seeds:
        _, Gp, W, ring = run_components(params, seed, epsilon)
        a = alpha if alpha is not None else signal_alpha(W, k)
        labels = {v: Gp.nodes[v].get("label", 0) for v in Gp.nodes}
        rows.append(evaluate_one(Gp, W, labels, ring, k, a,
                                 num_reads, num_sweeps, seed))
    return pd.DataFrame(rows)[_METRIC_COLS]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """mean +/- std for the numeric metrics across seeds."""
    cols = ["recall", "precision", "f1", "induced_weight", "weight_ratio",
            "weight_gap", "reads_at_best", "wall_time_s"]
    out = pd.DataFrame({"mean": df[cols].mean(), "std": df[cols].std()})
    out.loc["cardinality_ok_rate"] = [df["cardinality_ok"].mean(), np.nan]
    return out.round(3)


# ---------------------------------------------------------------------------
# 3. -- parameter sweeps (single recoverable pattern) -----------------
# ---------------------------------------------------------------------------
def sweep_alpha(params: GenParams | None = None, seeds=TUNING_SEEDS,
                alphas=(0.1, 0.25, 0.5, 1, 2, 6, 25, 100),
                k: int | None = None, epsilon: float = 0.05,
                num_reads: int = 250, num_sweeps: int = 2000) -> pd.DataFrame:
    """Vary alpha across the binding bound (~ max weighted degree of G', not N).
        alpha too small -> penalty doesn't bind, |S*| > k (cardinality breaks)
        alpha too large -> penalty swamps the W' signal, recall collapses
    max_wdeg is reported so the break can be read against the actual bound."""
    params = params or scatter_only(N=100)
    if k is None:
        k = params.total_illicit

    rows = []
    for alpha in alphas:
        recs, degs = [], []
        for seed in seeds:
            _, Gp, W, ring = run_components(params, seed, epsilon)
            degs.append(W.sum(axis=1).max())
            labels = {v: Gp.nodes[v].get("label", 0) for v in Gp.nodes}
            recs.append(evaluate_one(Gp, W, labels, ring, k, float(alpha),
                                     num_reads, num_sweeps, seed))
        d = pd.DataFrame(recs)
        rows.append({
            "alpha": alpha,
            "max_wdeg": np.mean(degs),
            "cardinality_ok_rate": d["cardinality_ok"].mean(),
            "mean_size": d["size"].mean(),
            "recall_mean": d["recall"].mean(),
            "weight_ratio_mean": d["weight_ratio"].mean(),
        })
    return pd.DataFrame(rows).round(3)


def sweep_epsilon(params: GenParams | None = None, seeds=TUNING_SEEDS,
                  epsilons=(0.0, 0.02, 0.05, 0.1, 0.2, 0.4),
                  k: int | None = None, num_reads: int = 400,
                  num_sweeps: int = 3000) -> pd.DataFrame:
    """Vary the prune threshold. Too large -> genuine ring edges pruned, the ring
    stops being the densest set, recall falls."""
    params = params or scatter_only(N=100)
    if k is None:
        k = params.total_illicit

    rows = []
    for eps in epsilons:
        recs, edges = [], []
        for seed in seeds:
            _, Gp, W, ring = run_components(params, seed, eps)
            labels = {v: Gp.nodes[v].get("label", 0) for v in Gp.nodes}
            edges.append(Gp.number_of_edges())
            recs.append(evaluate_one(Gp, W, labels, ring, k, signal_alpha(W, k),
                                     num_reads, num_sweeps, seed))
        d = pd.DataFrame(recs)
        rows.append({
            "epsilon": eps,
            "mean_Gp_edges": np.mean(edges),
            "ring_opt_weight_mean": d["ring_opt_weight"].mean(),
            "recall_mean": d["recall"].mean(),
            "recall_std": d["recall"].std(),
            "precision_mean": d["precision"].mean(),
            "weight_ratio_mean": d["weight_ratio"].mean(),
        })
    return pd.DataFrame(rows).round(3)


def sweep_k(params: GenParams | None = None, seeds=TUNING_SEEDS,
            k_values=None, epsilon: float = 0.05, num_reads: int = 400,
            num_sweeps: int = 3000) -> pd.DataFrame:
    """Vary the shortlist budget k around the true ring size. recall peaks when k
    matches the ring; precision falls as k overshoots."""
    params = params or scatter_only(N=100)
    true_k = params.total_illicit
    if k_values is None:
        k_values = [true_k - 4, true_k - 2, true_k, true_k + 2, true_k + 4,
                    true_k + 8]

    rows = []
    for k in k_values:
        if k < 1:
            continue
        recs = []
        for seed in seeds:
            _, Gp, W, ring = run_components(params, seed, epsilon)
            labels = {v: Gp.nodes[v].get("label", 0) for v in Gp.nodes}
            recs.append(evaluate_one(Gp, W, labels, ring, k, signal_alpha(W, k),
                                     num_reads, num_sweeps, seed))
        d = pd.DataFrame(recs)
        rows.append({
            "k": k,
            "is_true_k": (k == true_k),
            "recall_mean": d["recall"].mean(),
            "precision_mean": d["precision"].mean(),
            "f1_mean": d["f1"].mean(),
            "cardinality_ok_rate": d["cardinality_ok"].mean(),
        })
    return pd.DataFrame(rows).round(3)


# ---------------------------------------------------------------------------
# 4. MULTI-PATTERN -- iterative deflation, per-pattern recall ---------------
# ---------------------------------------------------------------------------
def evaluate_multipattern(params: GenParams | None = None, seeds=TEST_SEEDS,
                          k: int = 8, deflate: int = 4, epsilon: float = 0.05,
                          num_reads: int = 250, num_sweeps: int = 2000,
                          weight_floor_frac: float = 0.05) -> pd.DataFrame:
    """Co-planted toy: deflate `deflate` dense blocks per seed, then report
    per-pattern recall averaged over seeds. The long cycle should sit near 0
    (low-density blind spot); the dense patterns near 1. weight_floor_frac sets
    the 'is this round real?' cutoff as a fraction of round 1's induced weight."""
    params = params or GenParams()              # full 4-pattern default toy

    per_pattern: dict = {}
    for seed in seeds:
        toy = generate(seed=seed, params=params)
        G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
        Gp = build_gprime(G, epsilon=epsilon, normalize=True)
        W = weight_matrix(Gp, params.N)
        rounds = extract_multiple(W, k=k, rounds=deflate, num_reads=num_reads,
                                  num_sweeps=num_sweeps, seed=seed)
        floor = weight_floor_frac * rounds[0]["induced_weight"] if rounds else 0.0
        rec = per_pattern_recovery(rounds, toy.accounts_by_pattern,
                                   weight_floor=floor)
        for kind, m in rec.items():
            per_pattern.setdefault(kind, []).append(m["recall"])

    rows = [{"pattern": kind, "recall_mean": float(np.mean(v)),
             "recall_std": float(np.std(v)), "n_seeds": len(v)}
            for kind, v in per_pattern.items()]
    order = {"mixing_pool": 0, "scatter_gather": 1, "smurf_fan": 2,
             "long_cycle": 3}
    rows.sort(key=lambda r: order.get(r["pattern"], 9))
    return pd.DataFrame(rows).round(3)


if __name__ == "__main__":
    df = evaluate(seeds=range(5))
    print(df.to_string(index=False))
    print()
    print(summarise(df).to_string())