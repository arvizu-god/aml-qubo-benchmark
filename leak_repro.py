"""Diagnostics for the the earlier preprocessing leak.

Quantifies how global-max normalization + epsilon-pruning behaves as an amount
filter: how many honest accounts survive in G', and whether a trivial top-k
weighted-degree selector already 'solves' the instance.

Functions
---------
survivor_counts(Gp, ring, N) -> dict : honest/illicit accounts surviving in G'.
trivial_selector(Gp, N, k) -> set : top-k weighted-degree pick (the trivial probe).
score(S, ring) -> (float,float) : recall and precision of a set vs the ring.
run_instance(toy, build_kw, solver) -> dict : one instance's leak diagnostics.
battery(seed, use_real_solver) -> list : leak/robust/decoy comparison rows.
"""
from __future__ import annotations
import numpy as np

from to_network import build_network
from graph import build_gprime, weight_matrix


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------
def survivor_counts(Gp, ring: set, N: int) -> dict:
    """How many honest / illicit accounts still have any incident edge in G'.
    Honest survivors -> 0 is the signature of the leak (preprocessing deleted
    every honest candidate, so the solver never has to discriminate)."""
    deg = dict(Gp.degree())
    surv = {v for v in Gp.nodes if deg.get(v, 0) > 0}
    return {
        "edges": Gp.number_of_edges(),
        "honest_surviving": len(surv - ring),
        "honest_total": N - len(ring),
        "illicit_surviving": len(surv & ring),
        "illicit_total": len(ring),
    }


def trivial_selector(Gp, N: int, k: int) -> set:
    """Top-k accounts by weighted degree — the dumbest density pick. If this
    matches the real solver, density (i.e. preprocessing + magnitude), not the
    solver, is driving recall."""
    wdeg = weight_matrix(Gp, N).sum(axis=1)
    return set(np.argsort(wdeg)[::-1][:k])


def score(S: set, ring: set) -> tuple[float, float]:
    S, ring = set(S), set(ring)
    hit = len(S & ring)
    rec = hit / len(ring) if ring else 0.0
    prec = hit / len(S) if S else 0.0
    return rec, prec


def run_instance(toy, build_kw: dict, solver=None) -> dict:
    """Build G', run the trivial selector (and optionally a real solver), and
    return survivor + recall diagnostics for one (toy, preprocessing) pair.

    `solver` is an optional callable (W, k) -> set(selected). Pass your SA-QUBO
    or ORBIT wrapper to confirm the real solver tracks the trivial one."""
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    N = toy.params.N
    ring = {a for a, l in toy.labels.items() if l == 1}
    decoy = {a for a, kk in toy.pattern_of.items() if kk == "legit_community"}
    k = len(ring)

    Gp = build_gprime(G, **build_kw)
    out = survivor_counts(Gp, ring, N)

    S_triv = trivial_selector(Gp, N, k)
    out["recall_trivial"], out["precision_trivial"] = score(S_triv, ring)
    out["decoy_chosen_trivial"] = len(S_triv & decoy)
    out["decoy_total"] = len(decoy)

    if solver is not None:
        W = weight_matrix(Gp, N)
        S_real = set(solver(W, k))
        out["recall_solver"], _ = score(S_real, ring)
        out["decoy_chosen_solver"] = len(S_real & decoy)
    return out


# --------------------------------------------------------------------------
# the leak-diagnostic battery
# --------------------------------------------------------------------------
def sa_solver(W, k):
    """Real the earlier SA-QUBO selector, for the validation column."""
    from qubo import build_qubo, degree_alpha, selected
    from solve import solve_qubo
    bqm = build_qubo(W, k, degree_alpha(W))
    ss = solve_qubo(bqm, num_reads=200, num_sweeps=1000, seed=0)
    return selected(ss.first.sample)


def battery(seed: int = 0, use_real_solver: bool = False):
    """Reproduce all three diagnostics and return rows for a results table."""
    from data_generator import (GenParams, ScatterGather, MixingPool,
                                 SmurfFan, LongCycle, LegitCommunity, generate)
    leaky = dict(normalize=True, norm="global_max", epsilon=0.05)
    robust = dict(normalize=True, norm="robust", epsilon=0.05)
    solver = sa_solver if use_real_solver else None
    rows = []

    base = [ScatterGather(), MixingPool(), SmurfFan(), LongCycle()]
    toy = generate(seed=seed, params=GenParams(N=100, patterns=base))
    rows.append(("leak proper", "global-max", run_instance(toy, leaky, solver)))
    rows.append(("  -> fix", "robust", run_instance(toy, robust, solver)))

    toy_olap = generate(seed=seed, params=GenParams(
        N=100, honest_amount=(50., 300.), patterns=base))
    rows.append(("stress (amount overlap)", "global-max",
                 run_instance(toy_olap, leaky, solver)))

    decoy = [ScatterGather(), SmurfFan(), LongCycle(),
             LegitCommunity(n_accounts=8, amount=(300., 600.))]
    toy_d = generate(seed=seed, params=GenParams(N=100, patterns=decoy))
    rows.append(("objective confound (decoy)", "global-max",
                 run_instance(toy_d, leaky, solver)))
    rows.append(("  -> robust norm only", "robust",
                 run_instance(toy_d, robust, solver)))
    return rows


if __name__ == "__main__":
    for name, prep, d in battery(seed=0, use_real_solver=False):
        print(f"{name:28s} [{prep:10s}]  honest {d['honest_surviving']:>2}/{d['honest_total']:<2}"
              f"  recall(trivial)={d['recall_trivial']:.2f}"
              + (f"  decoy {d['decoy_chosen_trivial']}/{d['decoy_total']}"
                 if d['decoy_total'] else ""))