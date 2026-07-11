"""Iterative deflation: recover several rings by peel-and-mask.

Solve for the densest k, record the block, mask it out, re-derive the penalty and
solve again on the remainder.

Functions
---------
extract_multiple(W, k, rounds, ...) -> list : run deflation with the SA selector;
    out: list of round dicts (S, induced_weight, ...).
deflate(select_fn, W_full, k, rounds) -> list : generic deflation for any selector.
assign_rounds_to_patterns(rounds_out, pattern_of) -> list : tag each round with its
    dominant planted typology.
qubo_selector / milp_selector / flowscope_selector(...) -> callable :
    selector closures (remaining, round) -> set, one per method.
"""

from __future__ import annotations
import numpy as np

from qubo import build_qubo, signal_alpha, selected
from solve import solve_qubo
from interpret import induced_weight


def extract_multiple(W: np.ndarray, k: int, rounds: int = 3,
                     alpha=None, num_reads: int = 300, num_sweeps: int = 2500,
                     seed: int = 0, min_round_weight: float = 0.0) -> list:
    """Peel `rounds` densest-k blocks from W. Returns a list of dicts, one per
    round: {'round', 'S' (original indices), 'induced_weight', 'alpha'}.

    alpha : None -> signal_alpha re-derived each round on the restricted matrix;
            a float -> fixed; a callable(W_sub, k) -> custom per-round rule.
    min_round_weight : stop early if a round's induced weight falls below this
            (a 'nothing dense left' guard; default 0 = run all rounds).
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    remaining = list(range(n))
    out = []

    for r in range(rounds):
        if len(remaining) < k:
            break
        idx = np.array(remaining)
        Wsub = W[np.ix_(idx, idx)]

        if alpha is None:
            a = signal_alpha(Wsub, k)
        elif callable(alpha):
            a = float(alpha(Wsub, k))
        else:
            a = float(alpha)

        bqm = build_qubo(Wsub, k, a)
        ss = solve_qubo(bqm, num_reads=num_reads, num_sweeps=num_sweeps,
                        seed=seed + r)
        sub_sel = selected(ss.first.sample)          # variables of the submatrix
        S = sorted(int(idx[i]) for i in sub_sel)     # back to original IDs

        # induced weight on the ORIGINAL matrix (over the selected original IDs)
        iw = float(sum(W[a_, c_] for a_ in S for c_ in S if a_ < c_))
        out.append({"round": r + 1, "S": S, "induced_weight": iw, "alpha": a})

        if iw < min_round_weight:
            break
        remaining = [v for v in remaining if v not in set(S)]

    return out


def assign_rounds_to_patterns(rounds_out: list, pattern_of: dict) -> list:
    """Tag each extracted round with the pattern it best matches (majority of its
    members) and the per-round recall of that pattern, for a readable summary."""
    tagged = []
    for rd in rounds_out:
        S = rd["S"]
        kinds = [pattern_of.get(a, "honest") for a in S]
        counts = {}
        for kk in kinds:
            counts[kk] = counts.get(kk, 0) + 1
        illicit_counts = {kk: c for kk, c in counts.items() if kk != "honest"}
        dominant = (max(illicit_counts, key=illicit_counts.get)
                    if illicit_counts else "honest/noise")
        tagged.append({**rd, "dominant_pattern": dominant,
                       "pattern_members_in_block": counts})
    return tagged


# ---------------------------------------------------------------------------
# GENERIC DEFLATION -- peel with any selector (QUBO / MILP / FlowScope) ------
# ---------------------------------------------------------------------------
def _induced(W, S):
    return float(sum(W[a, c] for a in S for c in S if a < c))


def deflate(select_fn, W_full: np.ndarray, k: int, rounds: int = 4,
            min_round_weight: float = 0.0) -> list:
    """Peel `rounds` blocks using any selector. select_fn(remaining, r) returns a
    list of ORIGINAL node indices (<=k of them). Induced weight is scored on the
    full W so every method is measured on the same G'. Returns the usual list of
    {'round','S','induced_weight'} dicts."""
    W_full = np.asarray(W_full, dtype=float)
    remaining = list(range(W_full.shape[0]))
    out = []
    for r in range(rounds):
        if len(remaining) < k:
            break
        S = sorted(int(i) for i in select_fn(remaining, r))
        iw = _induced(W_full, S)
        out.append({"round": r + 1, "S": S, "induced_weight": iw})
        if iw < min_round_weight:
            break
        remaining = [v for v in remaining if v not in set(S)]
    return out


def qubo_selector(W_full, k, num_reads=250, num_sweeps=2000, seed=0):
    """Selector that runs the SA-QUBO on the restricted matrix each round."""
    def sel(remaining, r):
        idx = np.array(remaining)
        Wsub = W_full[np.ix_(idx, idx)]
        a = signal_alpha(Wsub, k)
        ss = solve_qubo(build_qubo(Wsub, k, a), num_reads=num_reads,
                        num_sweeps=num_sweeps, seed=seed + r)
        return [int(idx[i]) for i in selected(ss.first.sample)]
    return sel


def milp_selector(W_full, k, time_limit=30.0):
    """Selector that solves the exact MILP densest-k on the restricted matrix."""
    from baselines import milp_densest_k

    def sel(remaining, r):
        idx = np.array(remaining)
        Wsub = W_full[np.ix_(idx, idx)]
        S_sub, _, _ = milp_densest_k(Wsub, k, time_limit)
        return [int(idx[i]) for i in S_sub]
    return sel


def flowscope_selector(G, k, imbalance_penalty=1.0):
    """Selector that runs FlowScope on the induced subgraph of remaining nodes,
    re-deriving the flow annotations each round (node IDs are preserved)."""
    from baselines import flowscope_topk
    from to_network import _annotate_flow

    def sel(remaining, r):
        subG = G.subgraph(remaining).copy()
        _annotate_flow(subG)
        S, _ = flowscope_topk(subG, k, imbalance_penalty)
        return [int(v) for v in S]
    return sel