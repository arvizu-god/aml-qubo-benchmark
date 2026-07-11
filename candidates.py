"""Flow-aware seed-and-expand decomposition into solver-sized subgraphs.

Grows each candidate around a high weighted-degree seed, absorbing the heaviest-flow
neighbour, then peels accepted blocks out of the pool so subsequent seeds grow the
next densest block. Keeps each subproblem inside the solver's feasible size regime.

Functions / classes
-------------------
Candidate : a candidate subgraph (nodes, induced weight); `.size()`, `.submatrix(W)`.
weighted_degree(W) -> np.ndarray : per-node weighted degree.
expand_from_seed(W, seed, max_size, ...) -> Candidate : grow one candidate.
seed_and_expand(W, expand_size, max_candidates, ...) -> list[Candidate] :
    decompose the whole graph. in: anomaly matrix W~; out: candidates (densest first).
coverage(candidates, accounts) -> dict : best-single and union coverage of an account
    set by the decomposition.
decomposition_validity(candidates, accounts_by_pattern, ...) -> dict : per-typology
    coverage.
candidate_recall(candidates, ring) -> dict : coverage of the full illicit set.
validity_over_seeds(seeds, ...) -> (pd.DataFrame, pd.DataFrame) : per-typology coverage
    averaged over seeds (summary + per-seed).
plot_decomposition_validity(summary, path) -> None : decomposition-validity figure.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 0. CANDIDATE TYPE ----------------------------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    nodes: list                  # ORIGINAL account ids in the candidate subgraph
    seed: int                    # the high-degree node it grew from
    induced_weight: float        # induced anomaly weight inside the subgraph
    info: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.nodes)

    def submatrix(self, W: np.ndarray):
        """(idx, W_sub) for this candidate: the row/col index array into the full
        matrix and the induced sub-weight-matrix the per-candidate QUBO consumes."""
        idx = np.asarray(sorted(self.nodes))
        return idx, np.asarray(W, dtype=float)[np.ix_(idx, idx)]


def weighted_degree(W: np.ndarray) -> np.ndarray:
    """Positive incident weight per node. Negative entries (the residual ablation)
    never make a node a stronger laundering seed, so they are floored at 0 -- the
    same signed-safe convention qubo.signal_alpha uses."""
    return np.maximum(np.asarray(W, dtype=float), 0.0).sum(axis=1)


def _induced(W: np.ndarray, nodes) -> float:
    nodes = list(nodes)
    if len(nodes) < 2:
        return 0.0
    return float(W[np.ix_(nodes, nodes)].sum() / 2.0)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


# ---------------------------------------------------------------------------
# 1. SEED-AND-EXPAND ---------------------------------------------------------
# ---------------------------------------------------------------------------
def expand_from_seed(W: np.ndarray, seed: int, max_size: int,
                     available: np.ndarray | None = None,
                     density_floor_frac: float = 0.35, min_size: int = 3) -> list:
    """Grow a candidate around `seed` by repeatedly absorbing the AVAILABLE
    non-member node with the largest flow (W~) into the current set. Expansion
    STOPS at the block's density boundary -- when absorbing the best remaining node
    would drop the set's mean pairwise weight below `density_floor_frac` of the
    densest the set has been -- or at `max_size` (the ORBIT cardinality ceiling),
    whichever comes first.

    WHY DENSITY, NOT RAW GAIN. A node's flow INTO the set grows monotonically as
    the set grows (more members to connect to), so a raw-gain drop never signals a
    boundary. The discriminating quantity is the set's mean pairwise weight
    rho = induced / C(|S|,2): a laundering block keeps rho high (its members are
    mutually heavy), and the first honest/cross-block node, weakly tied to the set,
    pulls rho down -- that relative drop is the boundary. induced is maintained
    incrementally (each addition's flow into the set IS the new induced weight), so
    the whole expansion stays O(max_size * N).

    `available` (bool mask) restricts absorbable nodes -- how peel-and-remove keeps
    a candidate to nodes not already claimed by an earlier block. On the entangled
    instances here the size cap usually binds before the density stop; the stop
    earns its keep on cleaner, better-separated graphs."""
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    if available is None:
        available = np.ones(n, dtype=bool)
    in_set = np.zeros(n, dtype=bool)
    in_set[seed] = True
    members = [seed]
    gain = np.maximum(W[seed], 0.0).copy()
    induced = 0.0
    peak_density = 0.0
    while len(members) < max_size:
        cand_gain = np.where(in_set | ~available, -np.inf, gain)
        v = int(np.argmax(cand_gain))
        g = cand_gain[v]
        if g <= 0.0:                                # nothing available with flow
            break
        new_size = len(members) + 1
        new_density = (induced + g) / (new_size * (new_size - 1) / 2.0)
        peak_density = max(peak_density, new_density)
        if len(members) >= min_size and new_density < density_floor_frac * peak_density:
            break                                   # density boundary
        members.append(v)
        in_set[v] = True
        gain += np.maximum(W[v], 0.0)
        induced += g
    return sorted(members)


def seed_and_expand(W: np.ndarray, expand_size: int = 25,
                    max_candidates: int = 12, max_seeds: int | None = None,
                    min_seed_degree_frac: float = 0.05,
                    jaccard_dedup: float = 0.6,
                    min_induced_frac: float = 0.0,
                    density_floor_frac: float = 0.35,
                    peel: bool = True) -> list:
    """Flow-aware decomposition of the whole graph into candidate subgraphs.

    W              : the anomaly weight matrix W~ (the honest objective).
    expand_size    : MAX node budget per candidate -- the ORBIT cardinality ceiling
                     (: ORBIT holds |S|=k cleanly at N<=~30; default 28 keeps
                     each subproblem inside that feasible regime). Expansion may
                     stop earlier at a block's own density boundary.
    max_candidates : how many candidates to emit (the analyst alert depth).
    max_seeds      : top-degree nodes to consider as seeds (default: all above floor).
    min_seed_degree_frac : do not seed inside pure honest noise (degree below this
                     fraction of the max).
    jaccard_dedup  : overlap above this Jaccard collapses two candidates (backstop).
    min_induced_frac : drop candidates below this fraction of the densest one's weight.
    density_floor_frac : block-boundary sensitivity (see expand_from_seed).
    peel           : True -> PEEL-AND-REMOVE. After a candidate is accepted, its
                     members are removed from the available pool, so the next seed
                     grows the next densest block in what REMAINS. This is the key
                     to producing several DISTINCT ORBIT-sized subproblems instead
                     of one oversized blob: the whole illicit region is one dense
                     W~ component (blocks are bridged by camouflage and shared
                     intermediaries), so without removal a single expansion absorbs
                     every block at once and overflows ORBIT's size ceiling. Peeling
                     carves that component into solver-sized pieces. (peel=False
                     falls back to overlap-allowed seeding for diagnostics.)

    Returns a list of `Candidate` ordered by induced anomaly weight (densest first).
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    expand_size = min(expand_size, n)
    deg = weighted_degree(W)
    dmax = deg.max() or 1.0
    floor = min_seed_degree_frac * dmax

    order = [int(s) for s in np.argsort(deg)[::-1] if deg[s] >= floor]
    if max_seeds is not None:
        order = order[:max_seeds]

    available = np.ones(n, dtype=bool)
    accepted: list[Candidate] = []
    for s in order:
        if not available[s]:                       # already claimed by a block
            continue
        members = expand_from_seed(W, s, expand_size,
                                   available=available if peel else None,
                                   density_floor_frac=density_floor_frac)
        if len(members) < 2:
            available[s] = False
            continue
        iw = _induced(W, members)
        dup_idx = next((i for i, c in enumerate(accepted)
                        if jaccard(members, c.nodes) >= jaccard_dedup), None)
        if dup_idx is not None:
            if iw > accepted[dup_idx].induced_weight:
                accepted[dup_idx] = Candidate(members, s, iw, info={"replaced": True})
        else:
            accepted.append(Candidate(members, s, iw))
        if peel:
            available[members] = False             # remove the block from the pool

    accepted.sort(key=lambda c: c.induced_weight, reverse=True)
    if accepted and min_induced_frac > 0:
        thr = min_induced_frac * accepted[0].induced_weight
        accepted = [c for c in accepted if c.induced_weight >= thr]
    return accepted[:max_candidates]


# ---------------------------------------------------------------------------
# 2. DECOMPOSITION VALIDITY (the first-class result) -------------------------
# ---------------------------------------------------------------------------
def coverage(candidates: list, accounts) -> dict:
    """Coverage of one account set by the candidate decomposition.
      best_candidate : max over candidates of |cand & accounts| / |accounts|
                       -- can ONE subproblem hold the whole block (so the solver,
                       which works inside a single candidate, can recover it)?
      union          : |(U cand) & accounts| / |accounts|
                       -- is the block preserved ANYWHERE in the decomposition?
      best_idx       : which candidate best covers the block.
    """
    accts = set(accounts)
    if not accts:
        return {"best_candidate": float("nan"), "union": float("nan"),
                "best_idx": -1}
    best, best_idx = 0.0, -1
    covered_union = set()
    for i, c in enumerate(candidates):
        inter = len(accts & set(c.nodes))
        covered_union |= (accts & set(c.nodes))
        frac = inter / len(accts)
        if frac > best:
            best, best_idx = frac, i
    return {"best_candidate": best, "union": len(covered_union) / len(accts),
            "best_idx": best_idx}


def decomposition_validity(candidates: list, accounts_by_pattern: dict,
                           illicit_only: bool = True) -> pd.DataFrame:
    """Per-pattern preservation of the planted blocks by ONE decomposition.

    illicit_only drops the honest background and (when present) the legit decoy,
    leaving the typologies whose recall actually matters. Returns one row per
    pattern with best-candidate and union coverage."""
    skip = {"honest"}
    if illicit_only:
        skip |= {"legit_community"}
    rows = []
    for kind, accts in accounts_by_pattern.items():
        if kind in skip:
            continue
        cov = coverage(candidates, accts)
        rows.append({"pattern": kind, "size": len(accts),
                     "best_candidate_recall": cov["best_candidate"],
                     "union_recall": cov["union"],
                     "best_candidate_idx": cov["best_idx"]})
    order = {"mixing_pool": 0, "scatter_gather": 1, "smurf_fan": 2,
             "long_cycle": 3}
    rows.sort(key=lambda r: order.get(r["pattern"], 9))
    return pd.DataFrame(rows)


def candidate_recall(candidates: list, ring) -> dict:
    """Coverage of the FULL illicit set (all rings together) -- the headline
    single number: does the decomposition keep the launderers inside the
    candidate subproblems the solver will search?"""
    return coverage(candidates, ring)


# ---------------------------------------------------------------------------
# 3. MULTI-SEED VALIDITY (statistical, the report number) -------------------
# ---------------------------------------------------------------------------
def validity_over_seeds(seeds, amount_ratio: float = 4.0,
                        background_density: float = 0.10, n_decoys: int = 1,
                        include_cycle: bool = True, expand_size: int = 25,
                        max_candidates: int = 12, objective: str = "anomaly",
                        p: float = 2.0) -> tuple:
    """Build a hard instance per seed (cycle ON so the blind spot shows), decompose
    it, and average per-pattern coverage over seeds. Returns (summary_df,
    per_seed_df). summary_df is what the decomposition-validity figure plots."""
    from data_generator import generate, hard_benchmark
    from to_network import build_network
    from graph import build_gprime, weight_matrix
    from anomaly import build_anomaly_matrix

    per_seed = []
    for s in seeds:
        params = hard_benchmark(amount_ratio=amount_ratio,
                                background_density=background_density,
                                n_decoys=n_decoys, include_cycle=include_cycle,
                                seed=s)
        toy = generate(seed=s, params=params)
        G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
        Gp = build_gprime(G, epsilon=0.05, normalize=True, norm="robust")
        N = toy.params.N
        if objective == "raw":
            W = weight_matrix(Gp, N)
        else:
            W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
        cands = seed_and_expand(W, expand_size=expand_size,
                                max_candidates=max_candidates)
        dv = decomposition_validity(cands, toy.accounts_by_pattern,
                                    illicit_only=True)
        dv["seed"] = s
        dv["n_candidates"] = len(cands)
        dv["mean_candidate_size"] = float(np.mean([c.size for c in cands])) if cands else 0.0
        ring = {a for a, l in toy.labels.items() if l == 1}
        cr = candidate_recall(cands, ring)
        dv["overall_best"] = cr["best_candidate"]
        dv["overall_union"] = cr["union"]
        per_seed.append(dv)

    per_seed_df = pd.concat(per_seed, ignore_index=True)
    summary = (per_seed_df.groupby("pattern", as_index=False)
               .agg(size=("size", "first"),
                    best_candidate_recall=("best_candidate_recall", "mean"),
                    best_candidate_recall_std=("best_candidate_recall", "std"),
                    union_recall=("union_recall", "mean"),
                    union_recall_std=("union_recall", "std"),
                    n_seeds=("seed", "nunique")))
    order = {"mixing_pool": 0, "scatter_gather": 1, "smurf_fan": 2,
             "long_cycle": 3}
    summary["__o"] = summary["pattern"].map(lambda k: order.get(k, 9))
    summary = summary.sort_values("__o").drop(columns="__o").reset_index(drop=True)
    return summary.round(3), per_seed_df


# ---------------------------------------------------------------------------
# 4. FIGURE -- the decomposition-validity result ----------------------------
# ---------------------------------------------------------------------------
_KIND_LABEL = {"mixing_pool": "mixing pool\n(clique)",
               "scatter_gather": "scatter-gather\n(layered fan)",
               "smurf_fan": "smurf fan\n(aggregation star)",
               "long_cycle": "long cycle\n(sparse)"}


def plot_decomposition_validity(summary: pd.DataFrame, path: str | None = None,
                                title_extra: str = ""):
    """Grouped bars per typology: best-candidate coverage (can one subproblem hold
    the whole block?) vs union coverage (is it preserved anywhere?), with std-dev
    whiskers over seeds. The dense typologies sit near 1.0 -- decomposition keeps
    them intact so ORBIT can recover them inside a small subproblem; the long
    cycle sits low -- the same density blind spot, now visible at the decomposition
    stage."""
    import matplotlib.pyplot as plt

    df = summary.copy()
    labels = [_KIND_LABEL.get(k, k) for k in df["pattern"]]
    x = np.arange(len(df))
    w = 0.38

    fig, ax = plt.subplots(figsize=(1.7 * len(df) + 3, 4.6))
    b1 = ax.bar(x - w / 2, df["best_candidate_recall"], w,
                yerr=df.get("best_candidate_recall_std"), capsize=3,
                color="#2ca02c", label="best single candidate")
    b2 = ax.bar(x + w / 2, df["union_recall"], w,
                yerr=df.get("union_recall_std"), capsize=3,
                color="#1f77b4", alpha=0.8, label="union of candidates")
    ax.axhline(1.0, ls="--", c="#888888", lw=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("fraction of planted block preserved")
    ax.set_ylim(0, 1.08)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015,
                        f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ttl = ("Decomposition validity: seed-and-expand preserves the dense rings "
           "inside one ORBIT-sized subproblem")
    if title_extra:
        ttl += f"\n{title_extra}"
    ax.set_title(ttl, fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from seeds import TEST_SEEDS
    summary, per_seed = validity_over_seeds(list(TEST_SEEDS)[:5],
                                            expand_size=40, max_candidates=12)
    print("== decomposition validity (5 seeds) ==")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string(index=False))
    print(f"\nmean overall best-candidate recall (all illicit): "
          f"{per_seed['overall_best'].mean():.3f}")
    print(f"mean overall union recall (all illicit):          "
          f"{per_seed['overall_union'].mean():.3f}")
    print(f"mean #candidates / instance: {per_seed['n_candidates'].mean():.1f}, "
          f"mean candidate size: {per_seed['mean_candidate_size'].mean():.1f}")
    plot_decomposition_validity(summary, "fig_decomposition_validity.png")
    print("wrote fig_decomposition_validity.png")
