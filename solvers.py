"""Unified solver interface over one densest-k QUBO objective.

All methods optimise the same matrix and return a common SolveResult, so any
difference is the solver, not the encoding.

Functions / classes
-------------------
SolveResult : (method, S, objective, k, feasible, wall_time_s, energy, samples,
    occurrences, info).
topk_degree(W, k) / greedy_densest_k(W, k) / local_search_densest_k(W, k, ...) :
    classical heuristics -> SolveResult.
sa_solve(W, k, alpha, num_reads, num_sweeps, seed, beta_range) -> SolveResult :
    classical simulated annealing on the QUBO.
sa_multistart(W, k, n_starts, num_reads, num_sweeps, seed, ...) -> SolveResult :
    best-of-n independent SA restarts; the compute-matched classical strongman for
    the ORBIT comparison (pools samples across starts for confidence/TTS).
matched_starts(num_reads, orbit_replicas, orbit_full_sweeps) -> int : n_starts that
    matches ORBIT's candidate-state count.
milp_solve(W, k, time_limit, gap_tol, backend) -> SolveResult : densest-k MILP
    with a certified optimum (exact.milp_densest_k_certified; HiGHS mip_gap, never
    a status string, never the wall clock).
flowscope_solve(W, k, G, ...) -> SolveResult : FlowScope-inspired flow detector.
orbit_solve(W, k, alpha, full_sweeps, beta_scale, n_replicas, seed) -> SolveResult :
    ORBIT p-bit annealer on the same QUBO matrix; returns the full sample matrix for
    inclusion-frequency confidence. Beta is auto-scaled to the QUBO energy gaps.
solve(method, W, k, G, **kw) -> SolveResult : dispatcher by method name.
compare_all(W, k, ring, G, decoy, methods, strict, ...) -> (pd.DataFrame, dict) : run
    several methods on one instance; out: tidy metrics frame + raw results. Calls
    exact.assert_dominance: a proved optimum that is beaten is a fatal inconsistency.
induced(W, S) / weighted_degree(W) / jaccard(A, B) : helpers.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import sys
import time
import warnings

import numpy as np

from exact import assert_dominance


# ---------------------------------------------------------------------------
# 0. RESULT TYPE + shared objective -----------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class SolveResult:
    method: str
    S: list                       # selected accounts (sorted)
    objective: float              # induced weight on W = sum_{i<j in S} W_ij
    k: int
    feasible: bool                # |S| == k
    wall_time_s: float
    energy: float | None = None   # QUBO energy (SA/ORBIT), else None
    samples: np.ndarray | None = None     # (n_samples, N) 0/1 matrix if available
    occurrences: np.ndarray | None = None  # weight per sample row (SA aggregates)
    info: dict = field(default_factory=dict)


def induced(W: np.ndarray, S) -> float:
    """Induced weight inside S: sum of W over unordered pairs of selected nodes."""
    S = list(S)
    if not S:
        return 0.0
    return float(W[np.ix_(S, S)].sum() / 2.0)


def weighted_degree(W: np.ndarray) -> np.ndarray:
    return np.asarray(W, dtype=float).sum(axis=1)


# ---------------------------------------------------------------------------
# 1. TRIVIAL BASELINE -- top-k weighted degree ------------------------------
# ---------------------------------------------------------------------------
def topk_degree(W: np.ndarray, k: int) -> SolveResult:
    """Pick the k highest weighted-degree accounts. The dumbest density pick;
    a named baseline because matching it means the solver earned nothing."""
    t0 = time.perf_counter()
    W = np.asarray(W, dtype=float)
    S = sorted(int(i) for i in np.argsort(weighted_degree(W))[::-1][:k])
    return SolveResult("topk_degree", S, induced(W, S), k, len(S) == k,
                       time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# 2. GREEDY DENSEST-K -- grow by marginal induced weight --------------------
# ---------------------------------------------------------------------------
def greedy_densest_k(W: np.ndarray, k: int) -> SolveResult:
    """Seed with the highest weighted-degree node, then repeatedly add the node
    whose marginal induced weight (sum of W to the current set) is largest, until
    |S| = k. Marginal gains are maintained incrementally, so this is O(kN).

    Signed-safe: if every remaining marginal gain is negative (a balanced anomaly
    matrix), the least-bad node is still added to honour the cardinality budget --
    the QUBO/MILP face the same constraint, keeping the comparison fair."""
    t0 = time.perf_counter()
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    k = min(k, n)
    deg = weighted_degree(W)
    first = int(np.argmax(deg))
    S = [first]
    in_S = np.zeros(n, dtype=bool); in_S[first] = True
    gain = W[first].copy()            # marginal gain of adding each node to S
    while len(S) < k:
        gain_masked = np.where(in_S, -np.inf, gain)
        v = int(np.argmax(gain_masked))
        S.append(v); in_S[v] = True
        gain += W[v]                  # adding v raises every other node's gain
    S = sorted(S)
    return SolveResult("greedy", S, induced(W, S), k, len(S) == k,
                       time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# 3. LOCAL-SEARCH DENSEST-K -- 1-swap hill climbing + restarts --------------
# ---------------------------------------------------------------------------
def _local_optimize(W: np.ndarray, S0: list, max_iter: int = 100) -> tuple:
    """1-swap hill climb from S0. Each step performs the single best (drop u in S,
    add v not in S) swap that increases induced weight; stops at a local optimum.

    The induced-weight change of swapping u<->v is
        delta = (gain_v - gain_u) - W[u, v]
    where gain_x = sum_{s in S} W[x, s]. Maintaining the gain vector makes each
    sweep O(|S| * (N-|S|))."""
    n = W.shape[0]
    S = list(S0)
    in_S = np.zeros(n, dtype=bool); in_S[S] = True
    gain = W[:, S].sum(axis=1)        # gain_x = sum_{s in S} W[x, s], for all x
    for _ in range(max_iter):
        ins = np.where(in_S)[0]
        outs = np.where(~in_S)[0]
        # delta[u, v] = (gain[v] - gain[u]) - W[u, v]  for u in S, v not in S
        delta = (gain[outs][None, :] - gain[ins][:, None]) - W[np.ix_(ins, outs)]
        iu, iv = np.unravel_index(int(np.argmax(delta)), delta.shape)
        best = delta[iu, iv]
        if best <= 1e-12:
            break                     # local optimum
        u, v = int(ins[iu]), int(outs[iv])
        in_S[u] = False; in_S[v] = True
        gain += W[v] - W[u]           # update gains for the swap
    return sorted(int(i) for i in np.where(in_S)[0]), induced(W, list(np.where(in_S)[0]))


def local_search_densest_k(W: np.ndarray, k: int, restarts: int = 5,
                           seed: int = 0, max_iter: int = 100) -> SolveResult:
    """Greedy seed + (restarts-1) random seeds, each hill-climbed to a 1-swap
    local optimum; return the best. The strongest classical heuristic in the
    suite -- the bar ORBIT has to clear on the harder instances."""
    t0 = time.perf_counter()
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    k = min(k, n)
    rng = np.random.default_rng(seed)

    seeds = [greedy_densest_k(W, k).S]
    for _ in range(max(0, restarts - 1)):
        seeds.append(sorted(int(i) for i in rng.choice(n, size=k, replace=False)))

    best_S, best_obj = None, -np.inf
    for S0 in seeds:
        S, obj = _local_optimize(W, S0, max_iter=max_iter)
        if obj > best_obj:
            best_S, best_obj = S, obj
    return SolveResult("local_search", best_S, best_obj, k, len(best_S) == k,
                       time.perf_counter() - t0, info={"restarts": restarts})


# ---------------------------------------------------------------------------
# 4. ADAPTERS for existing solvers ------------------------------------------
# ---------------------------------------------------------------------------
def _alpha_for(W: np.ndarray, k: int, alpha):
    from qubo import signal_alpha
    if alpha is None:
        return signal_alpha(W, k)
    if callable(alpha):
        return float(alpha(W, k))
    return float(alpha)


def sa_solve(W: np.ndarray, k: int, alpha=None, num_reads: int = 300,
             num_sweeps: int = 2500, seed: int = 0,
             beta_range: list | tuple | None = None) -> SolveResult:
    """SimulatedAnnealingSampler on the densest-k QUBO. Carries the aggregated
    sample matrix (reindexed to account order) + occurrences for the 
    inclusion-frequency analysis.

    beta_range : optional [beta_start, beta_end]; the SA analogue of ORBIT's
                 schedule, so calibration sweeps the same knob on both."""
    from qubo import build_qubo, selected
    from solve import solve_qubo
    W = np.asarray(W, dtype=float)
    a = _alpha_for(W, k, alpha)
    ss = solve_qubo(build_qubo(W, k, a), num_reads=num_reads,
                    num_sweeps=num_sweeps, seed=seed, beta_range=beta_range)
    S = selected(ss.first.sample)
    order = list(ss.variables)
    inv = np.argsort(order)                     # map record columns -> account id
    samples = ss.record.sample[:, inv].astype(np.int8)
    occ = ss.record.num_occurrences.astype(int)
    return SolveResult("sa", sorted(S), induced(W, S), k, len(S) == k,
                       ss.info.get("wall_time_s"), energy=float(ss.first.energy),
                       samples=samples, occurrences=occ,
                       info={"alpha": a, "num_reads": num_reads,
                             "beta_range": list(beta_range) if beta_range else None})


# ---------------------------------------------------------------------------
# 3b. MULTI-START SA -- best-of-n independent restarts (ORBIT-matched) -------
# ---------------------------------------------------------------------------
def matched_starts(num_reads: int, orbit_replicas: int = 8,
                   orbit_full_sweeps: int = 2000) -> int:
    """Number of SA restarts giving the classical solver the SAME number of
    candidate configurations an ORBIT run draws. ORBIT returns
    n_replicas*full_sweeps sample rows; SA returns num_reads rows per start, so
    matching the candidate-state count gives
        n_starts = ceil(orbit_replicas*orbit_full_sweeps / num_reads).
    This is the fair basis for a best-of comparison: both methods get to inspect
    the same number of configurations. Use it to set n_starts in Variant A so the
    sa_multistart column is honestly compute-matched to ORBIT; the default
    n_starts elsewhere is a plain, ORBIT-independent budget."""
    import math
    return max(1, math.ceil(orbit_replicas * orbit_full_sweeps / max(1, num_reads)))


def sa_multistart(W: np.ndarray, k: int, n_starts: int = 8,
                  num_reads: int = 300, num_sweeps: int = 2500, seed: int = 0,
                  beta_range: list | tuple | None = None, alpha=None) -> SolveResult:
    """Best-of-`n_starts` independent SA restarts on the densest-k QUBO.

    Each start is a full sa_solve with its own seed (seed, seed+1, ...,
    seed+n_starts-1). The returned selection is the FEASIBLE (|S|=k) start with the
    largest induced weight, ties broken toward lower QUBO energy; if no start is
    feasible, the highest-induced-weight start is returned with feasible=False.
    Samples from all starts are pooled onto the result so inclusion-frequency
    confidence and TTS use the full matched budget rather than a single start.

    This is the compute-matched classical strongman for the ORBIT comparison.
    Plain `sa` reports typical single-run quality (the median over repeats);
    `sa_multistart` reports the BEST result reachable at a fixed budget. Set
    n_starts via matched_starts(num_reads, n_replicas, full_sweeps) so the budget
    equals ORBIT's candidate-state count; the default n_starts=8 is a sensible
    ORBIT-independent value for the classical-only (Variant B) table."""
    t0 = time.perf_counter()
    W = np.asarray(W, dtype=float)
    n_starts = max(1, int(n_starts))

    runs = []
    for i in range(n_starts):
        try:
            r = sa_solve(W, k, alpha=alpha, num_reads=num_reads,
                         num_sweeps=num_sweeps, seed=seed + i,
                         beta_range=beta_range)
        except Exception as e:                 # keep the restart loop robust
            r = SolveResult("sa", [], float("nan"), k, False, float("nan"),
                            info={"error": str(e)})
        runs.append(r)

    # best-of: prefer feasible starts; rank by induced weight, tie-break low energy
    feasible = [r for r in runs if r.feasible and np.isfinite(r.objective)]
    pool = feasible if feasible else [r for r in runs if np.isfinite(r.objective)]
    if not pool:                               # every start errored
        return SolveResult("sa_multistart", [], float("nan"), k, False,
                           time.perf_counter() - t0,
                           info={"error": "all starts failed", "n_starts": n_starts})

    def _rank(r):
        e = r.energy if r.energy is not None and np.isfinite(r.energy) else np.inf
        return (r.objective, -e)
    best = max(pool, key=_rank)

    # pool samples + occurrences across every start that produced them
    smats, occs = [], []
    for r in runs:
        if r.samples is not None:
            smats.append(np.asarray(r.samples))
            o = (r.occurrences if r.occurrences is not None
                 else np.ones(len(r.samples), dtype=int))
            occs.append(np.asarray(o))
    samples = np.vstack(smats) if smats else None
    occ = np.concatenate(occs) if smats else None

    wall = time.perf_counter() - t0
    start_objs = [float(r.objective) for r in runs]
    return SolveResult(
        "sa_multistart", best.S, best.objective, k, len(best.S) == k, wall,
        energy=best.energy, samples=samples, occurrences=occ,
        info={"n_starts": n_starts, "num_reads": num_reads,
              "total_candidates": n_starts * num_reads,
              "n_feasible_starts": len(feasible),
              "start_objectives": start_objs,
              "alpha": best.info.get("alpha")})


def milp_solve(W: np.ndarray, k: int, time_limit: float = 60.0,
               gap_tol: float = 0.0, backend: str = "auto") -> SolveResult:
    """Densest-k MILP with a REAL optimality certificate (exact.milp_densest_k_certified).

    info['optimal'] is True if and only if the backend reported a relative MIP gap
    <= gap_tol. It is NEVER inferred from PuLP's status string and NEVER from the
    wall clock. The wall-clock heuristic this replaces
    (baselines.milp_densest_k) credited optimality on a timed-out CBC incumbent:
    at N=100, k=30 it returned proved_optimal=True with induced weight 41.97 while
    local_search reached 54.21 on the same instance. Every optimality gap computed
    against such a target is void.

    Requires highspy for a certificate; with the CBC fallback no gap is reportable
    and info['optimal'] is always False. That is the honest outcome, not a bug.
    """
    from exact import milp_densest_k_certified
    W = np.asarray(W, dtype=float)
    S, obj, info = milp_densest_k_certified(W, k, time_limit=time_limit,
                                            gap_tol=gap_tol, backend=backend)
    return SolveResult("milp", sorted(S), induced(W, S), k, len(S) == k,
                       info["wall_time_s"], info={
                           "status": info["status"],
                           "optimal": bool(info["proved_optimal"]),
                           "mip_gap": info["mip_gap"],
                           "gap_available": info["gap_available"],
                           "backend": info["backend"],
                           "hit_time_limit": info["hit_time_limit"]})


def flowscope_solve(W: np.ndarray, k: int, G=None,
                    imbalance_penalty: float = 1.0) -> SolveResult:
    """FlowScope-inspired detector. Needs the directed graph G (flow annotations);
    scored on W like everyone else so the objective column stays comparable."""
    if G is None:
        raise ValueError("flowscope requires the directed graph G (pass G=...)")
    from baselines import flowscope_topk
    W = np.asarray(W, dtype=float)
    S, info = flowscope_topk(G, k, imbalance_penalty)
    return SolveResult("flowscope", sorted(S), induced(W, S), k, len(S) == k,
                       info["wall_time_s"], info={"note": "FlowScope-inspired"})


def orbit_solve(W: np.ndarray, k: int, alpha=None, full_sweeps: int = 2000,
                beta_start: float | None = None, beta_end: float | None = None,
                beta_scale: float = 1.0, beta_step_interval: int = 5,
                n_replicas: int = 8, n_processes: int = 2, seed: int = 0) -> SolveResult:
    """ORBIT p-bit annealer on the SAME QUBO matrix (qubo.qubo_matrix), so it
    optimises an identical objective to the SA path. Returns the full
    (n_replicas*full_sweeps, N) sample matrix for inclusion-frequency confidence.

    BETA IS AUTO-SCALED TO THE QUBO (the finding). When beta_start/beta_end
    are not given, they are derived from the QUBO's energy gaps via
    qubo.auto_beta_range (the same heuristic dwave SA uses), and the cold end is
    multiplied by `beta_scale`. A FIXED schedule does NOT transfer across N -- at
    N=100 the gaps are ~hundreds, so beta_end must be ~0.5, while at N=20 it is
    larger; auto-scaling handles this. Pass explicit beta_start/beta_end only to
    override (e.g. the tiny unit-test QUBOs).

    HONEST LIMITATION (reported): single-flip p-bit annealing satisfies the hard
    all-to-all cardinality |S|=k cleanly at small N/k but lands OVER budget as k
    grows (it holds k at N<=~30, k=13; at N=100, k=30 it sits ~40% over). This is
    a real weakness vs dwave SA's tuned geometric schedule and the motivation for
    the hybrid decomposition that keeps ORBIT subproblems small.

    REPRODUCIBILITY (honest): `seed` is forwarded to ORBIT's simulator RNG only
    when the installed build exposes a seed argument; whether that happened is
    recorded in info['seed_forwarded']. Even when forwarded, multi-replica /
    multi-process annealing is not guaranteed bit-identical, so every downstream
    claim is made over the full (n_replicas*full_sweeps, N) sample distribution
    rather than relying on single-run determinism. If the build exposes no seed,
    info['seed_forwarded'] is False and repeated runs are stochastic -- the
    interface accepts `seed` for parity with the other solvers, not as a promise
    of an identical sample array.

    Import-guarded: if ORBIT is unavailable, a clear error tells the caller to run
    rather than silently substituting another solver."""
    try:
        from orbit.problems import QuboProblem
        from orbit.solvers import LocalSolver
        from orbit.models import SolverParams, AdvancedSolverParams
    except ImportError as e:
        raise RuntimeError(
            "ORBIT is not importable. Install the ORBIT package "
            "and re-run; the interface and the "
            "shared qubo.qubo_matrix encoding are ready; only the import is "
            "missing here.") from e

    from qubo import qubo_matrix, auto_beta_range
    W = np.asarray(W, dtype=float)
    a = _alpha_for(W, k, alpha)
    Q = qubo_matrix(W, k, a)
    if beta_start is None or beta_end is None:
        bs, be = auto_beta_range(W, k, a)
        beta_start = bs if beta_start is None else beta_start
        beta_end = be * beta_scale if beta_end is None else beta_end

    problem = QuboProblem(Q=Q)
    params = SolverParams(
        full_sweeps=full_sweeps, beta_start=beta_start, beta_end=beta_end,
        beta_step_interval=beta_step_interval,
        advanced=AdvancedSolverParams(n_replicas=n_replicas,
                                      n_processes=n_processes, log_level="WARNING"))
    # Forward `seed` to ORBIT's simulator RNG when this build exposes it. Newer
    # builds accept it on the constructor (random_seed=...); older ones not at
    # all. seed_forwarded records the truth so nothing implies a reproducibility
    # we cannot deliver (see the REPRODUCIBILITY note in the docstring).
    solver, seed_forwarded = None, False
    if seed is not None:
        for _seed_kw in ("random_seed", "seed"):
            try:
                solver = LocalSolver(**{_seed_kw: int(seed)})
                seed_forwarded = True
                break
            except TypeError:
                solver = None
    if solver is None:
        solver = LocalSolver()
    solver.connect()
    t0 = time.perf_counter()
    job = solver.solve(problem, params)
    result = job.result()
    wall = time.perf_counter() - t0
    solver.disconnect()

    state = np.asarray(result.min_state).astype(int)
    S = sorted(int(i) for i in np.where(state == 1)[0])
    samples = np.asarray(result.samples).astype(np.int8)
    return SolveResult("orbit", S, induced(W, S), k, len(S) == k, wall,
                       energy=float(result.min_energy), samples=samples,
                       info={"alpha": a, "full_sweeps": full_sweeps,
                             "n_replicas": n_replicas,
                             "beta_range": [beta_start, beta_end],
                             "seed": seed, "seed_forwarded": seed_forwarded})


# ---------------------------------------------------------------------------
# 5. DISPATCHER + registry ---------------------------------------------------
# ---------------------------------------------------------------------------
SOLVERS = {
    "topk_degree": topk_degree,
    "greedy": greedy_densest_k,
    "local_search": local_search_densest_k,
    "milp": milp_solve,
    "sa": sa_solve,
    "sa_multistart": sa_multistart,
    "flowscope": flowscope_solve,
    "orbit": orbit_solve,
}

# methods runnable on (W, k) alone in THIS environment (no G, no ORBIT venv)
CLASSICAL_NO_G = ("topk_degree", "greedy", "local_search", "milp", "sa",
                  "sa_multistart")


def solve(method: str, W: np.ndarray, k: int, G=None, **kw) -> SolveResult:
    """Unified entry point: solve(method, W, k) -> SolveResult. `flowscope` reads
    the directed graph G; pass it via G=...; everything else ignores it."""
    if method not in SOLVERS:
        raise KeyError(f"unknown method {method!r}; choose from {list(SOLVERS)}")
    fn = SOLVERS[method]
    if method == "flowscope":
        return fn(W, k, G=G, **kw)
    return fn(W, k, **kw)


# ---------------------------------------------------------------------------
# 6. HEAD-TO-HEAD HARNESS (one instance, many methods) ----------------------
# ---------------------------------------------------------------------------
def _detect_scores(S, ring, decoy):
    S, ring = set(S), set(ring)
    hit = S & ring
    rec = len(hit) / len(ring) if ring else 0.0
    prec = len(hit) / len(S) if S else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    return rec, prec, f1, len(S & set(decoy or ()))


def jaccard(A, B) -> float:
    A, B = set(A), set(B)
    return len(A & B) / len(A | B) if (A | B) else 1.0


def compare_all(W, k, ring, G=None, decoy=None, methods=None,
                milp_time_limit: float = 60.0, strict: bool = False, **kw):
    """Run every requested method on one instance; return a tidy DataFrame with
    detection metrics, the shared objective, and the optimality gap / set overlap
    against the certified MILP. `methods` defaults to all that can run here (ORBIT
    and flowscope included only when reachable / G supplied).

    strict : re-raise the dominance violation instead of logging and revoking.
             Use it in verification scripts; leave it False in long grid runs so a
             single bad cell does not destroy hours of work.
    """
    import pandas as pd
    W = np.asarray(W, dtype=float)

    if methods is None:
        methods = list(CLASSICAL_NO_G)
        if G is not None:
            methods.append("flowscope")
        # ORBIT only if the venv exposes it
        try:
            import orbit  # noqa
            methods.append("orbit")
        except ImportError:
            pass

    results = {}
    for m in methods:
        try:
            mk = dict(kw)
            if m == "milp":
                mk["time_limit"] = milp_time_limit
            results[m] = solve(m, W, k, G=G, **mk)
        except Exception as e:           # keep the table even if one solver is absent
            results[m] = SolveResult(m, [], float("nan"), k, False, float("nan"),
                                     info={"error": str(e)})

    milp = results.get("milp")
    milp_opt = bool(milp and milp.info.get("optimal"))
    opt_val = milp.objective if milp_opt else None

    # PRIMARY CHECK. An exact maximiser cannot be beaten. With a real certificate
    # (exact.milp_densest_k_certified) this can only fire if the certificate is
    # wrong or the solvers are not optimising the same matrix. Both are fatal, so
    # it raises rather than silently correcting.
    if milp_opt:
        try:
            assert_dominance(milp, results)
        except AssertionError as e:
            if strict:
                raise
            # SECOND LINE OF DEFENCE, kept from the pre-certificate code. It now
            # LOGS LOUDLY before revoking, instead of quietly patching the table.
            msg = (f"DOMINANCE VIOLATION on this instance: {e} "
                   "Revoking the MILP optimality claim; opt_gap will be NaN. "
                   "Investigate before trusting any gap in this run.")
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            print(f"[compare_all] {msg}", file=sys.stderr, flush=True)
            milp_opt, opt_val = False, None

    rows = []
    for m, r in results.items():
        rec, prec, f1, dcap = _detect_scores(r.S, ring, decoy)
        gap = ((opt_val - r.objective) / opt_val
               if (milp_opt and opt_val not in (0, None) and r.S) else float("nan"))
        rows.append({
            "method": m, "|S|": len(r.S), "feasible": r.feasible,
            "recall": rec, "precision": prec, "f1": f1,
            "decoy_caught": dcap, "objective": r.objective,
            "opt_gap": gap,
            "jaccard_vs_milp": jaccard(r.S, milp.S) if milp else float("nan"),
            "wall_s": r.wall_time_s,
            "note": r.info.get("error") or r.info.get("status")
            or r.info.get("note") or "",
        })
    cols = ["method", "|S|", "feasible", "recall", "precision", "f1",
            "decoy_caught", "objective", "opt_gap", "jaccard_vs_milp",
            "wall_s", "note"]
    return pd.DataFrame(rows)[cols], results


if __name__ == "__main__":
    # smoke run on one hard-benchmark instance (ratio=2, density=0.1, 1 decoy)
    import pandas as pd
    from benchmark import Cell, make_instance
    inst = make_instance(Cell(2.0, 0.10, 1), seed=100)
    df, _ = compare_all(inst.W, inst.k, inst.ring, G=inst.G, decoy=inst.decoy)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.round(3).to_string(index=False))