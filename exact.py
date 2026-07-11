"""Certified exact densest-k: brute force ground truth + gap-certified MILP.

Motivation (referee response plan, Step 1)
------------------------------------------
`baselines.milp_densest_k` credited optimality with a wall-clock heuristic:

    hit_limit = time_limit is not None and wall >= 0.9 * time_limit
    proved_optimal = (LpStatus == "Optimal") and not hit_limit

CBC reports the status string "Optimal" for an incumbent returned at the time
limit, so this credits false optima. At N=100, k=30 it returned
proved_optimal=True at 5.62 s against a 15 s limit with induced weight 41.97,
while `local_search` reached 54.21 on the same instance. Every optimality gap
computed against such a target is void.

This module replaces the heuristic with two real certificates.

Functions
---------
n_choose_k(n, k) -> int : exact combination count.
brute_force_densest_k(W, k, max_combos) -> (S, obj) : enumerate every C(N,k)
    subset and return the true argmax of `induced`. Raises if the count exceeds
    max_combos. This is ground truth, not a solver.
milp_densest_k_certified(W, k, time_limit, gap_tol) -> (S, obj, info) : the same
    signed-safe MILP formulation, solved through HiGHS where available (CBC
    fallback). `proved_optimal` is credited ONLY when the solver reports a MIP
    gap <= gap_tol. Never from a status string. Never from wall clock. A backend
    that cannot report a gap NEVER proves optimality.
certify(W, k, ...) -> dict : brute force where tractable, certified MILP always.
    Returns {n, k, n_combos, bf_obj, bf_S, milp_obj, milp_S, agree, proved, ...}.
assert_dominance(milp_result, other_results, tol) -> None : raise if a
    proved-optimal MILP is beaten by any feasible solver.

Backends
--------
HiGHS is strongly preferred: it exposes `mip_gap` through `highspy`, which is
the only quantity that can certify optimality.

    pip install highspy

Without it, `milp_densest_k_certified` falls back to CBC, no gap is available,
and `proved_optimal` is always False. That is the honest outcome: the MILP
returns an incumbent of unknown quality, `opt_gap` is NaN, and no downstream
table may claim an optimality gap.
"""
from __future__ import annotations

import itertools
import math
import time
import warnings

import numpy as np


TOL = 1e-6


# ---------------------------------------------------------------------------
# 0. SHARED OBJECTIVE (identical to solvers.induced) -------------------------
# ---------------------------------------------------------------------------
def induced(W: np.ndarray, S) -> float:
    """Induced weight inside S: sum of W over unordered pairs of selected nodes."""
    S = list(S)
    if not S:
        return 0.0
    return float(np.asarray(W, dtype=float)[np.ix_(S, S)].sum() / 2.0)


def n_choose_k(n: int, k: int) -> int:
    return int(math.comb(int(n), int(k)))


# ---------------------------------------------------------------------------
# 1. BRUTE FORCE -- ground truth, no solver involved -------------------------
# ---------------------------------------------------------------------------
def brute_force_densest_k(W: np.ndarray, k: int, max_combos: float = 5e6,
                          chunk: int = 50_000):
    """Enumerate every k-subset of {0..N-1} and return the true argmax of the
    induced weight.

    Returns (S, obj) with S sorted. Raises ValueError if C(N,k) > max_combos.

    Enumeration is chunked and vectorised: for a chunk of M index arrays of shape
    (M, k), the induced weights are W[c[:,:,None], c[:,None,:]].sum((1,2)) / 2,
    which costs M*k*k floats of memory and one gather. The diagonal of W is zero
    by construction (graph.weight_matrix / anomaly.build_anomaly_matrix), so the
    self-pair terms contribute nothing and no correction is needed.
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    if not (0 < k <= n):
        raise ValueError(f"k={k} out of range for N={n}")
    if np.any(np.abs(np.diag(W)) > TOL):
        raise ValueError("brute_force_densest_k assumes a zero diagonal on W")

    total = n_choose_k(n, k)
    if total > max_combos:
        raise ValueError(
            f"C({n},{k}) = {total:.3e} exceeds max_combos={max_combos:.3e}; "
            "brute force is intractable at this size")

    it = itertools.combinations(range(n), k)
    best_obj, best_S = -np.inf, None
    while True:
        block = list(itertools.islice(it, chunk))
        if not block:
            break
        C = np.asarray(block, dtype=np.intp)              # (M, k)
        objs = W[C[:, :, None], C[:, None, :]].sum(axis=(1, 2)) / 2.0
        i = int(np.argmax(objs))
        if objs[i] > best_obj:
            best_obj, best_S = float(objs[i]), sorted(int(v) for v in C[i])
    return best_S, float(best_obj)


# ---------------------------------------------------------------------------
# 2. CERTIFIED MILP ----------------------------------------------------------
# ---------------------------------------------------------------------------
def _build_milp(W: np.ndarray, k: int):
    """The signed-safe densest-k MILP, identical in formulation to
    baselines.milp_densest_k (kept byte-for-byte in spirit so the two agree).

    y_ij is created for every NONZERO pair, and when W has negative entries the
    product lower bound y_ij >= x_i + x_j - 1 is added, so a negative pair cannot
    be hidden by setting y_ij = 0. On a nonnegative W the extra rows are inactive.
    """
    import pulp

    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if W[i, j] != 0]
    signed = bool((W < 0).any())

    prob = pulp.LpProblem("densest_k_certified", pulp.LpMaximize)
    x = {i: pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n)}
    y = {(i, j): pulp.LpVariable(f"y_{i}_{j}", lowBound=0, upBound=1)
         for (i, j) in pairs}

    prob += pulp.lpSum(W[i, j] * y[(i, j)] for (i, j) in pairs)
    prob += pulp.lpSum(x.values()) == k
    for (i, j) in pairs:
        prob += y[(i, j)] <= x[i]
        prob += y[(i, j)] <= x[j]
        if signed:
            prob += y[(i, j)] >= x[i] + x[j] - 1
    return prob, x, pairs, signed


def _highs_solver(time_limit, gap_tol):
    import pulp
    s = pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=float(gap_tol))
    if not s.available():
        raise RuntimeError("pulp.HiGHS reports unavailable")
    return s


def _reported_gap(prob) -> float:
    """The solver's own relative MIP gap, or NaN when the backend cannot report
    one. NaN is the whole point: a backend without a gap cannot certify."""
    hs = getattr(prob, "solverModel", None)
    if hs is None:
        return float("nan")
    try:
        g = float(hs.getInfo().mip_gap)
    except Exception:
        return float("nan")
    return g if np.isfinite(g) else float("inf")


def milp_densest_k_certified(W: np.ndarray, k: int, time_limit: float = 60.0,
                             gap_tol: float = 0.0, backend: str = "auto"):
    """Densest-k MILP with a REAL optimality certificate.

    backend : "auto" (HiGHS, fall back to CBC), "highs", or "cbc".

    Returns (S, obj, info). info carries:
        backend, status, mip_gap, gap_available, proved_optimal,
        hit_time_limit, wall_time_s, n_pairs, signed, obj_matches_S.

    proved_optimal is True if and only if the backend reported a finite relative
    MIP gap <= gap_tol. The PuLP status string is recorded but never consulted
    for this decision, and neither is the wall clock.
    """
    import pulp

    W = np.asarray(W, dtype=float)
    prob, x, pairs, signed = _build_milp(W, k)

    chosen, solver = None, None
    if backend in ("auto", "highs"):
        try:
            solver, chosen = _highs_solver(time_limit, gap_tol), "highs"
        except Exception as e:
            if backend == "highs":
                raise
            warnings.warn(f"HiGHS unavailable ({e}); falling back to CBC. "
                          "No optimality certificate will be issued. "
                          "pip install highspy", RuntimeWarning)
    if solver is None:
        solver, chosen = pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit), "cbc"

    t0 = time.perf_counter()
    prob.solve(solver)
    wall = time.perf_counter() - t0

    S = sorted(i for i in range(W.shape[0])
               if x[i].value() is not None and x[i].value() > 0.5)
    status = pulp.LpStatus[prob.status]
    gap = _reported_gap(prob) if chosen == "highs" else float("nan")
    gap_available = bool(np.isfinite(gap))
    proved = bool(gap_available and gap <= gap_tol + 1e-9)

    obj_lp = float(pulp.value(prob.objective) or 0.0)
    obj_S = induced(W, S)
    # A proved optimum whose LP objective disagrees with the induced weight of
    # the returned set means the formulation is wrong, not the solver.
    matches = bool(abs(obj_lp - obj_S) <= 1e-6 * max(1.0, abs(obj_S)))
    if proved and not matches:
        proved = False
        warnings.warn("MILP objective disagrees with induced(W, S); optimality "
                      "revoked. Check the y_ij linearisation.", RuntimeWarning)

    info = {
        "backend": chosen, "status": status, "mip_gap": gap,
        "gap_available": gap_available, "proved_optimal": proved,
        "hit_time_limit": bool(time_limit is not None and wall >= 0.99 * time_limit),
        "wall_time_s": wall, "n_pairs": len(pairs), "signed": signed,
        "obj_matches_S": matches,
    }
    return S, obj_S, info


# ---------------------------------------------------------------------------
# 3. CERTIFY -- brute force where tractable, certified MILP always ----------
# ---------------------------------------------------------------------------
def certify(W: np.ndarray, k: int, time_limit: float = 60.0,
            gap_tol: float = 0.0, max_combos: float = 5e6,
            backend: str = "auto") -> dict:
    """Ground truth vs certified MILP on one instance.

    agree  : brute force ran AND its optimum equals the MILP's, to tolerance.
    proved : the MILP backend reported a MIP gap <= gap_tol.

    A False `agree` with a True `proved` is a formulation bug and invalidates
    every downstream optimality gap. That is the gate in verify_exact.py.
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    n_combos = n_choose_k(n, k)

    bf_S, bf_obj, wall_bf = None, float("nan"), float("nan")
    if n_combos <= max_combos:
        t0 = time.perf_counter()
        bf_S, bf_obj = brute_force_densest_k(W, k, max_combos=max_combos)
        wall_bf = time.perf_counter() - t0

    milp_S, milp_obj, info = milp_densest_k_certified(
        W, k, time_limit=time_limit, gap_tol=gap_tol, backend=backend)

    scale = max(1.0, abs(bf_obj) if np.isfinite(bf_obj) else 1.0)
    agree = bool(np.isfinite(bf_obj) and abs(bf_obj - milp_obj) <= 1e-6 * scale)

    return {
        "n": n, "k": k, "n_combos": n_combos,
        "bf_obj": bf_obj, "bf_S": bf_S, "bf_wall_s": wall_bf,
        "milp_obj": milp_obj, "milp_S": milp_S,
        "milp_wall_s": info["wall_time_s"], "mip_gap": info["mip_gap"],
        "backend": info["backend"], "status": info["status"],
        "gap_available": info["gap_available"],
        "proved": info["proved_optimal"], "agree": agree,
        "bf_ran": bf_S is not None,
    }


# ---------------------------------------------------------------------------
# 4. DOMINANCE ASSERTION -----------------------------------------------------
# ---------------------------------------------------------------------------
def _obj_of(r):
    return float(getattr(r, "objective", np.nan) if not isinstance(r, dict)
                 else r.get("objective", np.nan))


def _feasible_of(r):
    return bool(getattr(r, "feasible", False) if not isinstance(r, dict)
                else r.get("feasible", False))


def _proved_of(r):
    info = (getattr(r, "info", {}) if not isinstance(r, dict) else r).get
    return bool(info("optimal", False) or info("proved_optimal", False))


def assert_dominance(milp_result, other_results, tol: float = TOL) -> None:
    """Raise if a PROVED-optimal MILP is beaten by any feasible solver.

    An exact maximiser cannot be beaten. If this fires, either the certificate is
    wrong or the solvers are not optimising the same matrix. Both are fatal.

    milp_result   : SolveResult or dict, with info['optimal'].
    other_results : iterable, or dict name -> result.
    """
    if milp_result is None or not _proved_of(milp_result):
        return
    opt = _obj_of(milp_result)
    if not np.isfinite(opt):
        return
    items = (other_results.items() if isinstance(other_results, dict)
             else ((getattr(r, "method", f"m{i}"), r)
                   for i, r in enumerate(other_results)))
    for name, r in items:
        if name == "milp":
            continue
        o = _obj_of(r)
        if _feasible_of(r) and np.isfinite(o) and o > opt + tol:
            raise AssertionError(
                f"proved-optimal MILP objective {opt:.6f} is beaten by "
                f"{name} at {o:.6f} (excess {o - opt:.3e}). The optimality "
                "certificate or the shared objective is wrong.")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, k = 14, 5
    A = rng.random((n, n))
    W = np.triu(A, 1)
    W = W + W.T
    S_bf, o_bf = brute_force_densest_k(W, k)
    c = certify(W, k, time_limit=30.0)
    print(f"brute force  S={S_bf} obj={o_bf:.6f}")
    print(f"certified    S={c['milp_S']} obj={c['milp_obj']:.6f} "
          f"backend={c['backend']} gap={c['mip_gap']} proved={c['proved']} "
          f"agree={c['agree']}")