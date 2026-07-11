"""Densest-k-subgraph QUBO encoder and penalty-calibration bounds.

Objective: maximise internal weight on exactly k accounts via a soft cardinality
penalty alpha*(sum x_i - k)^2 minus the internal weight reward. Penalty scale must
track the weighted degree of G', not N.

Functions
---------
default_alpha(W) -> float : alpha = N (the over-large baseline).
degree_alpha(W, margin) -> float : alpha just above the max weighted degree.
signal_alpha(W, k, margin) -> float : calibrated alpha above the (k+1)-th largest
    weighted degree (the recommended setting). in: W,k; out: float.
build_qubo(W, k, alpha) -> dimod.BinaryQuadraticModel : BQM form of the QUBO.
qubo_matrix(W, k, alpha) -> np.ndarray : offset-free dense Q matrix (same objective
    as the BQM); the form passed to ORBIT / matrix samplers.
auto_beta_range(W, k, alpha) -> (float,float) : size-appropriate (cold,hot) beta
    derived from the QUBO energy gaps. in: W,k,alpha; out: beta range.
selected(sample) -> list : indices set to 1 in a sample dict.
qubo_summary(bqm, k, alpha) -> dict : coefficient / scale summary.
run_unit_tests(verbose) -> None : verify the encoder against hand-checked optima.
"""

from __future__ import annotations
import numpy as np
import dimod


# ---------------------------------------------------------------------------
# 1. ENCODE ------------------------------------------------------------------
# ---------------------------------------------------------------------------
def default_alpha(W: np.ndarray) -> float:
    """alpha = N (number of accounts) -- the SAFE worst-case bound. See rationale
    above. Correct, but loose: it assumes every node connects to every other at
    full weight, which real (sparse) G' never does."""
    return float(np.asarray(W).shape[0])


def degree_alpha(W: np.ndarray, margin: float = 1.2) -> float:
    """alpha just above the max weighted degree of G' -- the TIGHT, data-dependent
    bound. A single add/remove flip changes the objective by at most a node's
    weighted degree, so alpha > max_i sum_j W'_ij already enforces |S| = k.
    On sparse G' this is far below N, which keeps the penalty from swamping the
    W' signal and lets the sampler actually discriminate among feasible states
    (alpha = N is just the worst case of this bound, when max degree = N-1).

    SIGNED-SAFE (): with the anomaly objective W~ carries NEGATIVE entries.
    The cardinality threat is a spurious ADDITION, whose objective pull is bounded
    by a node's POSITIVE incident weight only (negative incident weight makes an
    addition less attractive, never more). So the bound uses max(W, 0); on a
    nonnegative W' this is identical to the original."""
    W = np.maximum(np.asarray(W, dtype=float), 0.0)
    return float(margin * W.sum(axis=1).max())


def signal_alpha(W: np.ndarray, k: int, margin: float = 2.0) -> float:
    """alpha just above the largest weighted degree OUTSIDE the top-k nodes.

    degree_alpha uses the GLOBAL max degree, but that node is a high-flow mule
    already in the optimum -- removing it is deterred by the objective itself,
    not the penalty. The flips that actually threaten cardinality are spurious
    ADDITIONS of low-degree honest nodes, whose pull is bounded by the largest
    weighted degree among the (presumed non-ring) nodes ranked below the top-k.
    Setting alpha just above that both holds |S| = k and stays small enough for
    the sampler to resolve the W' signal -- the alpha sweep shows this regime
    recovers the ring while the conservative bounds (degree_alpha, N) do not.

    SIGNED-SAFE (): an addition's pull is its POSITIVE incident weight, so
    the per-node degree uses max(W, 0); identical to the original on W' >= 0."""
    W = np.maximum(np.asarray(W, dtype=float), 0.0)
    deg = np.sort(W.sum(axis=1))[::-1]
    floor = deg[k] if len(deg) > k else 0.0     # top degree among non-selected
    return float(max(margin * floor, 1e-6))


def build_qubo(W: np.ndarray, k: int,
               alpha: float | None = None) -> dimod.BinaryQuadraticModel:
    """Symmetric weight matrix W' (N x N, diagonal ignored) -> dimod BQM."""
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    if alpha is None:
        alpha = default_alpha(W)

    linear = {i: alpha * (1.0 - 2.0 * k) for i in range(n)}
    quadratic = {(i, j): 2.0 * alpha - W[i, j]
                 for i in range(n) for j in range(i + 1, n)}
    offset = alpha * k * k
    return dimod.BinaryQuadraticModel(linear, quadratic, offset, dimod.BINARY)


def qubo_matrix(W: np.ndarray, k: int,
                alpha: float | None = None) -> np.ndarray:
    """Symmetric QUBO matrix Q for the SAME objective as build_qubo, in the
    `minimise x^T Q x` convention ORBIT's QuboProblem(Q=...) expects.

    From F(x) = alpha*(sum_i x_i - k)^2 - sum_{i<j} W_ij x_i x_j and x_i^2 = x_i:
        diagonal   Q_ii = alpha*(1 - 2k)                     (the linear term)
        off-diag   Q_ij = Q_ji = (2*alpha - W_ij) / 2        (split symmetrically
                                                              so Q_ij + Q_ji is the
                                                              pair coefficient)
    The constant offset alpha*k^2 is dropped (it shifts energy, not the argmin).
    This is the single source of truth shared by the SA path (build_qubo) and the
    ORBIT path, so both solvers optimise an identical QUBO."""
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    if alpha is None:
        alpha = default_alpha(W)
    Q = (2.0 * alpha - W) / 2.0          # off-diagonal pair coefficients
    np.fill_diagonal(Q, alpha * (1.0 - 2.0 * k))
    return Q


def selected(sample: dict) -> list:
    """Accounts with x_i = 1, sorted."""
    return sorted(v for v, val in sample.items() if val == 1)


def auto_beta_range(W: np.ndarray, k: int, alpha: float | None = None) -> list:
    """Energy-scale-matched [beta_start, beta_end] for the densest-k QUBO.

    The calibration's central finding: a FIXED beta schedule does not
    transfer across problem size. This QUBO's single-flip energy gaps scale with
    alpha and k (the cardinality penalty puts ~-alpha(2k-1) on the diagonal), so a
    beta that resolves the signal at N=20 freezes a random state instantly at
    N=100. The schedule must be scaled to the QUBO's energy gaps.

    We reuse dwave-samplers' own heuristic (the hot end ~ accept-half the typical
    flip, the cold end ~ freeze the smallest gap) on the equivalent BQM, so ORBIT
    and SA anneal on the SAME, size-appropriate beta scale. Calibration then tunes
    a single multiplier on the cold end rather than absolute betas."""
    from dwave.samplers.sa.sampler import default_beta_range
    if alpha is None:
        alpha = signal_alpha(W, k)
    bs, be = default_beta_range(build_qubo(W, k, alpha))
    return [float(bs), float(be)]


def qubo_summary(bqm: dimod.BinaryQuadraticModel, k: int, alpha: float) -> dict:
    return {
        "variables": bqm.num_variables,
        "interactions": bqm.num_interactions,
        "alpha": alpha,
        "k": k,
        "offset": bqm.offset,
        "linear_coeff (alpha(1-2k))": alpha * (1 - 2 * k),
    }


# ---------------------------------------------------------------------------
# 2. UNIT TESTS -- 5-6 node graphs with answers known by hand. --------------
# ---------------------------------------------------------------------------
def _two_triangles() -> np.ndarray:
    """Heavy triangle {0,1,2} (w=1.0) vs light triangle {3,4,5} (w=0.3)."""
    W = np.zeros((6, 6))
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        W[i, j] = W[j, i] = 1.0
    for i, j in [(3, 4), (3, 5), (4, 5)]:
        W[i, j] = W[j, i] = 0.3
    return W


def _one_heavy_edge() -> np.ndarray:
    """One heavy pair {0,1} (w=1.0) among weak background."""
    W = np.zeros((5, 5))
    W[0, 1] = W[1, 0] = 1.0
    W[2, 3] = W[3, 2] = 0.2
    return W


def run_unit_tests(verbose: bool = True) -> bool:
    solver = dimod.ExactSolver()   # exhaustive; only valid for tiny n
    ok = True

    def check(name, W, k, expect_set, alpha=None):
        nonlocal ok
        bqm = build_qubo(W, k, alpha)
        best = solver.sample(bqm).first.sample
        got = selected(best)
        passed = set(got) == set(expect_set) and len(got) == k
        ok = ok and passed
        if verbose:
            print(f"[{'PASS' if passed else 'FAIL'}] {name}: "
                  f"selected {got}  (expected {sorted(expect_set)})")

    # A: densest-3 is the heavy triangle.
    check("two triangles, k=3", _two_triangles(), 3, {0, 1, 2})

    # B: densest-2 is the heavy edge.
    check("one heavy edge, k=2", _one_heavy_edge(), 2, {0, 1})

    # C: cardinality is ENFORCED at alpha = N ...
    check("cardinality enforced (alpha=N)", _two_triangles(), 3, {0, 1, 2},
          alpha=6.0)

    # ... and BREAKS when alpha is far below the bound (the failure mode).
    bqm_bad = build_qubo(_two_triangles(), k=3, alpha=0.01)
    bad = selected(dimod.ExactSolver().sample(bqm_bad).first.sample)
    broke = len(bad) != 3
    ok = ok and broke
    if verbose:
        print(f"[{'PASS' if broke else 'FAIL'}] alpha=0.01 violates |S|=k: "
              f"selected {len(bad)} accounts {bad} (penalty too weak to bind)")

    if verbose:
        print("\nall unit tests passed" if ok else "\nSOME TESTS FAILED")
    return ok


if __name__ == "__main__":
    run_unit_tests()