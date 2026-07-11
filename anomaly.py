"""Anomaly-normalized objective: suspiciousness instead of raw flow volume.

Replaces raw G' weight with an activity-relative weight so legitimate high-volume
hubs score low. The default mode multiplies G' weight by a flow-directionality
factor max(d_i,d_j)^p that rewards imbalanced (source/sink) flow.

Functions
---------
account_volume(G, n) -> np.ndarray : per-account total directed volume.
directionality(G, n) -> np.ndarray : per-account |in-out|/(in+out) imbalance.
directionality_weights(W, d, p) -> np.ndarray : W_ij * max(d_i,d_j)^p.
expected_weight(W, vol) -> np.ndarray : null-model expected weight by volume.
residual_weights(W, vol, gamma) -> np.ndarray : W - gamma*E[W] residual.
standardized_residual(W, vol, gamma, ...) -> np.ndarray : standardized residual.
build_anomaly_matrix(G, Gp, n, mode, p, gamma) -> np.ndarray : the anomaly weight
    matrix W~ used by the this benchmarks. in: G, G', n, mode; out: (n,n) matrix.
induced_suspiciousness(R, S) -> float : total internal W~ of a selected set S.
"""
from __future__ import annotations
import numpy as np
import networkx as nx

from graph import weight_matrix


# ---------------------------------------------------------------------------
# 1. PER-ACCOUNT FLOW QUANTITIES (read straight off to_network's annotations).
# ---------------------------------------------------------------------------
def account_volume(G: nx.DiGraph, n: int) -> np.ndarray:
    """v_i = in_weight + out_weight (raw activity level)."""
    v = np.zeros(n, dtype=float)
    for node, d in G.nodes(data=True):
        if 0 <= node < n:
            v[node] = d.get("in_weight", 0.0) + d.get("out_weight", 0.0)
    return v


def directionality(G: nx.DiGraph, n: int) -> np.ndarray:
    """d_i = |out_weight - in_weight| / (in_weight + out_weight) in [0, 1].
    0 -> balanced (internal circulation / pass-through mule that zeroes out at the
    NODE level), 1 -> pure net source or sink. Laundering blocks contain strong
    net sources and sinks; legitimate communities and long cycles do not."""
    d = np.zeros(n, dtype=float)
    for node, attr in G.nodes(data=True):
        if 0 <= node < n:
            i = attr.get("in_weight", 0.0); o = attr.get("out_weight", 0.0)
            tot = i + o
            d[node] = abs(o - i) / tot if tot > 0 else 0.0
    return d


# ---------------------------------------------------------------------------
# 2. DEFAULT OBJECTIVE -- directionality-modulated flow weight.
# ---------------------------------------------------------------------------
def directionality_weights(W: np.ndarray, d: np.ndarray, p: float = 2.0) -> np.ndarray:
    """W~_ij = W'_ij * max(d_i, d_j) ** p. Nonnegative; symmetric; diagonal 0.
    Down-weights flow between balanced accounts (legit cliques) and keeps flow
    that touches a net source/sink (laundering throughput)."""
    W = np.asarray(W, dtype=float)
    F = np.power(np.maximum.outer(d, d), p)
    R = W * F
    np.fill_diagonal(R, 0.0)
    return R


# ---------------------------------------------------------------------------
# 3. ABLATION -- activity residual (null model). Rejects the decoy but
#    over-discounts rings; kept to motivate the directionality choice.
# ---------------------------------------------------------------------------
def expected_weight(W: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """E[W'_ij | v_i, v_j] proportional to v_i v_j, rescaled to total G' mass."""
    E = np.outer(vol, vol); np.fill_diagonal(E, 0.0)
    tot = E.sum()
    if tot > 0:
        E *= (W.sum() / tot)
    return E


def residual_weights(W: np.ndarray, vol: np.ndarray, gamma: float = 1.0,
                     rescale: bool = True, pct: float = 99.0) -> np.ndarray:
    """SIGNED residual W~_ij = W'_ij - gamma E[W'_ij | v_i, v_j] on G' edges only.
    rescale clips to [-1, 1] (keeps the QUBO penalty calibration valid). Ablation."""
    W = np.asarray(W, dtype=float)
    E = expected_weight(W, vol)
    R = np.where(W > 0, W - gamma * E, 0.0)
    R = 0.5 * (R + R.T); np.fill_diagonal(R, 0.0)
    if rescale:
        nz = np.abs(R[R != 0])
        scale = np.percentile(nz, pct) if nz.size else 1.0
        R = np.clip(R / (scale or 1.0), -1.0, 1.0)
    return R


def standardized_residual(W: np.ndarray, vol: np.ndarray, gamma: float = 1.0,
                          n_strata: int = 10, delta: float = 1e-9) -> np.ndarray:
    """SIGNED z-score of each edge within volume-product strata. Bounded variant
    of the residual for heavy-tailed (e.g. real) data. Ablation; edge-support only."""
    W = np.asarray(W, dtype=float); n = W.shape[0]
    iu = np.triu_indices(n, k=1); w = W[iu]; edge = w > 0
    Z = np.zeros_like(W)
    if not edge.any():
        return Z
    vp = np.outer(vol, vol)[iu]
    qs = np.quantile(vp[edge], np.linspace(0, 1, n_strata + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    bins = np.digitize(vp, qs) - 1
    z = np.zeros_like(w)
    for s in range(n_strata):
        m = edge & (bins == s)
        if m.sum() >= 2:
            z[m] = (w[m] - w[m].mean() - gamma) / (w[m].std() + delta)
    Z[iu] = z
    return Z + Z.T


# ---------------------------------------------------------------------------
# 4. ONE-CALL ENTRY POINT -- drop-in for graph.weight_matrix in the QUBO/MILP path.
# ---------------------------------------------------------------------------
def build_anomaly_matrix(G: nx.DiGraph, Gp: nx.Graph, n: int,
                         mode: str = "directionality", p: float = 2.0,
                         gamma: float = 1.0, rescale: bool = True,
                         pct: float = 99.0) -> np.ndarray:
    """G (flow attrs) + G' (weights) -> anomaly-normalized weight matrix W~.

    mode="directionality" : flow * max(d_i,d_j)**p   (DEFAULT, nonnegative).
    mode="volume"         : signed activity residual (ablation).
    mode="standardized"   : signed within-strata z-score (ablation)."""
    W = weight_matrix(Gp, n)
    if mode == "directionality":
        return directionality_weights(W, directionality(G, n), p=p)
    if mode == "volume":
        return residual_weights(W, account_volume(G, n), gamma=gamma,
                                rescale=rescale, pct=pct)
    if mode == "standardized":
        return standardized_residual(W, account_volume(G, n), gamma=gamma)
    raise ValueError(f"unknown mode={mode!r}")


# ---------------------------------------------------------------------------
# 5. SCORING -- induced suspiciousness of an account set.
# ---------------------------------------------------------------------------
def induced_suspiciousness(R: np.ndarray, S) -> float:
    """Induced anomaly weight inside S -- the objective's value for a block.
    Legit/expected blocks score low (or, under the residual ablation, negative);
    illicit blocks score high."""
    S = list(S)
    return float(R[np.ix_(S, S)].sum() / 2.0) if S else 0.0