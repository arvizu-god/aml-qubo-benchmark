"""N-parameterized small benchmark instances for the exact-optimum study (E2.10).

Prerequisite check (referee response plan, Step 2)
--------------------------------------------------
The plan asks: "Confirm data_generator.hard_benchmark parameterizes N cleanly and
that the ring size scales down proportionally."

IT DOES NOT. `hard_benchmark` calls `make_hard_patterns`, whose block sizes are
hardcoded: ScatterGather(4,6,3)=13, SmurfFan(8,+1,2)=11, MixingPool(6)=6, for
30 illicit accounts plus 6 per decoy, INDEPENDENT of N. `GenParams.__post_init__`
raises as soon as total_planted > N, so `hard_benchmark(N=16)` cannot be built at
all, and `hard_benchmark(N=32)` would give k=30, i.e. a graph that is 94 percent
ring. `scaling_instance` has the same defect from the other side: it holds the
scatter-gather ring at 13 accounts while only the background grows.

Neither is usable for brute-force enumeration, which needs C(N, k) tractable AND
a ring that is a minority of the graph.

This module supplies the missing piece: one recoverable illicit ring plus one
magnitude-matched honest dense decoy, both scaled proportionally with N. The
decoy is the feature that makes the exact optimum interesting: it is dense, it is
high-value, and it is honest, so the argmax of the density objective is not
obliged to be the ring.

Design
------
    ring_size(N)   = round(RING_FRAC * N), floored at 4        (RING_FRAC = 0.30)
    decoy_size(N)  = round(DECOY_FRAC * N), floored at 3       (DECOY_FRAC = 0.20)

    N   k   decoy   C(N, k)
    16   5     3      4,368
    18   5     4      8,568
    20   6     4     38,760
    24   7     5    346,104
    28   8     6  3,108,105
    32  10     6 64,512,240   <- excluded from E2.10, exceeds max_combos

Frozen preprocessing is inherited from `benchmark`: epsilon=0.05, norm="robust",
mode="directionality", p=2. The amount ratio and background density default to
the mid grid cell (2.0, 0.10).

Typology of the planted block (rev(C1,C2))
------------------------------------------
`typology` selects the illicit block; it always has ring_size(N) accounts and the
decoy is unchanged. All three use the per-edge band (lo, hi) =
amount_band(amount_ratio, honest_amount) = (2, 20) at the default ratio 2.0, the
same band the decoy uses, so the illicit-to-honest amount ratio means the same
thing for every typology:

  "scatter_gather" (default, the frozen E2.10 instances): ScatterGather with
      source_out = (lo * n_mules, hi * n_mules), i.e. each source pushes a total
      in that band, split over the mules by a Dirichlet draw, so a source->mule
      edge is ~ (lo, hi) on average; mules forward 0.95 of inflow to dests.
  "long_cycle": LongCycle(n_accounts=k, amount=(lo, hi)), one edge per hop.
  "mixing_pool": MixingPool(n_accounts=k, amount=(lo, hi), density=0.9).
  These are the exact constructions data_generator.make_hard_patterns uses.
`amount_bands(...)` returns the bands as a dict for reporting.

Functions
---------
ring_size(N) / decoy_size(N) -> int
small_params(N, seed, amount_ratio, background_density, camouflage_frac) -> GenParams
small_instance(N, seed, ...) -> Instance : same Instance dataclass benchmark.py
    uses, so every solver and every metric applies unchanged.
audit(Ns) -> pd.DataFrame : sizes, combination counts, edge counts, and the
    fraction of the graph that is ring. Run this before trusting E2.10.
"""
from __future__ import annotations

import math

import numpy as np

from data_generator import (GenParams, ScatterGather, LegitCommunity,
                            LongCycle, MixingPool, amount_band, generate)
from to_network import build_network
from graph import build_gprime, weight_matrix
from anomaly import build_anomaly_matrix
from benchmark import Instance, EPSILON, NORM, CAMOUFLAGE_FRAC


RING_FRAC = 0.30
DECOY_FRAC = 0.20
MIN_RING = 4
MIN_DECOY = 3
TYPOLOGIES = ("scatter_gather", "long_cycle", "mixing_pool")


def ring_size(N: int) -> int:
    return max(MIN_RING, int(round(RING_FRAC * N)))


def decoy_size(N: int) -> int:
    return max(MIN_DECOY, int(round(DECOY_FRAC * N)))


def _scatter_split(k: int) -> tuple:
    """Split a ring budget k into (sources, mules, dests) keeping the
    scatter-gather shape: few sources, a mule layer, few destinations. Mules
    always dominate, which is what makes min(in, out) large and lights up the
    two-step projection."""
    n_dests = max(1, k // 5)
    n_sources = max(1, k // 4)
    n_mules = k - n_sources - n_dests
    if n_mules < 2:
        n_sources, n_dests = 1, 1
        n_mules = k - 2
    if n_mules < 2:
        raise ValueError(f"ring budget k={k} too small for a scatter-gather block")
    return n_sources, n_mules, n_dests


def small_params(N: int, seed: int, amount_ratio: float = 2.0,
                 background_density: float = 0.10, n_decoys: int = 1,
                 decoy_frac: float | None = None,
                 camouflage_frac: float = CAMOUFLAGE_FRAC,
                 honest_amount: tuple = (1.0, 10.0),
                 typology: str = "scatter_gather") -> GenParams:
    """A hard-benchmark-style configuration whose planted blocks scale with N.

    n_decoys / decoy_frac / amount_ratio are the difficulty knobs. Density-vs-flow
    mismatch is DRIVEN by the honest decoys: they are the dense, high-value,
    honest blocks that the density objective is free to prefer over the ring.
    An instance family with no decoy pressure cannot exhibit the mismatch, and a
    null result on such a family says nothing about the objective.

    Any exploration of these knobs belongs on TUNING_SEEDS. The reported E2.10
    numbers belong on TEST_SEEDS, at a configuration frozen beforehand.
    """
    k = ring_size(N)
    frac = DECOY_FRAC if decoy_frac is None else decoy_frac
    d = max(MIN_DECOY, int(round(frac * N)))
    if k + n_decoys * d > N:
        raise ValueError(f"N={N} cannot hold ring {k} + {n_decoys} x decoy {d}")
    lo, hi = amount_band(amount_ratio, honest_amount)
    if typology == "scatter_gather":
        n_sources, n_mules, n_dests = _scatter_split(k)
        patterns = [
            ScatterGather(n_sources=n_sources, n_mules=n_mules, n_dests=n_dests,
                          source_out=(lo * n_mules, hi * n_mules), skim=0.05),
        ]
    elif typology == "long_cycle":
        patterns = [LongCycle(n_accounts=k, amount=(lo, hi))]
    elif typology == "mixing_pool":
        patterns = [MixingPool(n_accounts=k, amount=(lo, hi), density=0.9)]
    else:
        raise ValueError(f"unknown typology {typology!r}; expected one of "
                         f"{TYPOLOGIES}")
    for _ in range(n_decoys):
        patterns.append(LegitCommunity(n_accounts=d, amount=(lo, hi), density=0.9))
    return GenParams(N=N, noise_rate=background_density,
                     honest_amount=honest_amount,
                     camouflage_frac=camouflage_frac,
                     patterns=patterns, seed=seed)


def small_instance(N: int, seed: int, amount_ratio: float = 2.0,
                   background_density: float = 0.10, n_decoys: int = 1,
                   decoy_frac: float | None = None,
                   epsilon: float = EPSILON, norm: str = NORM,
                   p: float = 2.0, typology: str = "scatter_gather") -> Instance:
    """Build one small labelled instance with the FROZEN preprocessing. Returns
    the same `benchmark.Instance` the grid uses, so `inst.objective('anomaly')`,
    `inst.ring`, `inst.decoy`, `inst.k`, and `inst.G` all behave identically."""
    params = small_params(N, seed, amount_ratio, background_density,
                          n_decoys=n_decoys, decoy_frac=decoy_frac,
                          typology=typology)
    toy = generate(seed=seed, params=params)
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=epsilon, normalize=True, norm=norm)
    W = weight_matrix(Gp, N)
    W_anom = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
    ring = {a for a, l in toy.labels.items() if l == 1}
    decoy = {a for a, kk in toy.pattern_of.items() if kk == "legit_community"}
    return Instance(toy=toy, G=G, Gp=Gp, W=W, ring=ring, decoy=decoy,
                    k=len(ring), W_anom=W_anom, p=p)


def amount_bands(N: int, typology: str = "scatter_gather",
                 amount_ratio: float = 2.0,
                 honest_amount: tuple = (1.0, 10.0)) -> dict:
    """The amount bands small_params uses for one (N, typology), for reporting.
    `edge_band` is the per-edge illicit band (lo, hi); for scatter-gather the
    planted parameter is the per-source total `source_out`."""
    k = ring_size(N)
    lo, hi = amount_band(amount_ratio, honest_amount)
    out = {"N": N, "typology": typology, "k": k, "amount_ratio": amount_ratio,
           "honest_band": tuple(honest_amount), "edge_band": (lo, hi),
           "decoy_band": (lo, hi)}
    if typology == "scatter_gather":
        n_sources, n_mules, n_dests = _scatter_split(k)
        out.update(shape=f"{n_sources} sources, {n_mules} mules, {n_dests} dests",
                   source_out=(lo * n_mules, hi * n_mules))
    elif typology == "long_cycle":
        out.update(shape=f"cycle of {k}")
    elif typology == "mixing_pool":
        out.update(shape=f"pool of {k}, density 0.9")
    else:
        raise ValueError(f"unknown typology {typology!r}")
    return out


# ---------------------------------------------------------------------------
def audit(Ns=(16, 18, 20, 24, 28, 32), seeds=(100, 101, 102), max_combos=5e6):
    """Structural audit. Fails loudly if any instance is degenerate: ring not a
    minority, empty objective matrix, or a k that does not equal ring_size(N)."""
    import pandas as pd
    rows = []
    for N in Ns:
        k = ring_size(N)
        combos = math.comb(N, k)
        edges, ring_ok, nz = [], True, []
        for s in seeds:
            inst = small_instance(N, s)
            ring_ok &= (inst.k == k)
            Wa = inst.objective("anomaly")
            edges.append(inst.Gp.number_of_edges())
            nz.append(int((np.triu(Wa, 1) > 0).sum()))
        rows.append({
            "N": N, "k": k, "ring_frac": k / N, "decoy": decoy_size(N),
            "n_combos": combos, "tractable": combos <= max_combos,
            "gp_edges_mean": float(np.mean(edges)),
            "anom_nonzero_pairs_mean": float(np.mean(nz)),
            "k_consistent": bool(ring_ok),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import pandas as pd
    df = audit()
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.to_string(index=False))
    bad = df[(df["ring_frac"] > 0.45) | (~df["k_consistent"])
             | (df["anom_nonzero_pairs_mean"] < 10)]
    if len(bad):
        print("\nDEGENERATE INSTANCES -- do not run E2.10 on these N:")
        print(bad.to_string(index=False))
    else:
        print("\naudit passed: ring is a minority, k is consistent, "
              "objective matrices are non-trivial")
    print(f"\nE2.10 usable N (tractable brute force): "
          f"{sorted(df.loc[df['tractable'], 'N'])}")