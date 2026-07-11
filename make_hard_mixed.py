"""E6 -- harder mixed instances (overlapping communities, multiple rings).

The standard 36-cell grid plants one recoverable ring-set plus honest decoys in a
clean scene. The mixed family makes the scene ambiguous: two scatter-gather rings,
a smurf fan, a mixing pool, a long cycle (the documented blind spot), and >=2 dense
honest communities, with a controlled fraction of edges bridging one ring to one
community so roles are not cleanly separable. The point it reinforces is that no
single density objective sees every typology at once.

Why this file re-implements the orchestrator
--------------------------------------------
The stock generator assigns planted blocks in a dict keyed by ``spec.kind``
(data_generator._assign_accounts), so a SECOND block of the same kind -- a second
ScatterGather, or the 2nd/3rd LegitCommunity -- overwrites the first and never gets
its edges planted. The mixed family needs several same-kind blocks, so this module
uses an index-keyed assignment (`_assign_blocks`) and its own orchestrator
(`_generate_mixed`) that reuses the stock *pure planters* unchanged. data_generator
and benchmark are left untouched, so the standard E1 grid is byte-identical.

Contract (consumed by benchmark_run.py --instance-family mixed)
--------------------------------------------------------------
mixed_cells() -> list[MixedCell] : the cells, each exposing .amount_ratio /
    .background_density / .n_decoys (read by run_cell and plot_phase_diagram) plus
    .n_rings / .overlap_frac (read here).
make_mixed_instance(cell, seed) -> benchmark.Instance : same Instance type the
    standard path returns (.objective / .k / .ring / .decoy / .G / .toy / .Gp).
topology_recall_breakdown(df, cells, seeds) -> (long_df, pivot) : per-typology
    recall from the in-memory results frame (needs the 'S' column).

Usage
-----
# generator smoke test (build one instance, print composition; no solve)
python make_hard_mixed.py
# full E6 run is driven from benchmark_run:
python benchmark_run.py --full --instance-family mixed --nseeds 20
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import pandas as pd

# stock typology specs + PURE planters and background/camouflage/assembly helpers.
# The planters are reused verbatim; only the block-assignment step is replaced so
# same-kind blocks are all planted (the stock dict-keyed step drops duplicates).
from data_generator import (
    ScatterGather, SmurfFan, MixingPool, LongCycle, LegitCommunity,
    GenParams, Toy, amount_band,
    _PLANTERS, _honest_background, _plant_camouflage, _assemble,
)
from benchmark import Instance, EPSILON, NORM, AMOUNT_RATIOS
from to_network import build_network
from graph import build_gprime, weight_matrix
from anomaly import build_anomaly_matrix


# ---------------------------------------------------------------------------
# 0. FAMILY CONSTANTS (fixed; only amount_ratio and n_decoys vary across cells)
# ---------------------------------------------------------------------------
MIXED_N = 150            # larger budget: 2 rings + fan + pool + cycle + decoys
MIXED_DENSITY = 0.10     # background density held fixed for the family
MIXED_CAMO = 0.30        # camouflage fraction (matches the standard grid)
MIXED_OVERLAP = 0.30     # fraction of ring accounts bridged to a community
CYCLE_LEN = 12           # a longer chain than the unit-test cycle (10)
DECOY_SIZE = 6
N_DECOYS_LEVELS = (2, 3)  # >=2 communities always (the family's paneling axis)


# ---------------------------------------------------------------------------
# 1. CELL + PATTERN SET ------------------------------------------------------
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MixedCell:
    """A mixed-family grid cell. Carries the three axis fields run_cell and
    plot_phase_diagram read (amount_ratio / background_density / n_decoys) plus the
    two mixed-only knobs make_mixed_instance reads (n_rings / overlap_frac)."""
    amount_ratio: float
    background_density: float
    n_decoys: int
    n_rings: int = 2
    overlap_frac: float = MIXED_OVERLAP

    def params(self, seed: int) -> GenParams:
        return GenParams(
            N=MIXED_N, noise_rate=self.background_density,
            honest_amount=(1.0, 10.0), camouflage_frac=MIXED_CAMO,
            patterns=mixed_patterns(self.amount_ratio, self.n_decoys,
                                    self.n_rings),
            seed=seed)


def mixed_patterns(amount_ratio: float, n_decoys: int, n_rings: int = 2,
                   honest_amount: tuple = (1.0, 10.0)) -> list:
    """The mixed illicit + decoy pattern list. `n_rings` scatter-gather rings, one
    smurf fan, one mixing pool, one long cycle (blind spot), and `n_decoys` dense
    honest communities -- all sharing the same amount band, so magnitude is
    uninformative and only flow structure separates suspicious from legitimate."""
    lo, hi = amount_band(amount_ratio, honest_amount)
    n_mules = 6
    patterns = []
    for _ in range(max(1, n_rings)):
        patterns.append(ScatterGather(n_sources=4, n_mules=n_mules, n_dests=3,
                                      source_out=(lo * n_mules, hi * n_mules),
                                      skim=0.05))
    patterns.append(SmurfFan(n_smurfs=8, n_outlets=2, amount=(lo, hi), skim=0.05))
    patterns.append(MixingPool(n_accounts=6, amount=(lo, hi), density=0.9))
    patterns.append(LongCycle(n_accounts=CYCLE_LEN, amount=(lo, hi)))
    for _ in range(max(0, n_decoys)):
        patterns.append(LegitCommunity(n_accounts=DECOY_SIZE, amount=(lo, hi),
                                       density=0.9))
    return patterns


def mixed_cells():
    """All mixed-family cells: amount_ratio x n_decoys, at fixed density and
    overlap. Paneled on n_decoys in {2,3}, x-axis amount_ratio -- so the existing
    benchmark_run.plot_phase_diagram renders fig_phase_mixed_recall unchanged."""
    return [MixedCell(amount_ratio=r, background_density=MIXED_DENSITY,
                      n_decoys=nd, n_rings=2, overlap_frac=MIXED_OVERLAP)
            for r, nd in itertools.product(AMOUNT_RATIOS, N_DECOYS_LEVELS)]


# ---------------------------------------------------------------------------
# 2. INDEX-KEYED ORCHESTRATOR (duplicate-kind safe) -------------------------
# ---------------------------------------------------------------------------
def _assign_blocks(params: GenParams, rng):
    """Disjoint account IDs per pattern, returned as an ORDERED LIST of
    (spec, block) -- not a dict keyed by kind. This is the one change from the
    stock generator: same-kind blocks (two rings, several communities) are all
    retained and therefore all planted."""
    ids = rng.permutation(params.N)
    roles = {int(a): "honest" for a in range(params.N)}
    pattern_of = {int(a): "honest" for a in range(params.N)}
    cursor = 0
    blocks = []
    for spec in params.patterns:
        n = spec.size
        block = [int(ids[cursor + i]) for i in range(n)]
        cursor += n
        for a in block:
            pattern_of[a] = spec.kind
        blocks.append((spec, block))
    return roles, pattern_of, blocks


def _wire_overlap(blocks, params: GenParams, overlap_frac: float, rng) -> list:
    """Bridge one scatter-gather ring to one honest community with balanced legs in
    the HONEST amount band. This creates partial ring/community edge overlap and
    role ambiguity (community accounts now transact with a ring) WITHOUT relabelling
    anyone -- ground truth stays clean. Each ring account bridges with probability
    overlap_frac; a bridge is one out leg (ring -> community) and one in leg."""
    if overlap_frac <= 0:
        return []
    ring_block = next((b for s, b in blocks if s.kind == "scatter_gather"), None)
    comm_block = next((b for s, b in blocks if s.kind == "legit_community"), None)
    if not ring_block or not comm_block:
        return []
    lo, hi = params.honest_amount
    comm = np.asarray(comm_block)
    rows = []
    for a in ring_block:
        if rng.random() < overlap_frac:
            c = int(rng.choice(comm))
            rows.append((a, c, float(rng.uniform(lo, hi))))   # ring -> community
            rows.append((c, a, float(rng.uniform(lo, hi))))   # community -> ring
    return rows


def _generate_mixed(seed: int, params: GenParams, overlap_frac: float) -> Toy:
    """Mixed-family analogue of data_generator.generate: plant every block
    (duplicates included), bridge one ring to one community, add honest background
    and camouflage, assemble. Labels come from pattern_of exactly as in the stock
    generator; the bridge edges never relabel."""
    params.seed = seed
    rng = np.random.default_rng(seed)

    roles, pattern_of, blocks = _assign_blocks(params, rng)
    illicit_rows = []
    for spec, block in blocks:
        illicit_rows += _PLANTERS[spec.kind](spec, block, roles, rng)

    honest_rows = _honest_background(params, rng)

    illicit_kinds = {p.kind for p in params.patterns if getattr(p, "illicit", True)}
    labels = {a: (1 if pattern_of[a] in illicit_kinds else 0) for a in pattern_of}

    overlap_rows = _wire_overlap(blocks, params, overlap_frac, rng)

    illicit_accts = [a for a, v in labels.items() if v == 1]
    honest_accts = [a for a, v in labels.items() if v == 0]
    camo_rows = _plant_camouflage(params, illicit_accts, honest_accts, rng)

    txns = _assemble(honest_rows + camo_rows + overlap_rows, illicit_rows, rng)
    return Toy(transactions=txns, labels=labels, roles=roles,
               pattern_of=pattern_of, params=params)


# ---------------------------------------------------------------------------
# 3. INSTANCE BUILDER (the run_grid entry point) ----------------------------
# ---------------------------------------------------------------------------
def make_mixed_instance(cell: MixedCell, seed: int, epsilon: float = EPSILON,
                        norm: str = NORM, p: float = 2.0) -> Instance:
    """Build one labelled mixed instance with the frozen robust preprocessing.
    Mirrors benchmark.make_instance exactly except for the richer generation; the
    returned Instance is the same type the standard path returns, so run_method /
    run_cell / run_grid consume it with no changes."""
    params = cell.params(seed)
    toy = _generate_mixed(seed, params, cell.overlap_frac)
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=epsilon, normalize=True, norm=norm)
    N = toy.params.N
    W = weight_matrix(Gp, N)
    W_anom = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
    ring = {a for a, l in toy.labels.items() if l == 1}
    decoy = {a for a, kk in toy.pattern_of.items() if kk == "legit_community"}
    return Instance(toy=toy, G=G, Gp=Gp, W=W, ring=ring, decoy=decoy,
                    k=len(ring), W_anom=W_anom, p=p)


# ---------------------------------------------------------------------------
# 4. PER-TYPOLOGY RECALL BREAKDOWN ------------------------------------------
# ---------------------------------------------------------------------------
def topology_recall_breakdown(df: pd.DataFrame, cells, seeds,
                              objective: str = "anomaly"):
    """Per-typology recall for the mixed family. `df` is the in-memory results
    frame from run_grid and MUST still carry the 'S' column (the selected set per
    method x cell x seed). For each (cell, seed) the instance is rebuilt to recover
    pattern_of; recall for a typology is |S & typology_accounts| / |typology_accounts|.
    Returns (long_df, pivot). For legit_community the value is the fraction of decoy
    accounts a method wrongly selected -- a decoy-capture rate, not a recall.

    Rebuilding is deterministic in (cell, seed), so the pattern_of recovered here is
    identical to the one the solved instance used. run_method is left untouched."""
    if "S" not in df.columns:
        raise ValueError("topology_recall_breakdown needs the 'S' column; call it "
                         "on the in-memory run_grid frame before dropping 'S'.")
    rows = []
    for cell in cells:
        for seed in seeds:
            inst = make_mixed_instance(cell, seed)
            pof = inst.toy.pattern_of
            kinds = sorted({k for k in pof.values() if k != "honest"})
            kind_accts = {k: {a for a, kk in pof.items() if kk == k} for k in kinds}
            sub = df[(df["amount_ratio"] == cell.amount_ratio)
                     & (df["background_density"] == cell.background_density)
                     & (df["n_decoys"] == cell.n_decoys)
                     & (df["seed"] == seed)]
            for _, r in sub.iterrows():
                S = set(r["S"]) if isinstance(r["S"], (list, set, tuple)) else set()
                for k, accts in kind_accts.items():
                    rec = len(S & accts) / len(accts) if accts else float("nan")
                    rows.append({
                        "method": r["method"], "typology": k,
                        "illicit": k != "legit_community",
                        "amount_ratio": cell.amount_ratio,
                        "n_decoys": cell.n_decoys, "seed": seed, "recall": rec,
                    })
    long_df = pd.DataFrame(rows)
    pivot = (long_df.groupby(["method", "typology"])["recall"].mean()
             .reset_index()
             .pivot(index="method", columns="typology", values="recall"))
    return long_df, pivot


# ---------------------------------------------------------------------------
# 5. GENERATOR SMOKE TEST ----------------------------------------------------
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--amount-ratio", dest="amount_ratio", type=float, default=2.0)
    ap.add_argument("--n-decoys", dest="n_decoys", type=int, default=2)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    cell = MixedCell(amount_ratio=args.amount_ratio,
                     background_density=MIXED_DENSITY,
                     n_decoys=args.n_decoys)
    inst = make_mixed_instance(cell, args.seed)
    toy = inst.toy

    # count PLANTED internal edges per kind -> proves duplicate-kind blocks planted
    kind_of = toy.pattern_of
    internal = {}
    for r in toy.transactions.itertuples(index=False):
        ks, kd = kind_of.get(int(r.src)), kind_of.get(int(r.dst))
        if ks == kd and ks != "honest":
            internal[ks] = internal.get(ks, 0) + 1

    print(f"MixedCell(amount_ratio={cell.amount_ratio:g}, "
          f"density={cell.background_density:g}, n_decoys={cell.n_decoys}, "
          f"n_rings={cell.n_rings}, overlap_frac={cell.overlap_frac:g})")
    print(f"N={toy.params.N}  transactions={len(toy.transactions)}  "
          f"k=|ring|={inst.k}  |decoy|={len(inst.decoy)}")
    print("planted accounts + internal edges per kind:")
    counts = {}
    for a, kk in kind_of.items():
        if kk != "honest":
            counts[kk] = counts.get(kk, 0) + 1
    for kk in sorted(counts):
        tag = " [decoy/honest]" if kk == "legit_community" else " [illicit]"
        print(f"  {kk:<16} {counts[kk]:>3} accts   "
              f"{internal.get(kk, 0):>4} internal edges{tag}")
    n_scatter = counts.get("scatter_gather", 0)
    expect = cell.n_rings * ScatterGather().size
    print(f"\nduplicate-kind check: scatter_gather has {n_scatter} accts "
          f"(expected {expect} for {cell.n_rings} rings) -> "
          f"{'OK' if n_scatter == expect else 'MISMATCH'}")