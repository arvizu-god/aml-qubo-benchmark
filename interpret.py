"""Decode a SampleSet into a shortlist and score it against labels.

Functions
---------
induced_weight(Gp, S) -> float : total internal G' weight of a selected set S.
best_count(ss) -> int : reads at the lowest energy.
interpret_run(ss, Gp, labels, k) -> dict : decode the best feasible sample and
    compute recall/precision/F1/cardinality. in: SampleSet, G', label dict, k.
print_interpretation(r) -> None : pretty-print an interpret_run result.
pattern_densities(Gp, accounts_by_pattern) -> dict : induced weight / weight-per-node
    for each planted typology (structural findability).
per_pattern_recovery(rounds_out, accounts_by_pattern, weight_floor) -> dict :
    per-typology recall over deflation rounds above a weight floor.
"""

from __future__ import annotations
import networkx as nx
import dimod
from qubo import selected


def induced_weight(Gp: nx.Graph, S) -> float:
    """Total G' edge weight inside the selected set (its 'density')."""
    Sset = set(S)
    return sum(d["weight"] for a, c, d in Gp.edges(data=True)
               if a in Sset and c in Sset)


def best_count(ss: dimod.SampleSet) -> int:
    """How many of the reads landed on the lowest energy (a success-rate proxy)."""
    e0 = ss.first.energy
    return int(sum(int(n) for e, n in zip(ss.record.energy, ss.record.num_occurrences)
                   if abs(e - e0) < 1e-6))


def interpret_run(ss: dimod.SampleSet, Gp: nx.Graph, labels: dict,
                  k: int) -> dict:
    best = ss.first
    S = selected(best.sample)
    ring = sorted(a for a, lab in labels.items() if lab == 1)
    hit = set(S) & set(ring)
    return {
        "S_star": S,
        "size": len(S),
        "k": k,
        "cardinality_ok": len(S) == k,
        "recall": len(hit) / len(ring) if ring else 0.0,
        "precision": len(hit) / len(S) if S else 0.0,
        "induced_weight": induced_weight(Gp, S),
        "energy": float(best.energy),
        "reads_at_best": best_count(ss),
        "num_reads": ss.info.get("num_reads"),
        "wall_time_s": ss.info.get("wall_time_s"),
        "true_positives": sorted(hit),
        "missed": sorted(set(ring) - set(S)),
        "false_positives": sorted(set(S) - set(ring)),
    }


def print_interpretation(r: dict) -> None:
    print(f"selected |S*|        : {r['size']}  (k={r['k']}, "
          f"cardinality {'OK' if r['cardinality_ok'] else 'VIOLATED'})")
    print(f"recall               : {r['recall']:.3f}")
    print(f"precision            : {r['precision']:.3f}")
    print(f"induced G' weight    : {r['induced_weight']:.2f}")
    print(f"energy               : {r['energy']:.2f}")
    print(f"reads at best        : {r['reads_at_best']} / {r['num_reads']}")
    if r["wall_time_s"] is not None:
        print(f"wall time            : {r['wall_time_s']*1000:.0f} ms")
    if r["missed"]:
        print(f"missed ring accounts : {r['missed']}")
    if r["false_positives"]:
        print(f"false positives      : {r['false_positives']}")


# ---------------------------------------------------------------------------
# MULTI-PATTERN SCORING (for the co-planted toy + iterative deflation) -------
# ---------------------------------------------------------------------------
def pattern_densities(Gp: nx.Graph, accounts_by_pattern: dict) -> dict:
    """Each planted pattern's own induced G' weight -- the STRUCTURAL findability
    signal. A density objective can only recover a block whose induced weight
    stands above the honest background; the long cycle's near-zero weight (after
    pruning) is why it is unfindable, independent of any solver run."""
    out = {}
    for kind, accts in accounts_by_pattern.items():
        if kind == "honest":
            continue
        out[kind] = {
            "size": len(accts),
            "induced_weight": induced_weight(Gp, accts),
            "density": (induced_weight(Gp, accts) / len(accts)
                        if accts else 0.0),    # weight per account
        }
    return out


def per_pattern_recovery(rounds_out: list, accounts_by_pattern: dict,
                         weight_floor: float = 0.0) -> dict:
    """Recall per planted pattern across deflation rounds. An account is credited
    as RECOVERED only if it was selected in a round whose induced weight clears
    `weight_floor` -- so the long cycle's accounts swept in as zero-weight filler
    do not count as detections. Returns {pattern: {size, recovered, recall}}."""
    recovered = set()
    for rd in rounds_out:
        if rd.get("induced_weight", 0.0) >= weight_floor:
            recovered |= set(rd["S"])
    out = {}
    for kind, accts in accounts_by_pattern.items():
        if kind == "honest":
            continue
        hit = recovered & set(accts)
        out[kind] = {"size": len(accts), "recovered": len(hit),
                     "recall": len(hit) / len(accts) if accts else 0.0}
    return out