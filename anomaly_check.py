"""Acceptance test for the anomaly objective on a decoy instance.

Builds an instance with a legitimate dense community and checks that the anomaly
objective recovers the rings while rejecting the decoy that raw density grabs.

Functions
---------
run(seed, p, gamma, k) -> dict : solve the same instance under raw and anomaly
    objectives. out: dict with raw/anomaly ring recall, decoy-caught counts, and a
    per-block suspiciousness map.
report(seeds, p) -> None : print the raw-vs-anomaly table over seeds.
per_pattern(seed, p, gamma) -> dict : per-typology suspiciousness.
draw_before_after(seed, path) -> None : two-panel raw-pick vs anomaly-pick figure.
"""
from __future__ import annotations
import numpy as np

from data_generator import (GenParams, ScatterGather, SmurfFan, LongCycle,
                            LegitCommunity, generate)
from to_network import build_network
from graph import build_gprime, weight_matrix
from qubo import build_qubo, signal_alpha, selected
from solve import solve_qubo
from anomaly import build_anomaly_matrix, account_volume, induced_suspiciousness


DECOY_PATTERNS = [ScatterGather(), SmurfFan(), LongCycle(),
                  LegitCommunity(n_accounts=8, amount=(300., 600.))]


def _solve(W, k, seed, num_reads=300, num_sweeps=2500):
    a = signal_alpha(W, k)
    ss = solve_qubo(build_qubo(W, k, a), num_reads=num_reads,
                    num_sweeps=num_sweeps, seed=seed)
    return set(selected(ss.first.sample))


def run(seed: int = 0, p: float = 2.0, gamma: float = 1.0,
        k: int | None = None) -> dict:
    toy = generate(seed=seed, params=GenParams(N=100, patterns=DECOY_PATTERNS))
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    N = toy.params.N
    ring = {a for a, l in toy.labels.items() if l == 1}
    decoy = {a for a, p in toy.pattern_of.items() if p == "legit_community"}
    if k is None:
        k = len(ring)

    Gp = build_gprime(G, normalize=True, norm="robust", epsilon=0.05)
    W_raw = weight_matrix(Gp, N)
    W_res = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p, gamma=gamma)

    S_raw = _solve(W_raw, k, seed)
    S_res = _solve(W_res, k, seed)

    def rec(S):
        return len(S & ring) / len(ring) if ring else 0.0

    # per-block suspiciousness under the residual objective
    blocks = {kk: induced_suspiciousness(W_res, a)
              for kk, a in toy.accounts_by_pattern.items() if kk != "honest"}

    return {
        "seed": seed, "k": k,
        "raw_recall": rec(S_raw), "raw_decoy_caught": len(S_raw & decoy),
        "res_recall": rec(S_res), "res_decoy_caught": len(S_res & decoy),
        "decoy_total": len(decoy),
        "block_suspiciousness": blocks,
        "_payload": (toy, G, Gp, W_raw, W_res, S_raw, S_res, ring, decoy),
    }


def report(seeds=(0, 1, 2), p: float = 2.0) -> None:
    print(f"{'seed':>4} | {'RAW recall':>10} {'decoy':>6} | "
          f"{'ANOM recall':>11} {'decoy':>6}")
    print("-" * 52)
    for s in seeds:
        r = run(seed=s, p=p)
        print(f"{s:>4} | {r['raw_recall']:>10.2f} "
              f"{r['raw_decoy_caught']:>3}/{r['decoy_total']:<2} | "
              f"{r['res_recall']:>11.2f} "
              f"{r['res_decoy_caught']:>3}/{r['decoy_total']:<2}")
    print("\nper-block suspiciousness (anomaly objective), seed", seeds[0])
    for kk, v in sorted(run(seed=seeds[0], p=p)["block_suspiciousness"].items(),
                        key=lambda kv: -kv[1]):
        tag = "  <- LEGIT (should be <= 0)" if kk == "legit_community" else ""
        print(f"  {kk:16s} {v:+8.3f}{tag}")


def draw_before_after(seed: int = 0, path: str | None = None):
    """Two panels on a shared layout: raw-density selection (grabs the legit
    decoy) vs anomaly selection (recovers the rings)."""
    import matplotlib.pyplot as plt
    import networkx as nx

    r = run(seed=seed)
    toy, G, Gp, W_raw, W_res, S_raw, S_res, ring, decoy = r["_payload"]
    pos = nx.spring_layout(Gp, seed=seed, k=1.6 / (Gp.number_of_nodes() ** 0.5))

    def panel(ax, S, title):
        tp, fp = S & ring, S - ring
        dec = S & decoy
        color = []
        for v in Gp.nodes:
            if v in dec:
                color.append("#d62728")      # decoy captured (bad)
            elif v in tp:
                color.append("#2ca02c")      # ring recovered (good)
            elif v in fp:
                color.append("#ff7f0e")      # other false positive
            else:
                color.append("#d9d9d9")
        size = [220 if v in S or v in ring else 40 for v in Gp.nodes]
        nx.draw_networkx_edges(Gp, pos, edge_color="#e8e8e8", width=0.4,
                               alpha=0.4, ax=ax)
        nx.draw_networkx_nodes(Gp, pos, node_size=size, node_color=color,
                               edgecolors="white", linewidths=0.5, ax=ax)
        ax.set_title(f"{title}\nring recovered={len(tp)}/{len(ring)}, "
                     f"legit decoy captured={len(dec)}/{len(decoy)}")
        ax.axis("off")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 8))
    panel(axL, S_raw, "Before: raw-density objective")
    panel(axR, S_res, "After: anomaly-normalized objective")
    handles = [plt.Line2D([0], [0], marker="o", color="w", markersize=10,
                          markerfacecolor=c, label=l)
               for c, l in (("#2ca02c", "ring recovered"),
                            ("#d62728", "legit decoy captured"),
                            ("#ff7f0e", "other false positive"))]
    axR.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def per_pattern(seed: int = 0, p: float = 2.0, gamma: float = 1.0) -> None:
    """Focused single extraction at k = each illicit pattern's own size, to
    separate 'can the objective find a real ring' from the multi-ring deflation
    problem and the long-cycle blind spot. The decoy must never be selected."""
    toy = generate(seed=seed, params=GenParams(N=100, patterns=DECOY_PATTERNS))
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    N = toy.params.N
    decoy = {a for a, p in toy.pattern_of.items() if p == "legit_community"}
    Gp = build_gprime(G, normalize=True, norm="robust", epsilon=0.05)
    W_res = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p, gamma=gamma)

    print(f"\nper-pattern single extraction (anomaly objective), seed {seed}")
    print(f"  {'pattern':16s} {'k':>3} {'recall':>7} {'decoy_caught':>13}")
    for kind, accts in toy.accounts_by_pattern.items():
        if kind in ("honest", "legit_community"):
            continue
        block = set(accts)
        S = _solve(W_res, len(block), seed)
        rec = len(S & block) / len(block)
        print(f"  {kind:16s} {len(block):>3} {rec:>7.2f} "
              f"{len(S & decoy):>9}/{len(decoy):<2}")


if __name__ == "__main__":
    report(seeds=(0, 1, 2))
    per_pattern(seed=0)