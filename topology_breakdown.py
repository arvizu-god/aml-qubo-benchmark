"""Per-topology recall: complementary blind spots across methods.

Functions
---------
hard_instance(seed, amount_ratio, ...) -> tuple : one hard labelled instance with all
    typologies (cycle on).
per_topology_recall(seeds, methods, ...) -> pd.DataFrame : recall per planted topology
    per method, over seeds.
recall_matrix(df) -> pd.DataFrame : method x topology recall pivot.
plot_topology_breakdown(df, path) -> None : per-topology recall figure.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from data_generator import generate, hard_benchmark
from to_network import build_network
from graph import build_gprime
from anomaly import build_anomaly_matrix
from qubo import signal_alpha
from solvers import solve

TOPOLOGY_ORDER = ["mixing_pool", "scatter_gather", "smurf_fan", "long_cycle"]
TOPOLOGY_KIND = {"mixing_pool": "clique (dense)",
                 "scatter_gather": "layered fan",
                 "smurf_fan": "aggregation star",
                 "long_cycle": "cycle (sparse)"}


def hard_instance(seed: int, amount_ratio: float = 4.0,
                  background_density: float = 0.10, n_decoys: int = 1,
                  include_cycle: bool = True, objective: str = "anomaly"):
    """One labelled hard instance carrying all four illicit typologies (cycle on)
    plus an honest dense decoy, on the anomaly objective by default."""
    p = hard_benchmark(amount_ratio=amount_ratio,
                       background_density=background_density,
                       n_decoys=n_decoys, include_cycle=include_cycle, seed=seed)
    toy = generate(seed=seed, params=p)
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=0.05, normalize=True, norm="robust")
    N = toy.params.N
    if objective == "raw":
        from graph import weight_matrix
        W = weight_matrix(Gp, N)
    else:
        W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=2.0)
    ring = {a for a, l in toy.labels.items() if l == 1}
    pats = {kind: set(v) for kind, v in toy.accounts_by_pattern.items()
            if kind not in ("honest", "legit_community")}
    return W, ring, pats, G, toy


def per_topology_recall(seeds=range(100, 105),
                        methods=("milp", "sa", "flowscope"),
                        objective="anomaly", milp_time_limit: float = 15.0,
                        reads: int = 400, sweeps: int = 2500) -> pd.DataFrame:
    """Recall of each method on EACH planted typology, averaged over seeds. k is
    the total illicit count (every method gets the same budget). MILP and SA are
    both densest-k (exact vs annealed) so their agreement isolates 'solver' from
    'objective'; FlowScope is the flow contrast."""
    acc: dict = {}
    for seed in seeds:
        W, ring, pats, G, _ = hard_instance(seed, objective=objective)
        k = len(ring)
        a = signal_alpha(W, k)
        for m in methods:
            if m == "milp":
                res = solve("milp", W, k, time_limit=milp_time_limit)
            elif m == "sa":
                res = solve("sa", W, k, num_reads=reads, num_sweeps=sweeps, seed=seed)
            elif m == "orbit":
                res = solve("orbit", W, k, full_sweeps=sweeps)
            elif m == "flowscope":
                res = solve("flowscope", W, k, G=G)
            else:
                res = solve(m, W, k)
            S = set(res.S)
            for kind, accts in pats.items():
                rec = len(S & accts) / len(accts) if accts else 0.0
                acc.setdefault((m, kind), []).append(rec)
            acc.setdefault((m, "OVERALL"), []).append(len(S & ring) / len(ring))

    rows = []
    for (m, kind), v in acc.items():
        rows.append({"method": m, "topology": kind,
                     "recall_mean": float(np.mean(v)),
                     "recall_std": float(np.std(v)), "n_seeds": len(v)})
    df = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(TOPOLOGY_ORDER + ["OVERALL"])}
    df["_o"] = df["topology"].map(lambda t: order.get(t, 9))
    return df.sort_values(["method", "_o"]).drop(columns="_o").reset_index(drop=True)


def recall_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """method x topology recall table (means), columns in density order."""
    piv = df.pivot(index="method", columns="topology", values="recall_mean")
    cols = [c for c in TOPOLOGY_ORDER + ["OVERALL"] if c in piv.columns]
    return piv[cols].round(2)


def plot_topology_breakdown(df: pd.DataFrame, path=None):
    """Grouped bars: x = typology (density-ordered), one bar per method. Shows the
    density methods' monotone fall-off with sparsity and FlowScope's opposite
    profile -- the complementary blind spots."""
    import matplotlib.pyplot as plt
    topos = [t for t in TOPOLOGY_ORDER if t in df["topology"].unique()]
    methods = list(dict.fromkeys(df["method"]))
    x = np.arange(len(topos)); w = 0.8 / max(len(methods), 1)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("topology")
        means = [sub.loc[t, "recall_mean"] if t in sub.index else 0 for t in topos]
        errs = [sub.loc[t, "recall_std"] if t in sub.index else 0 for t in topos]
        ax.bar(x + i * w, means, w, yerr=errs, capsize=3, label=m,
               color=cmap(i % 10))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"{t}\n({TOPOLOGY_KIND[t]})" for t in topos], fontsize=9)
    ax.set_ylabel("recall"); ax.set_ylim(0, 1.05)
    ax.set_title("Per-typology recall: detection is typology-dependent, no objective wins all\n"
                 "FlowScope owns the clique and cycle (flow-structured); density/degree methods "
                 "own the fan\n(hub-structured); all weak on the star; the QUBO annealer wins no typology",
                 fontsize=9.8)
    ax.legend(frameon=False, ncol=len(methods))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nseeds", type=int, default=5)
    ap.add_argument("--objective", default="anomaly", choices=["anomaly", "raw"])
    args = ap.parse_args()
    seeds = range(100, 100 + args.nseeds)
    # baselines (topk_degree, greedy) added alongside the densest-k QUBO methods
    # (milp exact, sa annealed) and the flow contrast (flowscope), so the
    # per-typology table also shows sa failing to beat the trivial baseline
    # within each typology, not just in aggregate.
    methods = ("topk_degree", "greedy", "milp", "sa", "flowscope")

    df = per_topology_recall(seeds=seeds, methods=methods, objective=args.objective)
    df.to_csv("topology_breakdown.csv", index=False)
    print(recall_matrix(df).to_string())
    plot_topology_breakdown(df, "fig_topology_breakdown.png")
    print("\nwrote topology_breakdown.csv, fig_topology_breakdown.png")