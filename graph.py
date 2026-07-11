"""Flow-aware undirected graph G' and its weight matrix.

G' edge weight between two accounts combines direct transfers and two-step
pass-through min-flow through shared intermediaries; weights are normalized and
edges below a prune threshold are dropped.

Functions
---------
build_gprime(G, epsilon, normalize, norm) -> nx.Graph :
    in: directed G, prune threshold, normalization scheme ('robust'|'global_max');
    out: undirected weighted G'.
weight_matrix(Gp, n) -> np.ndarray : dense symmetric (n,n) weight matrix W from G'.
gprime_report(Gp) -> None : print edge/weight summary of G'.
draw_raw_vs_gprime(G, Gp, ...) -> None : side-by-side raw vs flow-aware render.
draw_solution(Gp, S, ...) -> None : render G' with a selected set S highlighted.
"""

from __future__ import annotations
import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# 1. BUILD G' ----------------------------------------------------------------
# ---------------------------------------------------------------------------
def build_gprime(G: nx.DiGraph, epsilon: float = 0.0,
                 w_direct: float = 1.0, w_pass: float = 1.0,
                 normalize: bool = False, norm: str = "global_max",
                 pct: float = 99.0) -> nx.Graph:
    """Directed transfer graph G -> undirected flow-aware graph G'."""
    e = {(u, v): d["amount"] for u, v, d in G.edges(data=True)}
    W: dict[tuple, float] = {}

    def add(a, c, val):
        if a == c or val <= 0:
            return
        key = (a, c) if a < c else (c, a)
        W[key] = W.get(key, 0.0) + val

    # direct term (symmetric)
    for (u, v), amt in e.items():
        add(u, v, w_direct * amt)

    # two-step pass-through: for each intermediary m, pair its in- and out-legs.
    # Summing over every m makes both a->m->c and c->m->a contributions appear,
    # so the undirected weight already captures flow in both directions.
    for m in G.nodes:
        ins = [(u, e[(u, m)]) for u in G.predecessors(m)]
        outs = [(w, e[(m, w)]) for w in G.successors(m)]
        for a, w_am in ins:
            for c, w_mc in outs:
                add(a, c, w_pass * min(w_am, w_mc))

    Gp = nx.Graph()
    Gp.add_nodes_from(G.nodes(data=True))   # carry over label / role / f ...
    for (a, c), wt in W.items():
        Gp.add_edge(a, c, weight=wt)

    if normalize and Gp.number_of_edges():
        w = np.array([d["weight"] for *_, d in Gp.edges(data=True)], dtype=float)
        if norm == "global_max":
            # LEAKY legacy scheme: one huge block crushes honest edges below eps.
            scale = w.max() or 1.0
            wn = w / scale
        elif norm == "robust":
            # log-compress the magnitude gap, then scale by a high percentile
            # (not the single max) and clip -> honest edges keep usable weight.
            wl = np.log1p(w)
            scale = np.percentile(wl, pct) or 1.0
            wn = np.clip(wl / scale, 0.0, 1.0)
        else:
            raise ValueError(f"unknown norm={norm!r}")
        for (*_, d), val in zip(Gp.edges(data=True), wn):
            d["weight"] = float(val)

    if epsilon > 0:
        weak = [(a, c) for a, c, d in Gp.edges(data=True)
                if d["weight"] < epsilon]
        Gp.remove_edges_from(weak)

    return Gp


def weight_matrix(Gp: nx.Graph, n: int) -> np.ndarray:
    """Symmetric N x N weight matrix (accounts indexed 0..n-1) for the QUBO."""
    W = np.zeros((n, n))
    for a, c, d in Gp.edges(data=True):
        W[a, c] = W[c, a] = d["weight"]
    return W


# ---------------------------------------------------------------------------
# 2. DIAGNOSTIC -- confirm ring pairs dominate before trusting G'. -----------
# ---------------------------------------------------------------------------
def gprime_report(Gp: nx.Graph) -> None:
    ring = {v for v, d in Gp.nodes(data=True) if d.get("label") == 1}
    ring_w, honest_w = [], []
    for a, c, d in Gp.edges(data=True):
        (ring_w if a in ring and c in ring else honest_w).append(d["weight"])
    rw = np.array(ring_w) if ring_w else np.array([0.0])
    hw = np.array(honest_w) if honest_w else np.array([0.0])
    print(f"G' edges:                {Gp.number_of_edges()}")
    print(f"ring-internal edges:     {len(ring_w)}")
    print(f"non-ring edges:          {len(honest_w)}")
    print(f"max ring-pair weight:    {rw.max():.1f}" if ring_w else
          "max ring-pair weight:    N/A (no ring-internal edges)")
    if not honest_w:
        # every honest/non-ring edge was pruned -- the leak's own signature.
        print("max non-ring weight:     N/A (all non-ring edges pruned)")
        print("mean ring / mean other:  inf (preprocessing removed all non-ring edges)")
    else:
        print(f"max non-ring weight:     {hw.max():.1f}")
        print(f"mean ring / mean other:  {rw.mean() / hw.mean():.1f}x")


# ---------------------------------------------------------------------------
# 3. SIDE-BY-SIDE VISUALISATION (the high-value report figure) --------------
# ---------------------------------------------------------------------------
_PALETTE = {"honest": "#c9c9c9", "source": "#d62728",
            "mule": "#ff7f0e", "dest": "#7b3fbf",
            "pool": "#1f9e89", "smurf": "#3b7dd8", "collector": "#08306b",
            "outlet": "#6baed6", "cycle": "#8c564b", None: "#1f77b4"}


def draw_raw_vs_gprime(G: nx.DiGraph, Gp: nx.Graph, seed: int = 0,
                       figsize=(16, 8), path: str | None = None):
    """Two panels on a SHARED layout: raw directed transfers (left) vs the
    flow-aware G' (right). The ring should change from a few threads lost in
    noise into a dominant bright block."""
    import matplotlib.pyplot as plt

    pos = nx.spring_layout(G.to_undirected(), seed=seed,
                           k=1.6 / (G.number_of_nodes() ** 0.5))
    ring = {v for v, d in G.nodes(data=True) if d.get("label") == 1}
    node_color = [_PALETTE.get(G.nodes[v].get("role")) for v in G.nodes]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=figsize)

    # ---- left: raw directed transaction graph ----
    raw_ring, raw_rest = [], []
    for u, v in G.edges:
        (raw_ring if u in ring and v in ring else raw_rest).append((u, v))
    nx.draw_networkx_edges(G, pos, edgelist=raw_rest, edge_color="#dddddd",
                           width=0.4, alpha=0.4, arrows=False, ax=axL)
    nx.draw_networkx_edges(G, pos, edgelist=raw_ring, edge_color="#d62728",
                           width=1.2, alpha=0.9, arrows=False, ax=axL)
    nx.draw_networkx_nodes(G, pos, node_size=70, node_color=node_color,
                           edgecolors="white", linewidths=0.4, ax=axL)
    axL.set_title(f"Raw transaction graph  ({G.number_of_edges()} directed edges)")
    axL.axis("off")

    # ---- right: flow-aware G' ----
    gp_ring, gp_rest = [], []
    for a, c in Gp.edges:
        (gp_ring if a in ring and c in ring else gp_rest).append((a, c))
    wmax = max((d["weight"] for *_, d in Gp.edges(data=True)), default=1.0) or 1.0
    nx.draw_networkx_edges(Gp, pos, edgelist=gp_rest, edge_color="#bbbbbb",
                           width=[0.3 + 2.0 * Gp[a][c]["weight"] / wmax
                                  for a, c in gp_rest],
                           alpha=0.35, ax=axR)
    nx.draw_networkx_edges(
        Gp, pos, edgelist=gp_ring,
        width=[1.0 + 6.0 * Gp[a][c]["weight"] / wmax for a, c in gp_ring],
        edge_color=[Gp[a][c]["weight"] for a, c in gp_ring],
        edge_cmap=plt.cm.autumn_r, alpha=0.95, ax=axR)
    nx.draw_networkx_nodes(Gp, pos, node_size=70, node_color=node_color,
                           edgecolors="white", linewidths=0.4, ax=axR)
    axR.set_title(f"Flow-aware G'  ({Gp.number_of_edges()} weighted edges, "
                  f"pruned)")
    axR.axis("off")

    handles = [plt.Line2D([0], [0], marker="o", color="w", label=r,
                          markerfacecolor=c, markersize=9)
               for r, c in (("source", _PALETTE["source"]),
                            ("mule", _PALETTE["mule"]),
                            ("dest", _PALETTE["dest"]),
                            ("honest", _PALETTE["honest"]))]
    axR.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 4. VISUALISE THE SOLUTION -- recovered densest-k subgraph vs ground truth. -
# ---------------------------------------------------------------------------
def draw_solution(Gp: nx.Graph, S, seed: int = 0, figsize=(9, 8),
                  path: str | None = None):
    """Highlight the solver's selected set S* on G'. Nodes are coloured by
    confusion class against the planted ring (label==1): true positive,
    false positive, missed; the induced edges of S* are drawn bold."""
    import matplotlib.pyplot as plt

    Sset = set(S)
    ring = {v for v, d in Gp.nodes(data=True) if d.get("label") == 1}
    tp = Sset & ring
    fp = Sset - ring
    fn = ring - Sset
    cls_color = {"tp": "#2ca02c", "fp": "#d62728", "fn": "#ff7f0e",
                 "bg": "#d9d9d9"}

    def klass(v):
        if v in tp:
            return "tp"
        if v in fp:
            return "fp"
        if v in fn:
            return "fn"
        return "bg"

    pos = nx.spring_layout(Gp, seed=seed, k=1.6 / (Gp.number_of_nodes() ** 0.5))
    node_color = [cls_color[klass(v)] for v in Gp.nodes]
    node_size = [220 if v in Sset or v in ring else 50 for v in Gp.nodes]

    induced = [(a, c) for a, c in Gp.edges if a in Sset and c in Sset]
    other = [(a, c) for a, c in Gp.edges if not (a in Sset and c in Sset)]
    wmax = max((d["weight"] for *_, d in Gp.edges(data=True)), default=1.0) or 1.0

    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_edges(Gp, pos, edgelist=other, edge_color="#e5e5e5",
                           width=0.4, alpha=0.4, ax=ax)
    nx.draw_networkx_edges(
        Gp, pos, edgelist=induced,
        width=[1.0 + 5.0 * Gp[a][c]["weight"] / wmax for a, c in induced],
        edge_color="#2ca02c", alpha=0.85, ax=ax)
    nx.draw_networkx_nodes(Gp, pos, node_size=node_size, node_color=node_color,
                           edgecolors="white", linewidths=0.6, ax=ax)
    nx.draw_networkx_labels(
        Gp, pos, labels={v: v for v in (Sset | ring)}, font_size=7, ax=ax)

    handles = [plt.Line2D([0], [0], marker="o", color="w", markersize=10,
                          markerfacecolor=cls_color[c], label=lab)
               for c, lab in (("tp", "true positive (in S* and ring)"),
                              ("fp", "false positive (in S*, not ring)"),
                              ("fn", "missed (in ring, not S*)"))]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Recovered densest-{len(S)} subgraph S*  "
                 f"(TP={len(tp)}, FP={len(fp)}, missed={len(fn)})")
    ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig