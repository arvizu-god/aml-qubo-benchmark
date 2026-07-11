"""Directed transaction graph G with per-account flow metrics.

Functions
---------
build_network(transactions, labels, roles, pattern_of) -> nx.DiGraph :
    in: edge list (src,dst,amount) + label/role/pattern dicts; out: directed G with
    node attributes (label, role, pattern) and annotated in/out/through flow.
flow_table(G, sort_by, ...) -> pd.DataFrame : per-account flow metrics table.
draw_flow_network(G, ...) -> None : render G coloured by label/role.
draw_ring_layers(G, ...) -> None : render a ring as source/middle/destination layers.
"""

from __future__ import annotations
import networkx as nx
import pandas as pd


# ---------------------------------------------------------------------------
# 1. BUILD -- aggregate transactions into FlowScope's weighted digraph.
# ---------------------------------------------------------------------------
def build_network(transactions: pd.DataFrame,
                  labels: dict | None = None,
                  roles: dict | None = None,
                  pattern_of: dict | None = None) -> nx.DiGraph:
    """(src, dst, amount) rows -> directed graph with e_ij = total money i->j.

    Multiple transactions between the same pair are summed onto one edge, as
    FlowScope's e_ij is the total amount on the edge. Ground-truth labels/roles
    (from the generator) are attached as node attributes for evaluation/plots.
    """
    agg = (transactions.groupby(["src", "dst"], as_index=False)["amount"]
                       .sum())

    G = nx.DiGraph()
    accounts = set(transactions["src"]).union(transactions["dst"])
    if labels is not None:
        accounts |= set(labels)
    G.add_nodes_from(int(a) for a in accounts)
    for r in agg.itertuples(index=False):
        G.add_edge(int(r.src), int(r.dst), amount=float(r.amount))

    _annotate_flow(G)
    if labels is not None:
        nx.set_node_attributes(
            G, {int(a): int(v) for a, v in labels.items()}, "label")
    if roles is not None:
        nx.set_node_attributes(
            G, {int(a): v for a, v in roles.items()}, "role")
    if pattern_of is not None:
        nx.set_node_attributes(
            G, {int(a): v for a, v in pattern_of.items()}, "pattern")
    return G


def _annotate_flow(G: nx.DiGraph) -> None:
    """Attach in/out weight and FlowScope f, q, imbalance to every node."""
    for v in G.nodes:
        d_in = sum(G[u][v]["amount"] for u in G.predecessors(v))
        d_out = sum(G[v][w]["amount"] for w in G.successors(v))
        G.nodes[v].update(
            in_weight=d_in,
            out_weight=d_out,
            f=min(d_in, d_out),        # FlowScope f_i: pass-through capacity
            q=max(d_in, d_out),        # FlowScope q_i
            imbalance=max(d_in, d_out) - min(d_in, d_out),
            net=d_out - d_in,          # >0 net sender, <0 net receiver
        )


# ---------------------------------------------------------------------------
# 2. INSPECT -- per-account flow table (mules float to the top by f).
# ---------------------------------------------------------------------------
def flow_table(G: nx.DiGraph, sort_by: str = "f",
               top: int | None = None) -> pd.DataFrame:
    rows = [{
        "account": v,
        "role": d.get("role"),
        "label": d.get("label"),
        "in_weight": round(d["in_weight"], 1),
        "out_weight": round(d["out_weight"], 1),
        "f": round(d["f"], 1),
        "q": round(d["q"], 1),
        "imbalance": round(d["imbalance"], 1),
    } for v, d in G.nodes(data=True)]
    t = pd.DataFrame(rows).sort_values(sort_by, ascending=False)
    return t.head(top).reset_index(drop=True) if top else t.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. VISUALISE -- full network (ring embedded in noise).
# ---------------------------------------------------------------------------
_PALETTE = {"honest": "#c9c9c9", "source": "#d62728",
            "mule": "#ff7f0e", "dest": "#7b3fbf",
            "pool": "#1f9e89", "smurf": "#3b7dd8", "collector": "#08306b",
            "outlet": "#6baed6", "cycle": "#8c564b", None: "#1f77b4"}


def draw_flow_network(G: nx.DiGraph, seed: int = 0, label_ring: bool = True,
                      figsize=(12, 9), path: str | None = None):
    """Spring layout of the whole graph. Node colour = role, node SIZE = f
    (pass-through capacity), so mules dominate. Ring transfers are drawn thick
    and coloured by amount; honest noise is faint. Ring transactions are
    labelled with their amount (labelling all ~1000 honest micro-transfers
    would be unreadable, so we label the laundering flow -- the analytically
    relevant transactions, in FlowScope's edge-amount spirit).
    """
    import matplotlib.pyplot as plt

    ring = {v for v, d in G.nodes(data=True) if d.get("label") == 1}
    fmax = max((d["f"] for _, d in G.nodes(data=True)), default=1.0) or 1.0
    pos = nx.spring_layout(G, seed=seed, k=1.6 / (G.number_of_nodes() ** 0.5))

    node_size = [60 + 900 * (G.nodes[v]["f"] / fmax) for v in G.nodes]
    node_color = [_PALETTE.get(G.nodes[v].get("role")) for v in G.nodes]

    ring_edges, honest_edges = [], []
    for u, v in G.edges:
        (ring_edges if u in ring and v in ring else honest_edges).append((u, v))
    amax = max((G[u][v]["amount"] for u, v in ring_edges), default=1.0) or 1.0

    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_edges(G, pos, edgelist=honest_edges, edge_color="#dddddd",
                           width=0.4, alpha=0.4, arrows=False, ax=ax)
    nx.draw_networkx_edges(
        G, pos, edgelist=ring_edges,
        width=[1.0 + 5.0 * G[u][v]["amount"] / amax for u, v in ring_edges],
        edge_color=[G[u][v]["amount"] for u, v in ring_edges],
        edge_cmap=plt.cm.autumn_r, arrows=True, arrowsize=9,
        connectionstyle="arc3,rad=0.05", ax=ax)
    nx.draw_networkx_nodes(G, pos, node_size=node_size, node_color=node_color,
                           edgecolors="white", linewidths=0.5, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=6, font_color="#333333", ax=ax)

    if label_ring:
        elabels = {(u, v): f"{G[u][v]['amount']:.0f}" for u, v in ring_edges}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=elabels, font_size=6,
                                     bbox=dict(boxstyle="round,pad=0.1",
                                               fc="white", ec="none", alpha=0.7),
                                     ax=ax)

    handles = [plt.Line2D([0], [0], marker="o", color="w", label=r,
                          markerfacecolor=c, markersize=9)
               for r, c in (("source", _PALETTE["source"]),
                            ("mule", _PALETTE["mule"]),
                            ("dest", _PALETTE["dest"]),
                            ("honest", _PALETTE["honest"]))]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Transfer network: {G.number_of_nodes()} accounts, "
                 f"{G.number_of_edges()} edges  (node size = pass-through f)")
    ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 4. VISUALISE -- clean source -> mule -> dest layered view of the ring only.
# ---------------------------------------------------------------------------
def draw_ring_layers(G: nx.DiGraph, figsize=(10, 6), path: str | None = None):
    """Multipartite A -> M -> C layout of the planted ring, every laundering
    transaction labelled. Makes FlowScope's tripartite structure explicit."""
    import matplotlib.pyplot as plt

    ring = [v for v, d in G.nodes(data=True) if d.get("label") == 1]
    R = G.subgraph(ring).copy()
    layer = {"source": 0, "mule": 1, "dest": 2}
    for v in R.nodes:
        R.nodes[v]["layer"] = layer.get(R.nodes[v].get("role"), 1)
    pos = nx.multipartite_layout(R, subset_key="layer")

    node_color = [_PALETTE.get(R.nodes[v].get("role")) for v in R.nodes]
    amax = max((d["amount"] for *_, d in R.edges(data=True)), default=1.0) or 1.0

    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_edges(
        R, pos, width=[1.0 + 5.0 * d["amount"] / amax for *_, d in R.edges(data=True)],
        edge_color=[d["amount"] for *_, d in R.edges(data=True)],
        edge_cmap=plt.cm.autumn_r, arrows=True, arrowsize=12, ax=ax)
    nx.draw_networkx_nodes(R, pos, node_size=700, node_color=node_color,
                           edgecolors="white", linewidths=1.0, ax=ax)
    nx.draw_networkx_labels(R, pos, font_size=8, font_color="white", ax=ax)
    nx.draw_networkx_edge_labels(
        R, pos, edge_labels={(u, v): f"{d['amount']:.0f}"
                             for u, v, d in R.edges(data=True)},
        font_size=7, ax=ax)
    for x, name in ((min(p[0] for p in pos.values()), "sources (A)"),
                    (0, "mules (M)"),
                    (max(p[0] for p in pos.values()), "destinations (C)")):
        ax.text(x, 1.15, name, ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Planted laundering ring: source -> mule -> destination flow")
    ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig