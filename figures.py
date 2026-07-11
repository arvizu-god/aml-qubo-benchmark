"""Composite detection figures (pipeline panels and method comparison).

Functions
---------
shared_layout(toy, Gp, seed) -> dict : one node layout reused by every panel.
figure_pipeline(toy, G, Gp, rounds_tagged, pos, ...) -> None : ground-truth ->
    raw -> G' -> per-round -> cumulative detection panels; saves to path.
figure_method_comparison(toy, Gp, method_unions, pos, ...) -> None : one detection
    panel per method (QUBO / MILP / FlowScope) on a shared layout; saves to path.
"""

from __future__ import annotations
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx

PATTERN_COLORS = {
    "scatter_gather": "#d62728", "mixing_pool": "#1f9e89",
    "smurf_fan": "#3b7dd8", "long_cycle": "#8c564b", "honest": "#dddddd",
}
DET = {"tp": "#2ca02c", "missed": "#ff7f0e", "fp": "#d62728", "ignored": "#dddddd"}


def shared_layout(toy, Gp, seed: int = 0) -> dict:
    """One spring layout over ALL accounts (G' edges as the spring structure)."""
    H = nx.Graph()
    H.add_nodes_from(range(toy.params.N))
    H.add_edges_from(Gp.edges())
    return nx.spring_layout(H, seed=seed)


def _save(fig, path):
    if path:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")


def _draw_nodes(ax, pos, nodes, color_of, node_size=70):
    nx.draw_networkx_nodes(
        ax=ax, G=nx.Graph(), pos={v: pos[v] for v in nodes}, nodelist=list(nodes),
        node_color=[color_of[v] for v in nodes], node_size=node_size,
        linewidths=0.3, edgecolors="#444")


def _detection_colors(nodes, selected, target, show_missed):
    """Map each account to a detection colour."""
    selected, target = set(selected), set(target)
    out = {}
    counts = {"tp": 0, "missed": 0, "fp": 0}
    for v in nodes:
        if v in selected and v in target:
            out[v] = DET["tp"]; counts["tp"] += 1
        elif v in selected:
            out[v] = DET["fp"]; counts["fp"] += 1
        elif show_missed and v in target:
            out[v] = DET["missed"]; counts["missed"] += 1
        else:
            out[v] = DET["ignored"]
    return out, counts


def _draw_detection(ax, Gp, pos, nodes, selected, target, title, show_missed):
    selected = set(selected)
    nx.draw_networkx_edges(ax=ax, G=Gp, pos=pos, edge_color="#e6e6e6", width=0.5)
    internal = [(u, v) for u, v in Gp.edges() if u in selected and v in selected]
    if internal:
        nx.draw_networkx_edges(ax=ax, G=Gp, pos=pos, edgelist=internal,
                               edge_color="#2ca02c", width=1.6, alpha=0.7)
    color_of, counts = _detection_colors(nodes, selected, target, show_missed)
    _draw_nodes(ax, pos, nodes, color_of)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    return counts


def _det_legend(ax, with_missed=True):
    handles = [Patch(color=DET["tp"], label="true positive")]
    if with_missed:
        handles.append(Patch(color=DET["missed"], label="missed (illicit)"))
    handles += [Patch(color=DET["fp"], label="false positive"),
                Patch(color=DET["ignored"], label="ignored / honest")]
    ax.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8,
              frameon=False, bbox_to_anchor=(0.5, -0.04))


# ---------------------------------------------------------------------------
def figure_pipeline(toy, G, Gp, rounds_tagged, pos=None, seed: int = 0,
                    floor_frac: float = 0.05, path: str | None = None):
    pos = pos or shared_layout(toy, Gp, seed)
    nodes = list(range(toy.params.N))
    illicit = set(toy.illicit_accounts)

    n_panels = 3 + len(rounds_tagged) + 1            # context + rounds + cumulative
    ncols = 4
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.7 * nrows))
    axes = axes.ravel()

    # 1. ground truth (by planted typology)
    gt = {v: PATTERN_COLORS.get(toy.pattern_of.get(v, "honest"), "#dddddd")
          for v in nodes}
    nx.draw_networkx_edges(ax=axes[0], G=G, pos=pos, edge_color="#d9d9d9",
                           width=0.4, arrowsize=4, alpha=0.5)
    _draw_nodes(axes[0], pos, nodes, gt)
    axes[0].set_title("1. Ground truth (planted typologies)", fontsize=10)
    axes[0].axis("off")
    axes[0].legend(handles=[Patch(color=c, label=k)
                            for k, c in PATTERN_COLORS.items()],
                   loc="lower center", ncol=3, fontsize=7.5, frameon=False,
                   bbox_to_anchor=(0.5, -0.05))

    # 2. raw, unlabelled
    nx.draw_networkx_edges(ax=axes[1], G=G, pos=pos, edge_color="#d9d9d9",
                           width=0.4, arrowsize=4, alpha=0.5)
    _draw_nodes(axes[1], pos, nodes, {v: "#7aa6c2" for v in nodes})
    axes[1].set_title("2. Raw transaction graph", fontsize=10)
    axes[1].axis("off")

    # 3. flow-aware G'
    nx.draw_networkx_edges(ax=axes[2], G=Gp, pos=pos, edge_color="#bdbdbd",
                           width=0.6)
    _draw_nodes(axes[2], pos, nodes, {v: "#7aa6c2" for v in nodes})
    axes[2].set_title("3. Flow-aware G'", fontsize=10)
    axes[2].axis("off")

    # per-round panels: TP / FP of the round's own block (no 'missed')
    floor = floor_frac * rounds_tagged[0]["induced_weight"] if rounds_tagged else 0.0
    for i, rd in enumerate(rounds_tagged):
        ax = axes[3 + i]
        is_noise = rd["induced_weight"] < floor
        label = ("noise (nothing dense left)" if is_noise
                 else f"~{rd['dominant_pattern']}")
        counts = _draw_detection(ax, Gp, pos, nodes, set(rd["S"]), illicit,
                                 "", show_missed=False)
        ax.set_title(f"Round {rd['round']}: {label}\n"
                     f"flagged {len(rd['S'])}  (TP={counts['tp']}, "
                     f"FP={counts['fp']}, w={rd['induced_weight']:.1f})",
                     fontsize=9.5)
        if i == 0:
            _det_legend(ax, with_missed=False)

    # cumulative panel: union of positive-weight rounds vs ALL illicit
    union = set().union(*[set(rd["S"]) for rd in rounds_tagged
                          if rd["induced_weight"] >= floor]) \
        if rounds_tagged else set()
    axc = axes[3 + len(rounds_tagged)]
    counts = _draw_detection(axc, Gp, pos, nodes, union, illicit, "",
                             show_missed=True)
    recall = counts["tp"] / len(illicit) if illicit else 0.0
    axc.set_title(f"Cumulative (all rounds) vs ground truth\n"
                  f"recall={recall:.2f}  TP={counts['tp']} "
                  f"missed={counts['missed']} FP={counts['fp']}", fontsize=9.5)
    _det_legend(axc, with_missed=True)

    for j in range(n_panels, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Detection pipeline: ground truth -> G' -> iterative deflation", fontsize=13, y=1.0)
    fig.tight_layout()
    _save(fig, path)
    return fig


def figure_method_comparison(toy, Gp, method_unions: dict, pos=None,
                             seed: int = 0, path: str | None = None):
    pos = pos or shared_layout(toy, Gp, seed)
    nodes = list(range(toy.params.N))
    illicit = set(toy.illicit_accounts)

    n = 1 + len(method_unions)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 6 * nrows))
    axes = axes.ravel()

    # reference: ground-truth illicit on G' by typology
    nx.draw_networkx_edges(ax=axes[0], G=Gp, pos=pos, edge_color="#e6e6e6",
                           width=0.5)
    _draw_nodes(axes[0], pos, nodes,
                {v: PATTERN_COLORS.get(toy.pattern_of.get(v, "honest"), "#dddddd")
                 for v in nodes}, node_size=75)
    axes[0].set_title("Ground truth on G' (by typology)", fontsize=11)
    axes[0].axis("off")
    axes[0].legend(handles=[Patch(color=c, label=k)
                            for k, c in PATTERN_COLORS.items()],
                   loc="lower center", ncol=3, fontsize=7.5, frameon=False,
                   bbox_to_anchor=(0.5, -0.04))

    for i, (name, union) in enumerate(method_unions.items()):
        ax = axes[1 + i]
        counts = _draw_detection(ax, Gp, pos, nodes, set(union), illicit, "",
                                 show_missed=True)
        tp, fp = counts["tp"], counts["fp"]
        recall = tp / len(illicit) if illicit else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        ax.set_title(f"{name}\nrecall={recall:.2f}  precision={prec:.2f}  "
                     f"(TP={tp}, missed={counts['missed']}, FP={fp})", fontsize=11)
        if i == 0:
            _det_legend(ax, with_missed=True)

    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("G' detection: QUBO vs MILP vs FlowScope "
                 "(all blind to the long cycle)", fontsize=13, y=1.0)
    fig.tight_layout()
    _save(fig, path)
    return fig