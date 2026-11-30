"""Fig. 1 (pipeline illustration) in the current environment: fig1_v2, fig1_v3.

Purpose
-------
Reviewer C8 (one name per typology) and C7 (figure style). The frozen
figures/fig1_pipeline.png has no driver script and its per-round statistics do
not reproduce in the current environment (SA deflation is seed- and
version-dependent; CLAUDE.md, C8 note). This script reruns the pipeline of
figures.figure_pipeline (planted typologies -> raw graph -> weighted graph ->
SA deflation rounds -> cumulative) and draws it in the revision style. Its round
statistics are new numbers, written to a CSV and printed, not taken from the
frozen figure. Two pipelines:

  legacy (default, fig1_v2): the submitted figure's pipeline. SA runs on the G'
      weights with global-max normalization (run.py default), not on W~.
  frozen (--pipeline frozen, fig1_v3; the paper's Fig. 1 from 2026-11-29): the
      frozen preprocessing of the benchmark (benchmark.make_instance): robust
      normalization, epsilon = 0.05, W~ = anomaly.build_anomaly_matrix
      (directionality, agg max, p = 2). SA runs on W~, as in sa_solve
      (build_qubo + signal_alpha). Explicitly NOT an ablation.

Settings (both pipelines)
  instance   data/ (data_generator.load_toy): the saved 100-account toy with the
             four illicit typologies (39 illicit accounts); the only instance
             found that reproduces the frozen round 1 (mixing pool, w 8.3)
  solver     k = 8, 4 rounds (deflation.extract_multiple: each round selects k
             of the remaining accounts and removes them), SA 300 reads x 2500
             sweeps, SA seed 0 (+ round), alpha = signal_alpha per round
  noise      a round is "noise" if its induced weight < 0.05 x round 1's
  layout     legacy: figures.shared_layout (spring layout over G' edges, seed 0)
             frozen: typology_layout (honest-background accounts on the outer
             circle, each planted typology on its own small circle; depends on
             the labels only). W~ is positive on 4471 pairs, so panel (c) and
             the background edges show the top --top-frac (10%) of pairs.

Panels: (a) planted typologies, (b) raw transaction graph, (c) flow-aware G'
(legacy) or reweighted W~ (frozen), (d)-(g) round 1-4, (h) all rounds. No
titles, no statistics in the figure.

Inputs   data/transactions.csv, data/labels.csv
Outputs  <out-dir>/<stem>.{pdf,png}     figures/revision/fig1_v2 | fig1_v3
         <csv>                         results/revision/<stem>_rounds.csv
             long format, one row per (SA seed, round) plus one 'cumulative'
             row per SA seed: matched typology, flagged, TP, FP, missed,
             recall, induced weight (on the matrix the SA solved), noise flag;
             frozen also: pipeline, p, members (planted kind counts in the
             round). Only SA seed --sa-seed is drawn.

Usage
-----
    python fig1_pipeline.py --smoke                    # 50 reads x 300 sweeps, smoke dir
    python fig1_pipeline.py --nseeds 5                 # fig1_v2 + CSV, SA seeds 0..4
    python fig1_pipeline.py --pipeline frozen --nseeds 5   # fig1_v3 + CSV
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from labels import TYPOLOGY_LABELS

K, ROUNDS, EPS, NOISE_FRAC = 8, 4, 0.05, 0.05
WIDTH = 6.85
TYPO_ORDER = ["mixing_pool", "scatter_gather", "smurf_fan", "long_cycle", "honest"]
NODE_BLUE = "#7aa6c2"
FP_COLOR = "#222222"   # false positive in (d)-(h); not a typology colour


def run_rounds(toy, W, reads, sweeps, sa_seed):
    from deflation import assign_rounds_to_patterns, extract_multiple
    rounds = extract_multiple(W, k=K, rounds=ROUNDS, num_reads=reads,
                              num_sweeps=sweeps, seed=sa_seed)
    return assign_rounds_to_patterns(rounds, toy.pattern_of)


def round_table(toy, tagged, sa_seed):
    ill = set(toy.illicit_accounts)
    floor = NOISE_FRAC * tagged[0]["induced_weight"] if tagged else 0.0
    rows, union = [], set()
    for rd in tagged:
        S = set(rd["S"])
        tp = len(S & ill)
        noise = rd["induced_weight"] < floor
        if not noise:
            union |= S
        rows.append(dict(sa_seed=sa_seed, round=rd["round"],
                         matched=("noise" if noise else rd["dominant_pattern"]),
                         flagged=len(S), tp=tp, fp=len(S) - tp, missed=np.nan,
                         recall=np.nan, induced_weight=rd["induced_weight"],
                         noise=noise))
    tp = len(union & ill)
    rows.append(dict(sa_seed=sa_seed, round="cumulative", matched="",
                     flagged=len(union), tp=tp, fp=len(union) - tp,
                     missed=len(ill) - tp, recall=tp / len(ill),
                     induced_weight=np.nan, noise=False))
    return pd.DataFrame(rows), union, floor


TYPO_CENTERS = {"mixing_pool": (-0.42, 0.40), "scatter_gather": (0.42, 0.40),
                "smurf_fan": (-0.42, -0.40), "long_cycle": (0.42, -0.40)}


def typology_layout(toy):
    """Schematic layout: honest-background accounts on the unit circle, each
    planted typology on a small circle around a fixed centre (account-id order).
    Positions depend only on the labels, never on weights or solver output."""
    pos = {}
    honest = sorted(a for a, k in toy.pattern_of.items() if k not in TYPO_CENTERS)
    for i, a in enumerate(honest):
        t = 2 * np.pi * i / len(honest) + np.pi / 2
        pos[a] = np.array([np.cos(t), np.sin(t)])
    for kind, (cx, cy) in TYPO_CENTERS.items():
        accts = sorted(a for a, k in toy.pattern_of.items() if k == kind)
        r = 0.07 * np.sqrt(len(accts))
        for i, a in enumerate(accts):
            t = 2 * np.pi * i / len(accts) + np.pi / 2
            pos[a] = np.array([cx + r * np.cos(t), cy + r * np.sin(t)])
    return pos


def draw(toy, G, Gp, tagged, union, floor, outdir, stem,
         panel_c="(c) flow-aware $G'$", layout="spring"):
    """Gp: the undirected graph drawn in panel (c) and as background edges of
    (d)-(h) (G' itself, or the top W~ pairs). layout: "spring" =
    figures.shared_layout over Gp (fig1_v2); "typology" = typology_layout."""
    import networkx as nx
    from matplotlib.patches import Patch
    from cost_model import _style
    from figures import DET, PATTERN_COLORS, shared_layout
    # False positives get their own colour: figures.DET["fp"] is the same red
    # as the scatter-gather chain in PATTERN_COLORS (C8 review of Fig. 1).
    dcol = {**DET, "fp": FP_COLOR}
    plt = _style()
    pos = shared_layout(toy, Gp, 0) if layout == "spring" else typology_layout(toy)
    nodes = list(range(toy.params.N))
    ill = set(toy.illicit_accounts)
    ns, lw = 9, 0.25

    def nodes_(ax, colors):
        nx.draw_networkx_nodes(G=nx.Graph(), ax=ax, pos=pos, nodelist=nodes,
                               node_color=[colors[v] for v in nodes],
                               node_size=ns, linewidths=lw, edgecolors="#444")

    def det_colors(S, show_missed):
        out = {}
        for v in nodes:
            if v in S:
                out[v] = dcol["tp"] if v in ill else dcol["fp"]
            elif show_missed and v in ill:
                out[v] = dcol["missed"]
            else:
                out[v] = dcol["ignored"]
        return out

    def detection(ax, S, show_missed):
        nx.draw_networkx_edges(G=Gp, ax=ax, pos=pos, edge_color="#e6e6e6", width=0.3)
        inner = [(u, v) for u, v in Gp.edges() if u in S and v in S]
        if show_missed and layout == "typology":
            inner = []          # (h): no internal-pair highlight on the union
        if inner:
            nx.draw_networkx_edges(G=Gp, ax=ax, pos=pos, edgelist=inner,
                                   edge_color=dcol["tp"], width=0.8, alpha=0.7)
        nodes_(ax, det_colors(S, show_missed))

    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.95))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.13,
                        wspace=0.04, hspace=0.16)
    ax = axes.ravel()
    gt = {v: PATTERN_COLORS.get(toy.pattern_of.get(v, "honest"), "#dddddd")
          for v in nodes}
    nx.draw_networkx_edges(G=G, ax=ax[0], pos=pos, edge_color="#d9d9d9",
                           width=0.2, alpha=0.5, arrows=False)
    nodes_(ax[0], gt)
    nx.draw_networkx_edges(G=G, ax=ax[1], pos=pos, edge_color="#d9d9d9",
                           width=0.2, alpha=0.5, arrows=False)
    nodes_(ax[1], {v: NODE_BLUE for v in nodes})
    nx.draw_networkx_edges(G=Gp, ax=ax[2], pos=pos, edge_color="#bdbdbd", width=0.4)
    nodes_(ax[2], {v: NODE_BLUE for v in nodes})
    for i, rd in enumerate(tagged):
        detection(ax[3 + i], set(rd["S"]), show_missed=False)
    detection(ax[3 + len(tagged)], union, show_missed=True)
    titles = (["(a) planted typologies", "(b) raw transaction graph",
               panel_c]
              + [f"({chr(100 + i)}) round {i + 1}" for i in range(len(tagged))]
              + [f"({chr(100 + len(tagged))}) all rounds"])
    for a, t in zip(ax, titles):
        a.set_title(t, loc="left", fontsize=8.5, pad=2)
        a.set_aspect("equal")
        a.axis("off")
    for a in ax[len(titles):]:
        a.axis("off")
    typo = [Patch(fc=PATTERN_COLORS[t], ec="#444", lw=0.3, label=TYPOLOGY_LABELS[t])
            for t in TYPO_ORDER]
    det = [Patch(fc=dcol["tp"], ec="#444", lw=0.3, label="true positive"),
           Patch(fc=dcol["missed"], ec="#444", lw=0.3, label="missed (illicit)"),
           Patch(fc=dcol["fp"], ec="#444", lw=0.3, label="false positive"),
           Patch(fc=dcol["ignored"], ec="#444", lw=0.3, label="not flagged")]
    kw = dict(frameon=False, fontsize=7, handlelength=1.1, handletextpad=0.4,
              columnspacing=0.9)
    fig.legend(handles=typo, loc="lower center", bbox_to_anchor=(0.5, 0.045),
               ncol=5, **kw)
    fig.legend(handles=det, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=4, **kw)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  -> {outdir.as_posix()}/{stem}.pdf, .png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="50 reads x 300 sweeps, outputs to results/revision/smoke/")
    ap.add_argument("--nseeds", type=int, default=1,
                    help="SA seeds tabulated (sa-seed, sa-seed+1, ...); only "
                         "--sa-seed is drawn")
    ap.add_argument("--sa-seed", dest="sa_seed", type=int, default=0)
    ap.add_argument("--reads", type=int, default=300)
    ap.add_argument("--sweeps", type=int, default=2500)
    ap.add_argument("--pipeline", default="legacy", choices=["legacy", "frozen"],
                    help="legacy: SA on G' (fig1_v2); frozen: SA on W~ = Eq. (3) "
                         "reweighting of the robust G' (fig1_v3)")
    ap.add_argument("--norm", default=None, choices=["global_max", "robust"],
                    help="G' normalization (default: global_max for legacy, "
                         "robust for frozen)")
    ap.add_argument("--p", type=float, default=2.0,
                    help="Eq. (3) directionality exponent (frozen pipeline)")
    ap.add_argument("--top-frac", dest="top_frac", type=float, default=0.10,
                    help="frozen pipeline: share of positive W~ pairs (largest "
                         "weights) drawn and used for the layout")
    ap.add_argument("--out-dir", dest="out_dir", default=None)
    ap.add_argument("--stem", default=None,
                    help="default fig1_v2 (legacy) / fig1_v3 (frozen)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    frozen = args.pipeline == "frozen"
    if args.norm is None:
        args.norm = "robust" if frozen else "global_max"
    if args.stem is None:
        args.stem = "fig1_v3" if frozen else "fig1_v2"
    if args.smoke:
        args.reads, args.sweeps = 50, 300
    outdir = Path(args.out_dir or ("results/revision/smoke" if args.smoke
                                   else "figures/revision"))
    rdir = "results/revision/smoke" if args.smoke else "results/revision"
    csv = Path(args.csv or f"{rdir}/{args.stem}_rounds.csv")
    outdir.mkdir(parents=True, exist_ok=True)
    csv.parent.mkdir(parents=True, exist_ok=True)
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    from data_generator import load_toy
    from graph import build_gprime, weight_matrix
    from to_network import build_network
    toy = load_toy("data")
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=EPS, normalize=True, norm=args.norm)
    N = toy.params.N
    if frozen:
        import networkx as nx
        from anomaly import build_anomaly_matrix
        W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=args.p)
        iu = np.triu_indices(N, 1)
        pos_w = W[iu][W[iu] > 0]
        thr = float(np.quantile(pos_w, 1.0 - args.top_frac))
        Gdisp = nx.Graph()
        Gdisp.add_nodes_from(range(N))
        Gdisp.add_edges_from((int(i), int(j), {"weight": W[i, j]})
                             for i, j in zip(*iu) if W[i, j] >= thr)
        panel_c = r"(c) reweighted $\widetilde{W}$"
        disp = (f"W~ (Eq. (3), directionality, agg max, p={args.p:g}): "
                f"{pos_w.size} positive pairs; drawn/layout: "
                f"{Gdisp.number_of_edges()} pairs with W~ >= {thr:.4f} "
                f"(top {args.top_frac:.0%})")
    else:
        W = weight_matrix(Gp, N)
        Gdisp, panel_c = Gp, "(c) flow-aware $G'$"
        disp = "objective: G' weights"
    print(f"instance data/: N={N}, illicit={len(toy.illicit_accounts)}, "
          f"G edges={G.number_of_edges()}, G' edges={Gp.number_of_edges()} "
          f"(norm={args.norm}, eps={EPS}); SA {args.reads} reads x "
          f"{args.sweeps} sweeps, k={K}, {ROUNDS} rounds; pipeline={args.pipeline}")
    print("  " + disp)

    tabs = []
    for sd in range(args.sa_seed, args.sa_seed + max(1, args.nseeds)):
        tagged = run_rounds(toy, W, args.reads, args.sweeps, sd)
        tab, union, floor = round_table(toy, tagged, sd)
        tab.insert(0, "instance", "data")
        tab.insert(1, "norm", args.norm)
        if frozen:
            tab.insert(2, "pipeline", "frozen")
            tab.insert(3, "p", args.p)
            tab["members"] = [";".join(f"{k}={v}" for k, v in
                                       sorted(rd["pattern_members_in_block"].items()))
                              for rd in tagged] + [""]
        tab["reads"], tab["sweeps"] = args.reads, args.sweeps
        tabs.append(tab)
        if sd == args.sa_seed:
            draw(toy, G, Gdisp, tagged, union, floor, outdir, args.stem,
                 panel_c=panel_c, layout="typology" if frozen else "spring")
    out = pd.concat(tabs, ignore_index=True)
    out.to_csv(csv, index=False)
    show = out.copy()
    show["matched"] = show.matched.map(lambda m: TYPOLOGY_LABELS.get(m, m))
    with pd.option_context("display.width", 200):
        print(show[["sa_seed", "round", "matched", "flagged", "tp", "fp", "missed",
                    "recall", "induced_weight"]].round(3).to_string(index=False))
    print(f"wrote {csv.as_posix()} ({len(out)} rows)")


if __name__ == "__main__":
    main()
