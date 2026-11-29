"""Fig. 1 (pipeline illustration) redrawn in the current environment: fig1_v2.

Purpose
-------
Reviewer C8 (one name per typology) and C7 (figure style). The frozen
figures/fig1_pipeline.png has no driver script and its per-round statistics do
not reproduce in the current environment (SA deflation is seed- and
version-dependent; CLAUDE.md, C8 note). This script reruns the same pipeline
(figures.figure_pipeline: planted typologies -> raw graph -> G' -> SA
deflation rounds -> cumulative) and draws it in the revision style. Its round
statistics are new numbers, written to a CSV and printed, not taken from the
frozen figure.

Settings (defaults; the run.py / deflation.extract_multiple pipeline)
  instance   data/ (data_generator.load_toy): the saved 100-account toy with the
             four illicit typologies (39 illicit accounts); the only instance
             found that reproduces the frozen round 1 (mixing pool, w 8.3)
  G'         build_gprime(epsilon=0.05, normalize=True, norm="global_max"):
             the normalization the frozen figure used (run.py default), NOT the
             robust normalization of the benchmark pipeline (--norm robust)
  solver     k = 8, 4 rounds, SA 300 reads x 2500 sweeps, SA seed 0 (+ round)
  noise      a round is "noise" if its induced weight < 0.05 x round 1's
  layout     figures.shared_layout (spring layout over G' edges, seed 0)

Panels: (a) planted typologies, (b) raw transaction graph, (c) flow-aware G',
(d)-(g) round 1-4, (h) all rounds. No titles, no statistics in the figure.

Inputs   data/transactions.csv, data/labels.csv
Outputs  <out-dir>/<stem>.{pdf,png}            default figures/revision/fig1_v2
         <csv>                                default results/revision/fig1_v2_rounds.csv
             long format, one row per (SA seed, round) plus one 'cumulative'
             row per SA seed: matched typology, flagged, TP, FP, missed,
             recall, induced weight, noise flag. Only SA seed --sa-seed is drawn.

Usage
-----
    python fig1_pipeline.py --smoke        # 50 reads x 300 sweeps, smoke dir
    python fig1_pipeline.py                # fig1_v2 + CSV (one SA seed)
    python fig1_pipeline.py --nseeds 5     # also tabulate SA seeds 1..4 (CSV only)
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


def draw(toy, G, Gp, tagged, union, floor, outdir, stem):
    import networkx as nx
    from matplotlib.patches import Patch
    from cost_model import _style
    from figures import DET, PATTERN_COLORS, shared_layout
    plt = _style()
    pos = shared_layout(toy, Gp, 0)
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
                out[v] = DET["tp"] if v in ill else DET["fp"]
            elif show_missed and v in ill:
                out[v] = DET["missed"]
            else:
                out[v] = DET["ignored"]
        return out

    def detection(ax, S, show_missed):
        nx.draw_networkx_edges(G=Gp, ax=ax, pos=pos, edge_color="#e6e6e6", width=0.3)
        inner = [(u, v) for u, v in Gp.edges() if u in S and v in S]
        if inner:
            nx.draw_networkx_edges(G=Gp, ax=ax, pos=pos, edgelist=inner,
                                   edge_color=DET["tp"], width=0.8, alpha=0.7)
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
               "(c) flow-aware $G'$"]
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
    det = [Patch(fc=DET["tp"], ec="#444", lw=0.3, label="true positive"),
           Patch(fc=DET["missed"], ec="#444", lw=0.3, label="missed (illicit)"),
           Patch(fc=DET["fp"], ec="#444", lw=0.3, label="false positive"),
           Patch(fc=DET["ignored"], ec="#444", lw=0.3, label="not flagged")]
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
    ap.add_argument("--norm", default="global_max", choices=["global_max", "robust"])
    ap.add_argument("--out-dir", dest="out_dir", default=None)
    ap.add_argument("--stem", default="fig1_v2")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    if args.smoke:
        args.reads, args.sweeps = 50, 300
    outdir = Path(args.out_dir or ("results/revision/smoke" if args.smoke
                                   else "figures/revision"))
    csv = Path(args.csv or ("results/revision/smoke/fig1_v2_rounds.csv" if args.smoke
                            else "results/revision/fig1_v2_rounds.csv"))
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
    W = weight_matrix(Gp, toy.params.N)
    print(f"instance data/: N={toy.params.N}, illicit={len(toy.illicit_accounts)}, "
          f"G edges={G.number_of_edges()}, G' edges={Gp.number_of_edges()} "
          f"(norm={args.norm}, eps={EPS}); SA {args.reads} reads x "
          f"{args.sweeps} sweeps, k={K}, {ROUNDS} rounds")

    tabs = []
    for sd in range(args.sa_seed, args.sa_seed + max(1, args.nseeds)):
        tagged = run_rounds(toy, W, args.reads, args.sweeps, sd)
        tab, union, floor = round_table(toy, tagged, sd)
        tab.insert(0, "instance", "data")
        tab.insert(1, "norm", args.norm)
        tab["reads"], tab["sweeps"] = args.reads, args.sweeps
        tabs.append(tab)
        if sd == args.sa_seed:
            draw(toy, G, Gp, tagged, union, floor, outdir, args.stem)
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
