"""Online Resource 1 figures S1 and S2: SA elite ensemble on one grid instance.

Purpose
-------
Reviewer C7 (figure style) and C8 (one name per typology) for the two figures of
Online Resource 1. The submitted FigS1/FigS2 are figures/fig_confidence_sa.png
and figures/fig_diversity_sa.png from regen_confidence_sa.py (titles inside the
figure, "honest" for honest-background accounts, "rings"). This script reruns the
same solve and redraws both figures in the revision style. It is NOT an ablation
and changes no setting:

  instance  benchmark.make_instance(Cell(amount_ratio 2, background density 0.10,
            one legitimate dense community), seed), frozen preprocessing (robust
            normalization, epsilon 0.05, W~ with directionality agg max, p = 2);
            N = 100, k = 30 (scatter-gather chain 13, smurf fan 11, mixing pool
            6; legitimate dense community 6, honest background 64)
  solver    solvers.sa_solve(W~, k, alpha = signal_alpha(W~, k), 400 reads x
            2500 sweeps, seed = instance seed, beta_range None), as in
            regen_confidence_sa.py
  elite     confidence.elite_states(elite_frac 0.1): feasible samples (|S| = k)
            in the lowest-energy 10%, deduplicated, best first
  S1        inclusion frequency p_i = share of the distinct elite sets that
            contain account i, accounts sorted by p_i, coloured by planted
            typology; dashed line at rank k
  S2        (a) membership of the 12 lowest-energy distinct elite sets (columns:
            accounts in any of them, grouped by planted typology); (b) pairwise
            Jaccard similarity of the same 12 sets

Identity: at seed 100 the solve gives the same 41 distinct elite sets and the
same energies (-12139.8 ... -12136.8 for the top 12) as the frozen figures.

Inputs   none (instances are generated from the seed)
Outputs  <out-dir>/figS1_inclusion.{pdf,png}, figS2_elite_sets.{pdf,png}
             (default figures/revision/; only --seed is drawn)
         <csv-dir>/supp_elite_sets.csv   one row per (seed, elite set): rank,
             QUBO energy, objective, multiplicity, members per planted kind
         <csv-dir>/supp_inclusion.csv    one row per (seed, account): planted
             kind, inclusion frequency, rank
         (default results/revision/)

Usage
-----
    python supp_figures.py --smoke          # 50 reads x 300 sweeps, smoke dirs
    python supp_figures.py                  # seed 100 (frozen figure instance)
    python supp_figures.py --nseeds 5       # CSV rows for seeds 100..104, draws 100
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import Cell, make_instance
from confidence import elite_states, inclusion_frequency, precision_at_k, _jaccard
from labels import TYPOLOGY_LABELS
from qubo import signal_alpha
from seeds import TEST_SEEDS
from solvers import induced, sa_solve

WIDTH = 6.85
KINDS = ["scatter_gather", "smurf_fan", "mixing_pool", "long_cycle",
         "legit_community", "honest"]
KIND_COLORS = {"scatter_gather": "#d62728", "mixing_pool": "#1f9e89",
               "smurf_fan": "#3b7dd8", "long_cycle": "#8c564b",
               "legit_community": "#9467bd", "honest": "#c8c8c8"}
N_SHOW = 12


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10",
                       "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "savefig.dpi": 300, "pdf.fonttype": 42})
    return plt


def _save(fig, outdir: Path, stem: str):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=300)
    print(f"  -> {outdir.as_posix()}/{stem}.pdf, .png")


def solve_seed(seed: int, reads: int, sweeps: int):
    inst = make_instance(Cell(2.0, 0.10, 1), seed=seed)
    W = inst.objective("anomaly")
    k = inst.k
    alpha = signal_alpha(W, k)
    res = sa_solve(W, k, alpha=alpha, num_reads=reads, num_sweeps=sweeps,
                   seed=seed, beta_range=None)
    elite = elite_states(res.samples, W, k, occurrences=res.occurrences,
                         alpha=alpha, elite_frac=0.1)
    kind = np.array([inst.toy.pattern_of.get(a, "honest")
                     for a in range(W.shape[0])], dtype=object)
    return inst, W, k, alpha, elite, kind


def rows_for(seed, inst, W, k, alpha, elite, kind):
    sets, acc = [], []
    for r, (x, e, m) in enumerate(zip(elite.states, elite.energies,
                                      elite.multiplicity), start=1):
        S = np.flatnonzero(x)
        row = dict(seed=seed, method="sa", condition="frozen", N=W.shape[0], k=k,
                   alpha=alpha, rank=r, energy=float(e),
                   objective=float(induced(W, list(S))), multiplicity=int(m),
                   n_illicit=int(sum(int(a) in inst.ring for a in S)),
                   members=" ".join(map(str, S)))
        for kd in KINDS:
            row[f"n_{kd}"] = int((kind[S] == kd).sum())
        sets.append(row)
    p = inclusion_frequency(elite)
    order = np.argsort(p, kind="stable")[::-1]
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(p) + 1)
    for a in range(len(p)):
        acc.append(dict(seed=seed, method="sa", condition="frozen", account=a,
                        kind=kind[a], illicit=int(a) in inst.ring,
                        inclusion=float(p[a]), rank=int(rank[a])))
    return sets, acc


def fig_s1(plt, outdir, elite, kind, k):
    from matplotlib.patches import Patch
    p = inclusion_frequency(elite)
    order = np.argsort(p, kind="stable")[::-1]
    order = order[p[order] > 1e-9]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    ax.bar(np.arange(len(order)), p[order], width=1.0, lw=0,
           color=[KIND_COLORS[kind[a]] for a in order])
    ax.axvline(k - 0.5, ls="--", color="0.25", lw=0.8)
    ax.text(k - 0.5 + 0.8, 0.97, f"$k = {k}$", va="top", fontsize=7.5)
    ax.set_xlim(-1, len(order))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("accounts ranked by inclusion frequency")
    ax.set_ylabel("inclusion frequency $p_i$")
    ax.spines[["top", "right"]].set_visible(False)
    present = [kd for kd in KINDS if (kind == kd).any()]
    ax.legend(handles=[Patch(fc=KIND_COLORS[kd], label=TYPOLOGY_LABELS[kd])
                       for kd in present],
              loc="upper right", frameon=False, ncol=1, handlelength=1.2)
    _save(fig, outdir, "figS1_inclusion")
    plt.close(fig)


def fig_s2(plt, outdir, elite, kind):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    St = elite.states[:N_SHOW].astype(bool)
    used = np.flatnonzero(St.any(axis=0))
    used = sorted(used, key=lambda a: (KINDS.index(kind[a]), a))
    M = St[:, used].astype(float)
    J = np.array([[_jaccard(St[i], St[j]) for j in range(len(St))]
                  for i in range(len(St))])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained",
                                 gridspec_kw={"width_ratios": [2.6, 1]})
    # membership: column colour = planted kind, empty = white
    rgb = np.ones((M.shape[0] + 1, M.shape[1], 3))
    from matplotlib.colors import to_rgb
    for j, a in enumerate(used):
        c = np.array(to_rgb(KIND_COLORS[kind[a]]))
        rgb[0, j] = c                       # kind strip
        rgb[1:, j][M[:, j] > 0] = c * 0.75  # members, darker shade
    a1.imshow(rgb, aspect="auto", interpolation="nearest")
    a1.axhline(0.5, color="white", lw=2.0)
    a1.set_yticks(range(M.shape[0] + 1))
    a1.set_yticklabels(["planted"] + [f"{i + 1}  (${e:.1f}$)" for i, e in
                                      enumerate(elite.energies[:N_SHOW])],
                       fontsize=6.5)
    a1.set_xticks([])
    a1.set_xlabel(f"accounts in any of the {len(St)} sets ({len(used)}), "
                  "grouped by planted typology")
    a1.set_ylabel("elite set (QUBO energy)")
    a1.set_title("(a)", loc="left", fontsize=8.5, pad=4)
    for s in a1.spines.values():
        s.set_linewidth(0.4)
    present = [kd for kd in KINDS if any(kind[a] == kd for a in used)]
    fig.legend(handles=[Patch(fc=KIND_COLORS[kd], label=TYPOLOGY_LABELS[kd])
                        for kd in present],
               loc="outside lower center", ncol=len(present), frameon=False,
               handlelength=1.0, columnspacing=1.2, fontsize=7)
    im = a2.imshow(J, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ticks = list(range(0, len(St), 2))
    a2.set_xticks(ticks, [str(t + 1) for t in ticks])
    a2.set_yticks(ticks, [str(t + 1) for t in ticks])
    a2.set_xlabel("elite set")
    a2.set_ylabel("elite set")
    a2.set_title("(b)", loc="left", fontsize=8.5, pad=4)
    cb = fig.colorbar(im, ax=a2, fraction=0.05, pad=0.03)
    cb.set_label("Jaccard similarity")
    cb.outline.set_linewidth(0.4)
    _save(fig, outdir, "figS2_elite_sets")
    plt.close(fig)
    off = J[np.triu_indices(len(St), 1)]
    return off


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=TEST_SEEDS[0],
                    help="test seed of the drawn instance (frozen figure: 100)")
    ap.add_argument("--nseeds", type=int, default=1,
                    help="CSV rows for the first n test seeds from --seed")
    ap.add_argument("--reads", type=int, default=400)
    ap.add_argument("--sweeps", type=int, default=2500)
    ap.add_argument("--smoke", action="store_true",
                    help="50 reads x 300 sweeps, outputs under smoke/")
    ap.add_argument("--out-dir", default="figures/revision")
    ap.add_argument("--csv-dir", default="results/revision")
    args = ap.parse_args()
    if args.smoke:
        args.reads, args.sweeps, args.nseeds = 50, 300, min(args.nseeds, 1)
        args.out_dir = args.csv_dir = "results/revision/smoke"
    out, cdir = Path(args.out_dir), Path(args.csv_dir)
    out.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    seeds = [s for s in TEST_SEEDS if s >= args.seed][:args.nseeds]
    all_sets, all_acc = [], []
    plt = _style()
    for sd in seeds:
        inst, W, k, alpha, elite, kind = solve_seed(sd, args.reads, args.sweeps)
        sets, acc = rows_for(sd, inst, W, k, alpha, elite, kind)
        all_sets += sets
        all_acc += acc
        prec = precision_at_k(elite, inst.ring)
        print(f"seed {sd}: N {W.shape[0]} k {k} alpha {alpha:.4f}  distinct elite "
              f"{len(elite.states)}  best E {elite.energies.min():.3f}  spread "
              f"{elite.energies.max() - elite.energies.min():.3f}  illicit in top-k "
              f"of p_i {prec:.3f}  best-set illicit {sets[0]['n_illicit']}/{k}")
        if sd == args.seed:
            fig_s1(plt, out, elite, kind, k)
            off = fig_s2(plt, out, elite, kind)
            print(f"  top {min(N_SHOW, len(elite.states))} sets: energies "
                  f"{elite.energies[0]:.1f} .. "
                  f"{elite.energies[min(N_SHOW, len(elite.states)) - 1]:.1f}; "
                  f"pairwise Jaccard mean {off.mean():.3f} (min {off.min():.3f}, "
                  f"max {off.max():.3f})")
            best = pd.DataFrame(sets[:N_SHOW])
            print("  illicit per set (top 12):", best.n_illicit.tolist())
    pd.DataFrame(all_sets).to_csv(cdir / "supp_elite_sets.csv", index=False)
    pd.DataFrame(all_acc).to_csv(cdir / "supp_inclusion.csv", index=False)
    print(f"  -> {cdir.as_posix()}/supp_elite_sets.csv, supp_inclusion.csv")


if __name__ == "__main__":
    main()
