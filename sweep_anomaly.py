"""E2.13 -- anomaly factor ablation: directionality exponent p and aggregator mode.

Referee response plan, Step 5. Answers referee questions 1 (why max(d_i,d_j)^p)
and 2 (why p=2), and closes the mixing-pool contrast-inversion mechanism with
its counterfactual: p=0 removes the modulation entirely (W~ = W'), so recall at
p=0 vs p=2 measures what the directionality factor actually buys or costs, per
laundering typology.

Two axes, one output frame (column `axis` distinguishes them):

  axis="p"    : p in {0, 0.5, 1, 2, 4, 8} at agg=max (the frozen aggregator).
  axis="mode" : agg in {mean, min, product} at p=2. The agg=max reference at
                p=2 is the axis="p" p=2 row -- it is NOT rerun.

TUNING_SEEDS ONLY. This is hyperparameter selection; reporting it on TEST_SEEDS
would be exactly the leak the disjoint seed pools exist to prevent. The script
imports TUNING_SEEDS directly and exposes no flag to switch pools.

Per (cell, seed, axis-point) the script also records solver-free structural
diagnostics: the block-vs-background contrast per typology (mean intra-block
W~ pair weight / mean intra-honest-background pair weight). This is the
mechanism number: at p=2 the mixing pool's contrast falls below 1 (inversion),
while scatter-gather's rises.

Out: results/sweep_anomaly.csv, figures/fig_anomaly_sweep.png

Usage
-----
# fast smoke test (1 cell, 2 tuning seeds, tiny anneals)
python sweep_anomaly.py --cells 1 --nseeds 2 --reads 100 --sweeps 500 --repeats 1
# full E2.13 run (3 cells x 8 tuning seeds x 6 p-values + 3 modes)
python sweep_anomaly.py --cells 3 --nseeds 8
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly import build_anomaly_matrix
from benchmark import Cell, make_instance
from benchmark_run import run_method
from seeds import TUNING_SEEDS
from topology_breakdown import TYPOLOGY_LABELS

# same curated cells as sweep_epsilon: density 0.10 / 1 decoy,
# amount ratio hardest (1.0) -> easiest-magnitude (8.0).
DEFAULT_CELLS = [Cell(1.0, 0.10, 1), Cell(2.0, 0.10, 1), Cell(8.0, 0.10, 1)]
DEFAULT_P = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
DEFAULT_MODES = ["dir_mean", "dir_min", "dir_product"]   # max@p=2 comes from axis="p"
DEFAULT_METHODS = ["topk_degree", "sa", "milp"]

FROZEN_P = 2.0
PATTERNS = ["scatter_gather", "mixing_pool", "smurf_fan", "long_cycle"]


# ---------------------------------------------------------------------------
# structural diagnostics (solver-free)
# ---------------------------------------------------------------------------
def _members_by_pattern(inst) -> dict:
    """pattern -> sorted account list, plus the honest background. This repo's
    data_generator labels honest accounts explicitly ('honest'); accounts absent
    from pattern_of are also treated as honest (deflation.py's convention), so
    both labelling styles resolve identically."""
    pat = inst.toy.pattern_of
    N = inst.toy.params.N
    out = {p: sorted(a for a, kk in pat.items() if kk == p)
           for p in PATTERNS + ["legit_community"]}
    out["honest"] = sorted(a for a in range(N)
                           if pat.get(a, "honest") == "honest")
    return out


def _mean_pair_weight(W: np.ndarray, nodes) -> float:
    """Mean W~ over all unordered intra-set pairs (zeros included) -- a
    density-style statistic comparable across p and mode."""
    nodes = list(nodes)
    m = len(nodes)
    if m < 2:
        return float("nan")
    sub = W[np.ix_(nodes, nodes)]
    return float(sub.sum() / (m * (m - 1)))          # sum counts both triangles


def contrasts(W: np.ndarray, inst) -> dict:
    """Block-vs-background contrast per typology: mean intra-block pair weight
    over mean intra-honest pair weight. <1 means the block looks LESS connected
    than honest background under this objective (the inversion)."""
    groups = _members_by_pattern(inst)
    bg = _mean_pair_weight(W, groups["honest"])
    ok = bg is not None and np.isfinite(bg) and bg > 0
    out = {}
    for p in PATTERNS + ["legit_community"]:
        blk = _mean_pair_weight(W, groups[p])
        out[f"contrast_{p}"] = (blk / bg) if ok else float("nan")
    return out


def per_pattern_recall(S, inst) -> dict:
    """recall_<pattern> of one selected set S against each planted block."""
    S = set(S)
    groups = _members_by_pattern(inst)
    out = {}
    for p in PATTERNS:
        blk = set(groups[p])
        out[f"recall_{p}"] = (len(S & blk) / len(blk)) if blk else float("nan")
    return out


# ---------------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------------
def sweep(cells, seeds, p_values, modes, methods=DEFAULT_METHODS,
          reads: int = 250, sweeps: int = 1500, repeats: int = 3,
          milp_time_limit: float = 8.0, verbose: bool = True) -> pd.DataFrame:
    """For each (cell, seed): build the instance ONCE, then rebuild only W_anom
    at each axis point and score every method through benchmark_run.run_method,
    so recall/precision/objective are computed identically to the E1 grid."""
    axis_points = ([("p", "directionality", p) for p in p_values]
                   + [("mode", m, FROZEN_P) for m in modes])
    rows = []
    for ci, cell in enumerate(cells):
        cell_id = f"r{cell.amount_ratio:g}_d{cell.background_density:g}_k{cell.n_decoys}"
        if verbose:
            print(f"  cell {ci + 1}/{len(cells)}  {cell_id} ...", flush=True)
        for seed in seeds:
            inst = make_instance(cell, seed)         # frozen preprocessing
            N = inst.toy.params.N
            for axis, mode, p in axis_points:
                W = build_anomaly_matrix(inst.G, inst.Gp, N, mode=mode, p=p)
                inst.W_anom = W                       # run_method reads objective('anomaly')
                inst.p = p
                diag = contrasts(W, inst)
                for m in methods:
                    row = run_method(m, inst, objective="anomaly",
                                     repeats=repeats, reads=reads, sweeps=sweeps,
                                     milp_time_limit=milp_time_limit)
                    row.pop("_tts_cache", None)
                    row.update(per_pattern_recall(row.get("S", []), inst))
                    row.pop("S", None)
                    row.update(diag)
                    row.update(axis=axis, mode=mode, p=p, cell=cell_id,
                               amount_ratio=cell.amount_ratio,
                               background_density=cell.background_density,
                               n_decoys=cell.n_decoys, seed=seed, k=inst.k)
                    rows.append(row)
                if verbose:
                    pt = mode if axis == "mode" else f"{p:g}"
                    print(f"    seed {seed}  {axis}={pt}  done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# decision rule (printed verdict, tuning-seed evidence for the paper)
# ---------------------------------------------------------------------------
def verdict(df: pd.DataFrame) -> None:
    print("\n=== E2.13 verdict (TUNING seeds) " + "=" * 34)
    ax_p = df[df.axis == "p"]
    for m in sorted(ax_p.method.unique()):
        g = ax_p[ax_p.method == m].groupby("p").recall.mean()
        best_p = float(g.idxmax())
        flag = "" if best_p == FROZEN_P else "  <-- frozen p=2 is NOT the argmax"
        print(f"  {m:12s} recall by p: "
              + "  ".join(f"p={p:g}:{v:.3f}" for p, v in g.items())
              + f"   argmax p={best_p:g}{flag}")
    # the mechanism counterfactual: mixing pool at p=0 vs frozen p=2 (sa)
    sa = ax_p[ax_p.method == "sa"]
    if len(sa):
        mp0 = sa[sa.p == 0.0].recall_mixing_pool.mean()
        mp2 = sa[sa.p == FROZEN_P].recall_mixing_pool.mean()
        sg0 = sa[sa.p == 0.0].recall_scatter_gather.mean()
        sg2 = sa[sa.p == FROZEN_P].recall_scatter_gather.mean()
        print(f"\n  mixing-pool recall (sa):     p=0 {mp0:.3f}   p=2 {mp2:.3f}"
              f"   delta {mp0 - mp2:+.3f}")
        print(f"  scatter-gather recall (sa):  p=0 {sg0:.3f}   p=2 {sg2:.3f}"
              f"   delta {sg0 - sg2:+.3f}")
        c0 = sa[sa.p == 0.0].contrast_mixing_pool.mean()
        c2 = sa[sa.p == FROZEN_P].contrast_mixing_pool.mean()
        print(f"  mixing-pool contrast:        p=0 {c0:.2f}x   p=2 {c2:.2f}x"
              f"   (inversion = contrast < 1)")
    print("=" * 68)


# ---------------------------------------------------------------------------
# figure (no titles; panel letters only)
# ---------------------------------------------------------------------------
def _ci95(x: np.ndarray, boot: int = 2000, rng=None):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = rng or np.random.default_rng(0)
    means = rng.choice(x, size=(boot, x.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def make_figure(df: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.2))
    (axA, axB), (axC, axD) = axes
    ax_p = df[df.axis == "p"]
    ps = sorted(ax_p.p.unique())

    # (a) overall recall vs p, per method, 95% bootstrap CI over (cell, seed)
    for m in sorted(ax_p.method.unique()):
        g = ax_p[ax_p.method == m]
        mu = [g[g.p == p].recall.mean() for p in ps]
        lo, hi = zip(*[_ci95(g[g.p == p].recall.values) for p in ps])
        axA.plot(ps, mu, marker="o", ms=4, label=m)
        axA.fill_between(ps, lo, hi, alpha=0.15)
    axA.axvline(FROZEN_P, ls=":", lw=1, color="gray")
    axA.set_xlabel("directionality exponent $p$")
    axA.set_ylabel("recall")
    axA.set_ylim(-0.02, 1.02)
    axA.legend(fontsize=8, frameon=False)
    axA.text(0.02, 0.96, "(a)", transform=axA.transAxes, va="top", fontsize=11)

    # (b) per-typology recall vs p (sa)
    sa = ax_p[ax_p.method == "sa"]
    for pat in PATTERNS:
        mu = [sa[sa.p == p][f"recall_{pat}"].mean() for p in ps]
        axB.plot(ps, mu, marker="o", ms=4, label=TYPOLOGY_LABELS[pat])
    axB.axvline(FROZEN_P, ls=":", lw=1, color="gray")
    axB.set_xlabel("directionality exponent $p$")
    axB.set_ylabel("recall (sa), by typology")
    axB.set_ylim(-0.02, 1.02)
    axB.legend(fontsize=8, frameon=False)
    axB.text(0.02, 0.96, "(b)", transform=axB.transAxes, va="top", fontsize=11)

    # (c) block-vs-background contrast vs p, per typology (solver-free mechanism)
    one = ax_p.drop_duplicates(subset=["cell", "seed", "p"])
    for pat in PATTERNS:
        mu = [one[one.p == p][f"contrast_{pat}"].mean() for p in ps]
        axC.plot(ps, mu, marker="o", ms=4, label=TYPOLOGY_LABELS[pat])
    axC.axhline(1.0, ls="--", lw=1, color="gray")
    axC.set_yscale("log")
    axC.set_xlabel("directionality exponent $p$")
    axC.set_ylabel("block / background contrast")
    axC.legend(fontsize=8, frameon=False)
    axC.text(0.02, 0.96, "(c)", transform=axC.transAxes, va="top", fontsize=11)

    # (d) aggregator ablation at p=2 (max reference = axis-p rows at p=2)
    mode_rows = pd.concat([
        df[(df.axis == "p") & (df.p == FROZEN_P)].assign(mode="dir_max"),
        df[df.axis == "mode"],
    ])
    mode_order = ["dir_max", "dir_mean", "dir_min", "dir_product"]
    methods = sorted(mode_rows.method.unique())
    width = 0.8 / max(len(methods), 1)
    xs = np.arange(len(mode_order))
    for i, m in enumerate(methods):
        g = mode_rows[mode_rows.method == m]
        mu = [g[g["mode"] == md].recall.mean() for md in mode_order]
        err = [np.abs(np.array(_ci95(g[g["mode"] == md].recall.values))
                      - (mu[j] if np.isfinite(mu[j]) else 0.0))
               for j, md in enumerate(mode_order)]
        axD.bar(xs + i * width, mu, width=width, label=m,
                yerr=np.array(err).T, capsize=2, error_kw={"lw": 0.8})
    axD.set_xticks(xs + width * (len(methods) - 1) / 2)
    axD.set_xticklabels([md.replace("dir_", "") for md in mode_order])
    axD.set_xlabel(f"aggregator of $(d_i, d_j)$ at $p={FROZEN_P:g}$")
    axD.set_ylabel("recall")
    axD.set_ylim(0, 1.02)
    axD.legend(fontsize=8, frameon=False)
    axD.text(0.02, 0.96, "(d)", transform=axD.transAxes, va="top", fontsize=11)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {path}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", type=int, default=1,
                    help="how many of the 3 curated cells (1..3)")
    ap.add_argument("--nseeds", type=int, default=2,
                    help="how many TUNING seeds (max 8)")
    ap.add_argument("--p", nargs="+", type=float, default=DEFAULT_P)
    ap.add_argument("--modes", nargs="+", default=DEFAULT_MODES,
                    choices=["dir_mean", "dir_min", "dir_product"])
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--reads", type=int, default=250)
    ap.add_argument("--sweeps", type=int, default=1500)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--milp-time-limit", type=float, default=8.0)
    args = ap.parse_args()

    cells = DEFAULT_CELLS[: max(1, min(args.cells, len(DEFAULT_CELLS)))]
    seeds = list(TUNING_SEEDS)[: max(1, min(args.nseeds, len(list(TUNING_SEEDS))))]
    print(f"E2.13 anomaly sweep: {len(cells)} cell(s), TUNING seeds {seeds}, "
          f"p={args.p}, modes={args.modes}, methods={args.methods}")

    df = sweep(cells, seeds, args.p, args.modes, methods=args.methods,
               reads=args.reads, sweeps=args.sweeps, repeats=args.repeats,
               milp_time_limit=args.milp_time_limit)

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    out_csv = "results/sweep_anomaly.csv"
    df.to_csv(out_csv, index=False)
    print(f"rows: {len(df)} -> {out_csv}")

    verdict(df)
    make_figure(df, "figures/fig_anomaly_sweep.png")