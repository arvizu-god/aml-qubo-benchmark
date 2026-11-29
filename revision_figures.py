"""Revision figures 2 to 5, 7, 8, 11 to 13 and the AMLSim figure, from existing CSVs.

Purpose
-------
Reviewer C7 (Figs. 4 and 5 and their captions), C8 (one display name per
typology), C3 (seed-clustered intervals in Fig. 3) and C10 (the 0.40 random
reference in Fig. 2). No new experiments: every number is read from a frozen or
revision CSV with pandas. All display names and method colours come from
labels.py (METHOD_LABELS, METHOD_COLORS, TYPOLOGY_LABELS, AMLSIM_*).

  Fig. 2  per-typology recall, frozen setting (p = 2, eps = 0.05), with the
          TYPOLOGY_LABELS display names and a dashed line at the random
          reference k/N = 0.40. Error bars: +-1 s.d. over the 20 test seeds (the
          frozen CSV stores mean and s.d. only).
          fig2_typology_p0_p2 (only if the ablation summary exists): p = 2 and
          p = 0 side by side per typology, eps = 0.05, seed-clustered 95% CIs.
  Fig. 3  paired recall contrasts on the grid family with seed-clustered 95%
          CIs and the seed-level exact Wilcoxon p (stats_clustered.py).
  Fig. 4  (a) recall vs N per method (ORBIT excluded; open MILP markers where
          the MILP time limit was reached on at least one seed) and (b) the
          submitted wall-clock-by-phase panel (scaling.plot_scaling_phases).
  Fig. 5  sampler diagnostics, the four panels of
          sampler_benchmark.plot_scaling_panels (no content change); the exact
          y-axis label and series list of each panel are printed.
  AMLSim  ibm_results/fig_ibm_generalization redrawn from its CSVs with the
          labels.AMLSIM_METHOD_LABELS / AMLSIM_TYPOLOGY_LABELS, no titles.
  Fig. 7  fig_leak_rev: (a) recall vs prune threshold (3 cells x 20 seeds,
          colour = method, line style = normalization); (b) G' edges retained
          and honest-background account survival (right axis).
  Fig. 8  fig_mixed_rev: mixed-family recall vs amount ratio, one panel per
          number of legitimate dense communities; bands = seed-clustered 95%
          bootstrap CIs (stats_clustered.clustered_mean_ci, --boot draws).
  Fig. 11 fig_amlsim_windows_rev: ibm_experiment.plot_multiwindow redrawn.
  Fig. 12 fig_alpha_rev: sweep_alpha.plot_alpha_sensitivity redrawn. The
          alpha = N marker (mean N / calibrated alpha) is not in the CSV; it is
          recomputed by building the 20 sweep instances (no solve), and the
          rebuilt mean calibrated alpha is checked against the CSV.
  Fig. 13 fig_k_rev: sweep_k.plot_k_sensitivity redrawn; columns = the three
          grid cells (amount ratio 1, 2, 8; density 0.10; one legitimate dense
          community), means over 20 test seeds. SA precision is the
          last-repeat value stored in the CSV (CLAUDE.md F4).

Inputs (read only)
------------------
  results/scaling_results.csv                       Fig. 4
  results/sampler_benchmark_summary.csv             Fig. 5
  results/sampler_benchmark.csv                     Fig. 5 (target_proved count only)
  results/topology_breakdown.csv                    Fig. 2
  results/revision/ablation_preprocessing_summary.csv   Fig. 2 p0/p2 (optional)
  results/revision/paired_stats_clustered.csv       Fig. 3
  ibm_results/ibm_results.csv, ibm_results/ibm_candidate_recall.csv   AMLSim
  results/epsilon_sweep.csv                         Fig. 7
  results/benchmark_mixed.csv                       Fig. 8
  results/ibm_results_multiwindow.csv               Fig. 11
  results/alpha_sweep.csv                           Fig. 12
  results/k_sweep.csv                               Fig. 13

Outputs (--out-dir, default figures/revision; --smoke: results/revision/smoke/figures)
-------------------------------------------------------------------------------------
  fig2_typology.{pdf,png}, fig2_typology_p0_p2.{pdf,png}, fig3_paired_stats.{pdf,png},
  fig4_scaling.{pdf,png}, fig5_sampler_diagnostics.{pdf,png},
  fig_amlsim_generalization.{pdf,png}, fig_leak_rev, fig_mixed_rev,
  fig_amlsim_windows_rev, fig_alpha_rev, fig_k_rev (each .pdf + .png),
  revision_figures_data.csv : long format, one row per figure x panel x series x
      x-value (the plotted numbers, with interval bounds where drawn).

Style: serif (Latin Modern / Computer Modern), labels and legends only, no
titles, full text width 6.85 in, PDF (vector) + PNG at 300 dpi (cost_model._style).

Usage
-----
    python revision_figures.py --smoke          # 2 scaling seeds, 500 draws, smoke dir
    python revision_figures.py                  # all figures, figures/revision/
    python revision_figures.py --nseeds 3       # Fig. 4 recall on the first 3 seeds

--nseeds only restricts the per-seed scaling rows (Fig. 4a); the other inputs
are summaries. The Fig. 4a band is a percentile bootstrap over seeds (one
instance per seed and N), RNG seed fixed at 0; the Fig. 8 bands use the same
RNG seed (stats_clustered.seed_boot_index).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cost_model import _style
from labels import (AMLSIM_METHOD_LABELS, AMLSIM_TYPOLOGY_LABELS, METHOD_COLORS,
                    METHOD_LABELS, TYPOLOGY_LABELS)
from topology_breakdown import TOPOLOGY_ORDER

RNG_SEED = 0
RANDOM_REF = 0.40          # k/N on the typology instance (C10)
WIDTH = 6.85               # full text width, inches

SCALING_CSV = "results/scaling_results.csv"
SAMPLER_SUMMARY_CSV = "results/sampler_benchmark_summary.csv"
SAMPLER_CSV = "results/sampler_benchmark.csv"
TOPOLOGY_CSV = "results/topology_breakdown.csv"
ABLATION_CSV = "results/revision/ablation_preprocessing_summary.csv"
PAIRED_CSV = "results/revision/paired_stats_clustered.csv"
IBM_RESULTS_CSV = "ibm_results/ibm_results.csv"
IBM_CURVE_CSV = "ibm_results/ibm_candidate_recall.csv"
EPS_CSV = "results/epsilon_sweep.csv"
MIXED_CSV = "results/benchmark_mixed.csv"
IBM_MULTI_CSV = "results/ibm_results_multiwindow.csv"
ALPHA_CSV = "results/alpha_sweep.csv"
K_CSV = "results/k_sweep.csv"

EXCLUDE = {"orbit"}
LABEL = {**METHOD_LABELS, "random": "Random"}
COLOR = {**METHOD_COLORS, "random": "0.55"}
SCALING_METHODS = ["local_search", "milp", "sa"]
TOPO_METHODS = ["topk_degree", "greedy", "milp", "sa", "flowscope"]
ABL_METHODS = ["topk_degree", "greedy", "local_search", "milp", "sa", "flowscope"]

# Fig. 5: samplers in the frozen order, display names, colours (SA keeps the SA colour)
SAMPLER_ORDER = ["dwave_sa", "dwave_sqa", "dwave_rotor", "dwave_tabu",
                 "dwave_steepest", "dwave_random"]
SAMPLER_LABEL = {"dwave_sa": "SA", "dwave_sqa": "SQA (path-integral)",
                 "dwave_rotor": "rotor annealing", "dwave_tabu": "tabu search",
                 "dwave_steepest": "steepest descent", "dwave_random": "random sampler"}
SAMPLER_COLOR = {"dwave_sa": COLOR["sa"], "dwave_sqa": "#2a78d6",
                 "dwave_rotor": "#eb6834", "dwave_tabu": "#1baf7a",
                 "dwave_steepest": "#6250d6", "dwave_random": "0.45"}
SAMPLER_PANELS = [  # (column, y label, log y)
    ("opt_gap", "relative objective gap to reference", False),
    ("feasible_rate", r"feasible-sample rate ($|S| = k$)", False),
    ("wall_s", "median wall time (s)", True),
    ("n_distinct_elite", "distinct elite feasible sets", False),
]

ROWS: list[dict] = []      # long-format record of every plotted number


def _rec(figure, panel, series, x, y, lo=np.nan, hi=np.nan, n=np.nan, note=""):
    ROWS.append(dict(figure=figure, panel=panel, series=series, x=x,
                     y=float(y) if y is not None else np.nan,
                     y_lo=float(lo), y_hi=float(hi), n=n, note=note))


def _save(fig, outdir: Path, stem: str):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=300)
    print(f"  -> {outdir.as_posix()}/{stem}.pdf, .png")


def _boot_ci(x, n_boot, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    m = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _panel_tag(ax, text):
    ax.set_title(text, loc="left", fontsize=8.5, pad=4)


# ---------------------------------------------------------------------------
# Fig. 2 -- per-typology recall (frozen setting)
# ---------------------------------------------------------------------------
def fig2_typology(plt, outdir):
    df = pd.read_csv(TOPOLOGY_CSV)
    df = df[~df.method.isin(EXCLUDE)]
    methods = [m for m in TOPO_METHODS if m in set(df.method)]
    topos = [t for t in TOPOLOGY_ORDER if t in set(df.topology)]
    n = int(df.n_seeds.max())
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
    x = np.arange(len(topos))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        s = df[df.method == m].set_index("topology")
        mu = s.loc[topos, "recall_mean"].to_numpy()
        sd = s.loc[topos, "recall_std"].to_numpy()
        ax.bar(x - 0.4 + w * (i + 0.5), mu, w * 0.92, yerr=sd, capsize=1.8,
               color=COLOR[m], label=LABEL[m], error_kw=dict(lw=0.6))
        for t, a, b in zip(topos, mu, sd):
            _rec("fig2_typology", "main", m, t, a, a - b, a + b, n,
                 "mean +- 1 s.d. over seeds")
    ax.axhline(RANDOM_REF, ls="--", lw=0.8, color="0.3",
               label=rf"random reference ($k/N = {RANDOM_REF:.2f}$)")
    ax.set_xticks(x)
    ax.set_xticklabels([TYPOLOGY_LABELS[t] for t in topos])
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center",
               ncol=6, frameon=False, handlelength=1.4, columnspacing=1.0,
               fontsize=7)
    _save(fig, outdir, "fig2_typology")
    plt.close(fig)
    return methods, topos, n


def fig2_typology_p0_p2(plt, outdir):
    a = pd.read_csv(ABLATION_CSV)
    a = a[(a.epsilon == 0.05) & a.p.isin([0.0, 2.0]) & ~a.method.isin(EXCLUDE)]
    methods = [m for m in ABL_METHODS if m in set(a.method)]
    groups = TOPOLOGY_ORDER + ["legit_community"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.6), layout="constrained",
                             sharey=True)
    axes = axes.ravel()
    x = np.arange(len(methods))
    w = 0.38
    style = {2.0: dict(alpha=1.0, hatch=None), 0.0: dict(alpha=0.45, hatch="////")}
    for gi, (ax, g) in enumerate(zip(axes, groups)):
        for j, p in enumerate([2.0, 0.0]):
            s = a[(a.typology == g) & (a.p == p)].set_index("method").loc[methods]
            mu = s.recall_mean.to_numpy()
            err = np.vstack([mu - s.recall_lo.to_numpy(), s.recall_hi.to_numpy() - mu])
            ax.bar(x + (j - 0.5) * w, mu, w * 0.95,
                   color=[COLOR[m] for m in methods], edgecolor="0.2", lw=0.3,
                   yerr=err, capsize=1.5, error_kw=dict(lw=0.6), **style[p])
            for m, r in s.iterrows():
                _rec("fig2_typology_p0_p2", g, m, f"p={p:g}", r.recall_mean,
                     r.recall_lo, r.recall_hi, int(r.n_seeds),
                     "eps=0.05, seed-clustered 95% CI"
                     + ("; milp = CBC 15 s, not proved" if m == "milp" else ""))
        ax.axhline(RANDOM_REF, ls="--", lw=0.8, color="0.3")
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[m] for m in methods], rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=7)
        name = TYPOLOGY_LABELS[g] + (" (flag rate)" if g == "legit_community" else "")
        _panel_tag(ax, f"({chr(97 + gi)}) {name}")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        if gi % 3 == 0:
            ax.set_ylabel("recall")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    leg = axes[-1]
    leg.axis("off")
    handles = [Patch(fc="0.35", ec="0.2", lw=0.3, label=r"$p = 2$ (frozen)"),
               Patch(fc="0.35", ec="0.2", lw=0.3, alpha=0.45, hatch="////",
                     label=r"$p = 0$ (no reweighting)"),
               Line2D([], [], ls="--", lw=0.8, color="0.3",
                      label=rf"random reference ($k/N = {RANDOM_REF:.2f}$)")]
    handles += [Patch(fc=COLOR[m], label=LABEL[m]) for m in methods]
    leg.legend(handles=handles, loc="center", frameon=False, fontsize=7.5)
    _save(fig, outdir, "fig2_typology_p0_p2")
    plt.close(fig)
    return methods


# ---------------------------------------------------------------------------
# Fig. 3 -- paired statistics, grid family, seed-clustered CIs
# ---------------------------------------------------------------------------
def _contrast_label(c):
    a, b = [s.strip() for s in c.split(" - ")]
    return f"{LABEL[a]} $-$ {LABEL[b]}"


def fig3_paired(plt, outdir):
    t = pd.read_csv(PAIRED_CSV)
    t = t[t.family == "grid"].reset_index(drop=True)
    sa_first = t.contrast.str.startswith("sa - ")
    t = pd.concat([t[sa_first], t[~sa_first]], ignore_index=True)
    n_sa = int(sa_first.sum())
    ys = np.arange(len(t))[::-1].astype(float)
    ys[n_sa:] -= 0.6                    # visual gap between the two groups
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
    ax.axvline(0.0, color="0.45", lw=0.8, ls="--")
    ax.errorbar(t.mean_diff, ys, xerr=[t.mean_diff - t.ci_lo, t.ci_hi - t.mean_diff],
                fmt="o", ms=3.5, capsize=2.5, lw=1.0, color="0.15")
    xmax = float(t.ci_hi.max())
    for y, (_, r) in zip(ys, t.iterrows()):
        p = r.wilcoxon_p_seed
        if p >= 1e-3:
            ptxt = f"{p:.2g}"
        else:
            mant, ex = f"{p:.1e}".split("e")
            ptxt = rf"${mant} \times 10^{{{int(ex)}}}$"
        ax.annotate(rf"$p_\mathrm{{seed}}$ = {ptxt}", (xmax + 0.012, y),
                    va="center", fontsize=7, color="0.25", annotation_clip=False)
        _rec("fig3_paired_stats", "grid", r.contrast, "mean_diff", r.mean_diff,
             r.ci_lo, r.ci_hi, int(r.n_seeds),
             f"seed-clustered 95% CI; wilcoxon_p_seed={p:.4g}; "
             f"n_instances={int(r.n_instances)}")
    ax.set_yticks(ys)
    ax.set_yticklabels([_contrast_label(c) for c in t.contrast])
    ax.set_xlabel("paired recall difference (mean over 720 instances, "
                  "seed-clustered 95% CI)")
    ax.set_xlim(float(t.ci_lo.min()) - 0.02, xmax + 0.09)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    _save(fig, outdir, "fig3_paired_stats")
    plt.close(fig)
    return t


# ---------------------------------------------------------------------------
# Fig. 4 -- scaling: (a) recall vs N, (b) wall clock by phase
# ---------------------------------------------------------------------------
def fig4_scaling(plt, outdir, nseeds, n_boot, rng):
    df = pd.read_csv(SCALING_CSV)
    df = df[~df.method.isin(EXCLUDE)]
    keep = sorted(df.seed.unique())[:nseeds]
    df = df[df.seed.isin(keep)]
    Ns = sorted(df.N.unique())
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")

    # (a) recall vs N
    methods = [m for m in SCALING_METHODS if m in set(df.method)]
    for m in methods:
        g = df[df.method == m]
        mu = np.array([g[g.N == n].recall.mean() for n in Ns])
        ci = [_boot_ci(g[g.N == n].recall, n_boot, rng) for n in Ns]
        lo, hi = map(np.array, zip(*ci))
        axA.plot(Ns, mu, lw=1.2, color=COLOR[m], label=LABEL[m], zorder=2)
        axA.fill_between(Ns, lo, hi, color=COLOR[m], alpha=0.15, lw=0)
        if m == "milp":
            proved = np.array([bool(g[g.N == n].milp_proved.all()) for n in Ns])
            axA.plot(np.array(Ns)[proved], mu[proved], "o", ms=3.5,
                     color=COLOR[m], zorder=3)
            axA.plot(np.array(Ns)[~proved], mu[~proved], "o", ms=3.5, mfc="white",
                     mec=COLOR[m], mew=1.0, zorder=3)
        else:
            axA.plot(Ns, mu, "o", ms=3.5, color=COLOR[m], zorder=3)
        for n, a_, l_, h_ in zip(Ns, mu, lo, hi):
            gn = g[g.N == n]
            note = "seed bootstrap 95% CI"
            if m == "milp":
                note += (f"; milp_proved {int(gn.milp_proved.sum())}/{len(gn)}"
                         f"; max wall {gn.wall_s_median.max():.2f} s")
            _rec("fig4_scaling", "a_recall", m, n, a_, l_, h_, len(gn), note)
    k = df.k.unique()
    if len(k) == 1:
        ref = k[0] / np.array(Ns, float)
        axA.plot(Ns, ref, ls=":", lw=0.9, color="0.45", label=r"random ($k/N$)")
        for n, r in zip(Ns, ref):
            _rec("fig4_scaling", "a_recall", "random_k_over_N", n, r, note=f"k={k[0]}")
    from matplotlib.lines import Line2D
    h, lab = axA.get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="o", ms=3.5, mfc="white",
                    mec=COLOR["milp"], mew=1.0))
    lab.append("MILP, time limit hit")
    axA.legend(h, lab, frameon=False, loc="center right",
               bbox_to_anchor=(1.0, 0.62), fontsize=7)
    axA.set_xlabel("network size $N$")
    axA.set_ylabel("recall")
    axA.set_ylim(-0.02, 1.04)
    axA.grid(alpha=0.25, lw=0.5)
    _panel_tag(axA, "(a)")

    # (b) wall clock by phase: the submitted panel (scaling.plot_scaling_phases)
    inst = (df.drop_duplicates(["N", "seed"]).groupby("N", as_index=False)
              .agg(t_aggregate=("t_aggregate", "mean"),
                   t_project=("t_project", "mean")).sort_values("N"))
    solv = (df[df.method == "sa"].groupby("N", as_index=False)
              .agg(t_solve=("t_solve", "mean")).sort_values("N"))
    # same series and wording as the submitted panel; the code name is set in
    # typewriter mathtext because the LM text underscore renders as a dot
    axB.plot(inst.N, inst.t_aggregate, marker="o", ms=3.5, lw=1.2, color="#1f77b4",
             label=r"aggregate ($\mathtt{build\_network}$)")
    axB.plot(inst.N, inst.t_project, marker="s", ms=3.5, lw=1.2, color="#d62728",
             label=r"project ($G'$ + objective matrix)")
    axB.plot(solv.N, solv.t_solve, marker="^", ms=3.5, lw=1.2, color="#2ca02c",
             label="solve (sa)")
    for _, r in inst.iterrows():
        _rec("fig4_scaling", "b_phase", "t_aggregate", int(r.N), r.t_aggregate,
             note="mean over seeds, s")
        _rec("fig4_scaling", "b_phase", "t_project", int(r.N), r.t_project,
             note="mean over seeds, s")
    for _, r in solv.iterrows():
        _rec("fig4_scaling", "b_phase", "t_solve_sa", int(r.N), r.t_solve,
             note="mean over seeds of the median repeat wall, s")
    merged = inst.merge(solv, on="N").sort_values("N")
    dom = merged[merged.t_project > merged.t_solve]
    crossover = float(dom.N.iloc[0]) if len(dom) else None
    if crossover is not None:
        axB.axvline(crossover, ls="--", color="0.35", lw=0.8)
    axB.set_yscale("log")
    axB.set_xlabel("network size $N$")
    axB.set_ylabel("wall-clock (s)")
    axB.grid(alpha=0.25, which="both", lw=0.4)
    axB.legend(frameon=False, fontsize=7, loc="lower right")
    _panel_tag(axB, "(b)")
    _save(fig, outdir, "fig4_scaling")
    plt.close(fig)
    return df, Ns, crossover


# ---------------------------------------------------------------------------
# Fig. 5 -- sampler diagnostics (four panels, no content change)
# ---------------------------------------------------------------------------
def fig5_sampler(plt, outdir):
    s = pd.read_csv(SAMPLER_SUMMARY_CSV)
    s = s[~s.sampler.isin(EXCLUDE)]
    samplers = [x for x in SAMPLER_ORDER if x in set(s.sampler)]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.4), layout="constrained")
    panels = []
    for i, (ax, (col, ylab, logy)) in enumerate(zip(axes.ravel(), SAMPLER_PANELS)):
        drawn = []
        for smp in samplers:
            g = s[s.sampler == smp].sort_values("N")
            y = g[col].to_numpy(float)
            if logy:                      # a 0 s timer reading cannot sit on a log axis
                y = np.where(y > 0, y, np.nan)
            ax.plot(g.N, y, "o-", ms=3.2, lw=1.1, color=SAMPLER_COLOR[smp],
                    label=SAMPLER_LABEL[smp])
            for n, v, yy in zip(g.N, g[col], y):
                _rec("fig5_sampler_diagnostics", col, smp, int(n), v,
                     note="not drawn (0 on log axis)" if np.isnan(yy) and v == 0 else "")
            if g[col].notna().any():
                drawn.append(smp)
        ax.set_xlabel("subproblem size $N$")
        ax.set_ylabel(ylab)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25, lw=0.5, which="both" if logy else "major")
        _panel_tag(ax, f"({chr(97 + i)})")
        bad = s[col].isna() | ((s[col] <= 0) if logy else False)
        panels.append((f"({chr(97 + i)})", col, ylab, logy, drawn,
                       {smp: [int(n) for n in sorted(s[(s.sampler == smp) & bad].N)]
                        for smp in samplers}))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=6, frameon=False,
               fontsize=7, handlelength=1.6, columnspacing=1.0)
    _save(fig, outdir, "fig5_sampler_diagnostics")
    plt.close(fig)
    return panels, samplers


# ---------------------------------------------------------------------------
# AMLSim -- fig_ibm_generalization with the display label rename
# ---------------------------------------------------------------------------
def fig_amlsim(plt, outdir):
    from ibm_experiment import plot_results
    res = pd.read_csv(IBM_RESULTS_CSV)
    curve = pd.read_csv(IBM_CURVE_CSV)
    typs = sorted(c[len("recall_"):] for c in res.columns
                  if c.startswith("recall_") and c != "recall_all")
    w = SimpleNamespace(by_typology={t: None for t in typs})
    fig = plot_results(res, curve, w, path=None, titles=False, figsize=(WIDTH, 3.0),
                       method_labels=AMLSIM_METHOD_LABELS,
                       typology_labels=AMLSIM_TYPOLOGY_LABELS)
    for ax in fig.axes:
        for txt in ax.texts:
            txt.set_fontsize(7)
        if ax.get_legend():
            for t in ax.get_legend().get_texts():
                t.set_fontsize(7)
    _save(fig, outdir, "fig_amlsim_generalization")
    plt.close(fig)
    for _, r in res.iterrows():
        for c in ["recall_all"] + [f"recall_{t}" for t in typs]:
            _rec("fig_amlsim_generalization", "left", AMLSIM_METHOD_LABELS.get(r.method, r.method),
                 c, r[c], n=int(r.budget_accounts), note=f"csv method key: {r.method}")
    return [AMLSIM_METHOD_LABELS.get(m, m) for m in res.method]


# ---------------------------------------------------------------------------
# Preprocessing leak (paper Fig. 7) -- results/epsilon_sweep.csv
# ---------------------------------------------------------------------------
NORM_LABEL = {"global_max": "global-max normalization",
              "robust": "robust normalization (frozen)"}
NORM_LS = {"global_max": "-", "robust": (0, (4, 2))}
LEAK_METHODS = ["topk_degree", "sa", "milp"]


def fig_leak(plt, outdir):
    """(a) recall vs prune threshold, colour = method, line style = normalization;
    (b) G' edges retained (left axis) and honest-background account survival
    (right axis). Means over 3 cells x 20 test seeds (60 instances)."""
    from matplotlib.lines import Line2D
    d = pd.read_csv(EPS_CSV)
    eps = sorted(d.epsilon.unique())
    norms = ["global_max", "robust"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained")
    rec = d.groupby(["norm", "method", "epsilon"]).recall.agg(["mean", "size"])
    for nm in norms:
        for m in LEAK_METHODS:
            s = rec.loc[(nm, m)].reindex(eps)
            axA.plot(eps, s["mean"], marker="o", ms=3.2, lw=1.2, ls=NORM_LS[nm],
                     color=COLOR[m])
            for e, r in s.iterrows():
                _rec("fig_leak", "a_recall", f"{nm}/{m}", e, r["mean"], n=int(r["size"]),
                     note="mean over 3 cells x 20 seeds")
    axA.set_xlabel(r"prune threshold $\varepsilon$")
    axA.set_ylabel("recall")
    axA.grid(alpha=0.25, lw=0.5)
    _panel_tag(axA, "(a)")

    inst = d.drop_duplicates(["cell_id", "seed", "norm", "epsilon"])
    st = inst.groupby(["norm", "epsilon"]).agg(
        gp_edges=("gp_edges", "mean"), honest=("honest_surv_frac", "mean"),
        n=("seed", "size"))
    axB2 = axB.twinx()
    axB2.spines["right"].set_visible(True)
    for nm in norms:
        s = st.loc[nm].reindex(eps)
        axB.plot(eps, s.gp_edges, marker="o", ms=3.2, lw=1.2, ls=NORM_LS[nm],
                 color="0.15")
        axB2.plot(eps, s.honest, marker="x", ms=4, lw=1.0, ls=NORM_LS[nm],
                  color="#c0392b")
        for e, r in s.iterrows():
            _rec("fig_leak", "b_edges", f"{nm}/gp_edges", e, r.gp_edges, n=int(r.n),
                 note="mean G' edge count over 60 instances")
            _rec("fig_leak", "b_survival", f"{nm}/honest_surv_frac", e, r.honest,
                 n=int(r.n), note="mean honest-background survival fraction")
    axB.set_xlabel(r"prune threshold $\varepsilon$")
    axB.set_ylabel("graph edges retained")
    axB2.set_ylabel("honest-background account survival", color="#c0392b")
    axB2.tick_params(axis="y", colors="#c0392b")
    axB.grid(alpha=0.25, lw=0.5)
    axB.legend(handles=[
        Line2D([], [], color="0.15", marker="o", ms=3.2, lw=1.2,
               label="edges (left axis)"),
        Line2D([], [], color="#c0392b", marker="x", ms=4, lw=1.0,
               label="survival (right axis)")],
        frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    _panel_tag(axB, "(b)")
    handles = [Line2D([], [], color="0.15", lw=1.2, ls=NORM_LS[nm],
                      label=NORM_LABEL[nm]) for nm in norms]
    handles += [Line2D([], [], color=COLOR[m], lw=1.2, marker="o", ms=3.2,
                       label=LABEL[m]) for m in LEAK_METHODS]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False,
               fontsize=7, handlelength=2.2, columnspacing=1.0)
    _save(fig, outdir, "fig_leak_rev")
    plt.close(fig)
    return st


# ---------------------------------------------------------------------------
# Mixed family: recall vs amount ratio (paper Fig. 8) -- benchmark_mixed.csv
# ---------------------------------------------------------------------------
MIXED_METHODS = ["topk_degree", "greedy", "local_search", "milp", "sa", "flowscope"]
DECOY_WORD = {2: "two", 3: "three"}


def fig_mixed(plt, outdir, n_boot):
    """Recall vs illicit-to-honest amount ratio, one panel per number of
    legitimate dense communities; shaded = seed-clustered 95% bootstrap CI
    (stats_clustered.clustered_mean_ci: resample the seeds, keep every instance
    of a drawn seed; RNG seed 0)."""
    from stats_clustered import clustered_mean_ci, seed_boot_index
    d = pd.read_csv(MIXED_CSV)
    d = d[~d.method.isin(EXCLUDE)]
    seeds = sorted(d.seed.unique())
    idx = seed_boot_index(len(seeds), n_boot, RNG_SEED)
    decoys = sorted(d.n_decoys.unique())
    ratios = sorted(d.amount_ratio.unique())
    methods = [m for m in MIXED_METHODS if m in set(d.method)]
    fig, axes = plt.subplots(1, len(decoys), figsize=(WIDTH, 2.8),
                             layout="constrained", sharey=True)
    per_cell = d.groupby(["n_decoys", "amount_ratio", "method"]).size()
    for gi, (ax, nd) in enumerate(zip(axes, decoys)):
        for m in methods:
            mu, lo, hi = [], [], []
            for r in ratios:
                c = d[(d.n_decoys == nd) & (d.amount_ratio == r) & (d.method == m)]
                pt, l_, h_ = clustered_mean_ci(c.recall.to_numpy(), c.seed.to_numpy(),
                                               seeds, idx)
                mu.append(pt); lo.append(l_); hi.append(h_)
                _rec("fig_mixed", f"n_decoys={nd}", m, r, pt, l_, h_, len(c),
                     f"seed-clustered 95% CI, {len(seeds)} seeds, {n_boot} draws")
            ax.plot(ratios, mu, marker="o", ms=3.2, lw=1.2, color=COLOR[m],
                    label=LABEL[m])
            ax.fill_between(ratios, lo, hi, color=COLOR[m], alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ratios)
        ax.set_xticklabels([f"{r:g}" for r in ratios])
        ax.minorticks_off()
        ax.set_xlabel("illicit-to-honest amount ratio")
        ax.grid(alpha=0.25, lw=0.5)
        _panel_tag(ax, f"({chr(97 + gi)}) {DECOY_WORD.get(nd, nd)} legitimate dense "
                       "communities")
    axes[0].set_ylabel("recall")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(methods), frameon=False, fontsize=7, handlelength=1.6,
               columnspacing=1.0)
    _save(fig, outdir, "fig_mixed_rev")
    plt.close(fig)
    return per_cell


# ---------------------------------------------------------------------------
# AMLSim over windows (paper Fig. 11) -- ibm_results_multiwindow.csv
# ---------------------------------------------------------------------------
DEPTH_STYLE = {20: dict(color="0.2", marker="o"), 40: dict(color="#8c6d31", marker="s")}


def fig_amlsim_windows(plt, outdir):
    """ibm_experiment.plot_multiwindow redrawn: per-window points, mean bar and
    min-max line per method and alert depth; one panel per metric."""
    df = pd.read_csv(IBM_MULTI_CSV)
    metrics = [("recall_all", "account recall (vs window ceiling)"),
               ("tx_cov_any", "transaction coverage (at least one endpoint flagged)")]
    methods = list(dict.fromkeys(df.method))
    budgets = sorted(df.max_candidates.unique())
    xs = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    for pi, (ax, (metric, ylab)) in enumerate(zip(axes, metrics)):
        for bi, b in enumerate(budgets):
            g = df[df.max_candidates == b]
            off = (bi - (len(budgets) - 1) / 2) * 0.18
            st = DEPTH_STYLE.get(b, dict(color=f"C{bi}", marker="o"))
            for mi, m in enumerate(methods):
                gm = g[g.method == m].dropna(subset=[metric])
                vals = gm[metric].to_numpy()
                if not len(vals):
                    continue
                ax.scatter(np.full(len(vals), mi + off), vals, s=10, alpha=0.6,
                           lw=0, label=(f"alert depth {b}" if mi == 0 else None), **st)
                mu = vals.mean()
                ax.plot([mi + off - 0.07, mi + off + 0.07], [mu, mu],
                        color=st["color"], lw=1.6)
                ax.plot([mi + off, mi + off], [vals.min(), vals.max()],
                        color=st["color"], lw=0.7, alpha=0.6)
                for t0, v in zip(gm.t_start, vals):
                    _rec("fig_amlsim_windows", metric, f"{m}|depth{b}", int(t0), v,
                         note="per-window point (x = t_start)")
                _rec("fig_amlsim_windows", metric, f"{m}|depth{b}", "mean", mu,
                     vals.min(), vals.max(), len(vals), "mean, min-max over windows")
        ax.set_xticks(xs)
        ax.set_xticklabels([AMLSIM_METHOD_LABELS.get(m, m) for m in methods],
                           fontsize=7)
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-0.5, len(methods) - 0.5)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        _panel_tag(ax, f"({chr(97 + pi)})")
    _save(fig, outdir, "fig_amlsim_windows_rev")
    plt.close(fig)
    return methods, budgets, sorted(df.t_start.unique())


# ---------------------------------------------------------------------------
# Cardinality penalty (paper Fig. 12) -- alpha_sweep.csv
# ---------------------------------------------------------------------------
def alpha_n_multiplier():
    """Mean of N / signal_alpha over the 20 sweep instances (sweep_alpha.sweep):
    the x position of the alpha = N marker, which the CSV does not store. Builds
    the instances only (no solve); returns (alpha_N_mult, mean signal_alpha)."""
    from benchmark import make_instance
    from qubo import signal_alpha
    from seeds import TEST_SEEDS
    from sweep_alpha import DEFAULT_CELL
    sigs, ratios = [], []
    for sd in TEST_SEEDS:
        inst = make_instance(DEFAULT_CELL, sd)
        a = signal_alpha(inst.objective("anomaly"), inst.k)
        sigs.append(a)
        ratios.append(inst.toy.params.N / a if a > 0 else np.nan)
    return float(np.nanmean(ratios)), float(np.nanmean(sigs))


def fig_alpha(plt, outdir):
    d = pd.read_csv(ALPHA_CSV).sort_values("alpha_mult")
    aN, sig = alpha_n_multiplier()
    csv_sig = float(d.loc[d.alpha_mult == 1.0, "alpha_value"].iloc[0])
    if not np.isclose(sig, csv_sig, rtol=0, atol=1e-9):
        raise SystemExit(f"rebuilt mean signal_alpha {sig} != CSV {csv_sig}")
    x = d.alpha_mult.to_numpy()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6), layout="constrained")
    ax.plot(x, d.recall, "o-", ms=3.5, lw=1.3, color=COLOR["sa"], label="recall (SA)")
    ax.plot(x, d.feasible_rate, "s--", ms=3.2, lw=1.0, color="0.45",
            label=r"feasible rate ($|S| = k$)")
    for a, r, f in zip(x, d.recall, d.feasible_rate):
        _rec("fig_alpha", "main", "recall", a, r, n=20, note="SA, 20 test seeds")
        _rec("fig_alpha", "main", "feasible_rate", a, f, n=20, note="SA, 20 test seeds")
    _rec("fig_alpha", "main", "marker_calibrated_alpha", 1.0, np.nan,
         note=f"mean calibrated alpha {sig:.6f}")
    _rec("fig_alpha", "main", "marker_alpha_eq_N", aN, np.nan,
         note="mean of N / calibrated alpha over 20 instances (rebuilt, no solve)")
    for xv, txt, c in [(1.0, r"calibrated $\alpha$", "0.2"),
                       (aN, r"$\alpha = N$", "#c0392b")]:
        ax.axvline(xv, ls=":", lw=1.0, color=c)
        ax.text(xv, 1.03, txt, color=c, fontsize=7.5, ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel(r"$\alpha$ (multiple of the calibrated value, Eq. (5))")
    ax.set_ylabel("recall / feasible rate")
    ax.grid(alpha=0.25, lw=0.5, which="both")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.62))
    _save(fig, outdir, "fig_alpha_rev")
    plt.close(fig)
    return aN, sig


# ---------------------------------------------------------------------------
# Budget sweep (paper Fig. 13) -- k_sweep.csv
# ---------------------------------------------------------------------------
K_METHODS = ["topk_degree", "greedy", "milp", "sa"]


def fig_k(plt, outdir):
    """Recall (top) and precision (bottom) vs k/k*; one column per grid cell
    (amount ratio 1, 2, 8; background density 0.10; one legitimate dense
    community), each point the mean over the 20 test seeds."""
    d = pd.read_csv(K_CSV)
    cells = (d[["cell_id", "amount_ratio", "background_density", "n_decoys"]]
             .drop_duplicates().sort_values("amount_ratio"))
    methods = [m for m in K_METHODS if m in set(d.method)]
    g = (d.groupby(["cell_id", "k_mult", "method"])
           .agg(recall=("recall", "mean"), precision=("precision", "mean"),
                n=("seed", "nunique")).reset_index())
    fig, axes = plt.subplots(2, len(cells), figsize=(WIDTH, 4.3), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    for cj, c in enumerate(cells.itertuples()):
        gc = g[g.cell_id == c.cell_id]
        for row, metric in enumerate(("recall", "precision")):
            ax = axes[row][cj]
            for m in methods:
                s = gc[gc.method == m].sort_values("k_mult")
                ax.plot(s.k_mult, s[metric], marker="o", ms=3.0, lw=1.2,
                        color=COLOR[m], label=LABEL[m])
                for _, r in s.iterrows():
                    _rec("fig_k", f"{metric}|{c.cell_id}", m, r.k_mult, r[metric],
                         n=int(r.n), note="mean over seeds"
                         + ("; sa precision = last repeat (F4)"
                            if m == "sa" and metric == "precision" else ""))
            ax.axvline(1.0, ls="--", color="0.4", lw=0.8)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.25, lw=0.5)
            if row == 1:
                ax.set_xlabel(r"budget multiplier $k/k^{*}$")
            if cj == 0:
                ax.set_ylabel(metric)
            letter = chr(97 + row * len(cells) + cj)
            _panel_tag(ax, f"({letter}) amount ratio {c.amount_ratio:g}")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center",
               ncol=len(methods), frameon=False, fontsize=7, handlelength=1.6)
    _save(fig, outdir, "fig_k_rev")
    plt.close(fig)
    return cells, g


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="2 scaling seeds, 500 bootstrap draws, output to "
                         "results/revision/smoke/figures")
    ap.add_argument("--nseeds", type=int, default=None,
                    help="first n scaling seeds for Fig. 4a (default: all)")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--out-dir", dest="out_dir", default=None)
    args = ap.parse_args()
    nseeds = args.nseeds or (2 if args.smoke else 10**6)
    n_boot = 500 if args.smoke else args.boot
    outdir = Path(args.out_dir or ("results/revision/smoke/figures" if args.smoke
                                   else "figures/revision"))
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)   # LM font timestamps
    plt = _style()

    print("Fig. 2  per-typology recall (frozen p = 2, eps = 0.05)")
    m2, t2, n2 = fig2_typology(plt, outdir)
    print(f"  methods {m2}; typologies {[TYPOLOGY_LABELS[t] for t in t2]}; "
          f"error bars +-1 s.d. over {n2} seeds")
    if Path(ABLATION_CSV).exists():
        print("Fig. 2  p = 2 vs p = 0 (eps = 0.05)")
        fig2_typology_p0_p2(plt, outdir)
    else:
        print(f"  {ABLATION_CSV} absent: fig2_typology_p0_p2 skipped")

    print("Fig. 3  paired contrasts, grid family, seed-clustered CIs")
    t3 = fig3_paired(plt, outdir)
    with pd.option_context("display.width", 160):
        print(t3[["contrast", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p_seed",
                  "n_seeds"]].round(4).to_string(index=False))

    print("Fig. 4  scaling")
    d4, Ns, xc = fig4_scaling(plt, outdir, nseeds, n_boot, rng)
    mi = d4[d4.method == "milp"].groupby("N").agg(
        proved=("milp_proved", "sum"), n=("milp_proved", "size"),
        max_wall=("wall_s_median", "max"))
    print(f"  seeds {[int(s) for s in sorted(d4.seed.unique())]}; "
          f"N {[int(n) for n in Ns]}; methods "
          f"{sorted(d4.method.unique())}")
    print("  MILP proved / seeds and max wall (s) by N:")
    print("  " + mi.to_string().replace("\n", "\n  "))
    print(f"  projection > solve(sa) crossover: {xc}")

    print("Fig. 5  sampler diagnostics")
    panels, samplers = fig5_sampler(plt, outdir)
    for tag, col, ylab, logy, drawn, missing in panels:
        miss = {SAMPLER_LABEL[k]: v for k, v in missing.items() if v}
        print(f"  {tag} y-axis: \"{ylab}\"{' (log scale)' if logy else ''}  "
              f"[column {col}]")
        print(f"      series: {', '.join(SAMPLER_LABEL[x] for x in samplers)}"
              + (f"; not drawn (NaN{', or 0 on log axis' if logy else ''}) at N: "
                 f"{miss}" if miss else ""))
    if Path(SAMPLER_CSV).exists():
        tp = pd.read_csv(SAMPLER_CSV)
        tp = tp[~tp.sampler.isin(EXCLUDE)].drop_duplicates(["N", "seed"])
        print("  opt_gap reference proved optimal (MILP) per N: "
              + ", ".join(f"N={n}: {int(g.target_proved.sum())}/{len(g)}"
                          for n, g in tp.groupby("N")))

    if Path(IBM_RESULTS_CSV).exists() and Path(IBM_CURVE_CSV).exists():
        print("AMLSim  generalization figure (display labels)")
        print(f"  legend: {fig_amlsim(plt, outdir)}")
    else:
        print("  ibm_results CSVs absent: AMLSim figure skipped")

    print("Leak    preprocessing leak (paper Fig. 7)")
    st = fig_leak(plt, outdir)
    print("  " + st.round(3).to_string().replace("\n", "\n  "))

    print("Mixed   recall vs amount ratio (paper Fig. 8)")
    pc = fig_mixed(plt, outdir, n_boot)
    print(f"  instances per (n_decoys, ratio, method): {sorted(set(pc))}")

    print("AMLSim  multi-window (paper Fig. 11)")
    mw = fig_amlsim_windows(plt, outdir)
    print(f"  methods {mw[0]}; depths {mw[1]}; window starts {mw[2]}")

    print("Alpha   cardinality penalty (paper Fig. 12)")
    aN, sig = fig_alpha(plt, outdir)
    print(f"  mean calibrated alpha {sig:.6f} (matches CSV); alpha = N at "
          f"{aN:.4f} x calibrated")

    print("k       budget sweep (paper Fig. 13)")
    kc, _ = fig_k(plt, outdir)
    print("  columns: " + "; ".join(
        f"{r.cell_id} (amount ratio {r.amount_ratio:g}, density "
        f"{r.background_density:g}, {r.n_decoys} legitimate dense community)"
        for r in kc.itertuples()))

    data = pd.DataFrame(ROWS)
    data.to_csv(outdir / "revision_figures_data.csv", index=False)
    print(f"wrote {outdir.as_posix()}/revision_figures_data.csv ({len(data)} rows)")
