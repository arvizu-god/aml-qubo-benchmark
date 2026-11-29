"""Cost model, cost frontier and false-positive cost sensitivity (reviewer C4).

Purpose
-------
C4 asks for a precise definition of the false-positive cost and a sensitivity
analysis over false-positive cost definitions. On the mixed hard family every method
returns |S| = k = 55 = number of illicit accounts (feasible_rate 1.0 on every row),
so each selected set splits into
    hits = recall * k     illicit accounts found
    m    = k - hits       missed illicit accounts
    l    = decoy_caught   selected accounts from legitimate dense communities
    b    = k - hits - l   selected accounts from the honest background (= m - l)
The paper (Table 7, Fig. 8) prices a window as C = c_M m + c_L l (background false
positives free, c_B = 0). The general model here is
    C = c_M m + c_B b + c_L l,   c_M = 1,
which, because b = m - l, equals C = (1 + c_B) m + (c_L - c_B) l. For c_L > c_B the
winner is therefore the c_B = 0 winner at the effective ratio
r_eff = (1 + c_B) / (c_L - c_B); for c_L = c_B (uniform false-positive cost) the
ranking follows m (recall) alone.

Steps
  1. Per instance x method: hits, m, l, b; assert b >= 0.
  2. Per-method means with seed-clustered 95% CIs (resample the 20 test seeds with
     replacement, every cell of a sampled seed kept; CLAUDE.md C3).
  3. c_B = 0: lower convex hull in the (m, l) plane (both minimized; the chain from
     the minimum-m method to the minimum-l method). Crossover between consecutive
     hull members a (smaller m) and b: r = c_M / c_L = (l_a - l_b) / (m_b - m_a).
     CI: recompute the means and the crossover for the same pair on every seed draw
     (columns r_lo, r_hi; the reported, seed-clustered CI). Columns
     r_lo_instance, r_hi_instance give an instance-level paired bootstrap (the 160
     instances resampled as if independent, all methods with the same draw). That
     is how the paper's CIs were made: it reproduces [0.46, 0.66] and [0.98, 1.41],
     while the seed-clustered CIs are wider ([0.45, 0.67], [0.91, 1.53]). It is kept
     only to document the reproduction (user decision 2026-11-28); it ignores the
     repeated-seed structure (C3) and is not used for inference.
  4. Sensitivity grid c_B, c_L in [0, 3] (step 0.02): cost-minimizing method on the
     means, and the share of seed-bootstrap draws in which that method wins.
     Asserts: on c_L = c_B the winner is the minimum-m method; every grid winner
     equals the winner predicted by the hull crossovers at r_eff (c_L > c_B).

Inputs (selected by flags; each run writes all selected inputs to the outputs)
  frozen   results/benchmark_mixed.csv (always included). Its sa decoy_caught is the
           last repeat only (CLAUDE.md F4); kept to reproduce the paper's Table 7.
  rerun    --sa-rerun: frozen file with the sa rows replaced by
           results/revision/benchmark_mixed_sa_rerun.csv (fixed run_method, every
           set metric is the mean over 3 repeats).
  p0       --p0: results/revision/benchmark_mixed_p0.csv (p = 0 ablation of Eq. (3);
           greedy, local_search, sa, topk_degree, flowscope; no milp, see F14).
Stop gate (frozen input): per-method m and l must match Table 7 to 1 dp, the hull
must be {flowscope, greedy, topk_degree} and the crossovers 0.55 and 1.17 (2 dp);
otherwise the script exits with status 1 before writing anything.

Outputs
  results/revision/cost_instances.csv   long: input, amount_ratio, n_decoys, seed,
        method, recall, hits, m, l, b (one row per instance x method x input)
  results/revision/cost_frontier.csv    long: input, row_type (method | crossover),
        method (or pair "a|b"), mean + CI of recall, m, l, b, on_hull, hull_share
        (share of draws in which the method is on the hull), r, r_lo, r_hi,
        n_degenerate (draws with m_b <= m_a), r_lo_instance, r_hi_instance,
        n_degenerate_instance (paper-style instance-level CI, documentation only)
  results/revision/cost_sensitivity.csv input, c_B, c_L, winner, win_share,
        runner_up, rel_gap (runner-up cost / winner cost - 1)
  figures/revision/fig_cost_frontier{,_frozen,_p0}.{pdf,png}
  figures/revision/fig_cost_sensitivity{,_frozen,_p0}.{pdf,png}
        (unsuffixed = rerun input, the corrected sa metrics)
  --smoke writes everything to results/revision/smoke/ (coarse grid, few draws).

Usage
-----
    python cost_model.py --smoke                       # frozen only, quick
    python cost_model.py                               # frozen only
    python cost_model.py --sa-rerun --p0               # all three inputs (committed run)
    python cost_model.py --sa-rerun --figure-only fig_cost_sensitivity
                                   # redraw one figure, no CSV written; checks
                                   # the map against cost_sensitivity.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from seeds import TEST_SEEDS
from stats_clustered import seed_boot_index
from labels import METHOD_COLORS, METHOD_LABELS

K = 55
FROZEN = "results/benchmark_mixed.csv"
SA_RERUN = "results/revision/benchmark_mixed_sa_rerun.csv"
P0 = "results/revision/benchmark_mixed_p0.csv"
KEY = ["amount_ratio", "n_decoys", "seed", "method"]
METHODS = ["flowscope", "greedy", "local_search", "milp", "sa", "topk_degree"]
# display names and the fixed method -> colour map come from labels.py (C8):
# one name and one colour per method in every figure of the paper
LABEL = METHOD_LABELS
COLOR = METHOD_COLORS
# Table 7 of the paper (m / l), the stop gate for the frozen input
TABLE7 = {"flowscope": (21.9, 12.6), "greedy": (26.8, 6.8),
          "local_search": (26.9, 6.9), "milp": (30.1, 5.2), "sa": (30.3, 5.1),
          "topk_degree": (31.3, 4.4)}
GATE_HULL = ["flowscope", "greedy", "topk_degree"]
GATE_R = {("flowscope", "greedy"): 1.17, ("greedy", "topk_degree"): 0.55}
RNG_SEED = 0
TOL = 1e-9


# ---------------------------------------------------------------------------
# 1. INPUTS AND PER-INSTANCE COUNTS
# ---------------------------------------------------------------------------
def load_input(name: str) -> pd.DataFrame:
    fr = pd.read_csv(FROZEN)
    if name == "frozen":
        df = fr
    elif name == "rerun":
        sa = pd.read_csv(SA_RERUN)
        assert (sa["method"] == "sa").all()
        rest = fr[fr["method"] != "sa"]
        assert len(sa) == (fr["method"] == "sa").sum(), "sa rerun row count"
        chk = sa[KEY].merge(fr[fr["method"] == "sa"][KEY], on=KEY, how="inner")
        assert len(chk) == len(sa), "sa rerun keys differ from the frozen sa rows"
        df = pd.concat([rest, sa], ignore_index=True)
    elif name == "p0":
        df = pd.read_csv(P0)
        assert (df["p"] == 0).all()
    else:
        raise ValueError(name)
    return df


def instance_counts(df: pd.DataFrame, name: str) -> pd.DataFrame:
    assert (df["k"] == K).all(), "k must be 55 on every row"
    assert (df["feasible_rate"] == 1.0).all(), "|S| = k needed for b = k - hits - l"
    if "size_mean" in df:
        sz = df["size_mean"].dropna()      # frozen rows predate this column
        assert np.allclose(sz, K), "mean |S| != k on a rerun row"
    out = df[KEY + ["recall"]].copy()
    out["hits"] = df["recall"] * K
    out["m"] = K - out["hits"]
    out["l"] = df["decoy_caught"].astype(float)
    out["b"] = K - out["hits"] - out["l"]
    assert (out["b"] >= -TOL).all(), f"b < 0 on {(out['b'] < -TOL).sum()} rows"
    out.insert(0, "input", name)
    return out


# ---------------------------------------------------------------------------
# 2. SEED-CLUSTERED MEANS
# ---------------------------------------------------------------------------
METRICS = ["recall", "m", "l", "b"]


def seed_sums(inst: pd.DataFrame, methods, seeds):
    """sums[s, j, q] and counts[s, j] over the cells of seed s, method j, metric q."""
    S, M, Q = len(seeds), len(methods), len(METRICS)
    sums = np.zeros((S, M, Q))
    cnts = np.zeros((S, M))
    g = inst.groupby(["seed", "method"])
    agg_s, agg_n = g[METRICS].sum(), g.size()
    for i, sd in enumerate(seeds):
        for j, mt in enumerate(methods):
            sums[i, j] = agg_s.loc[(sd, mt)].to_numpy()
            cnts[i, j] = agg_n.loc[(sd, mt)]
    return sums, cnts


def boot_means(sums, cnts, idx):
    """(n_boot, M, Q) means on seed draws idx (n_boot, S)."""
    out = np.empty((idx.shape[0], sums.shape[1], sums.shape[2]))
    for b0 in range(0, idx.shape[0], 2000):
        ii = idx[b0:b0 + 2000]
        out[b0:b0 + 2000] = (sums[ii].sum(axis=1)
                             / cnts[ii].sum(axis=1)[:, :, None])
    return out


# ---------------------------------------------------------------------------
# 3. FRONTIER
# ---------------------------------------------------------------------------
def lower_left_hull(m, l):
    """Indices of the lower convex hull of points (m, l) from the minimum-m point to
    the minimum-l point, ordered by increasing m. Both coordinates are minimized, so
    these are the methods that minimize r m + l for some r in (0, inf)."""
    order = sorted(range(len(m)), key=lambda i: (m[i], l[i]))
    hull = []
    for i in order:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = ((m[b] - m[a]) * (l[i] - l[a]) - (l[b] - l[a]) * (m[i] - m[a]))
            if cross <= 0:      # b is not strictly below segment a-i
                hull.pop()
            else:
                break
        hull.append(i)
    # drop points with equal m but larger l at the start
    lmin = int(np.argmin([l[i] for i in hull]))
    return hull[:lmin + 1]


def crossover(ma, la, mb, lb):
    """r = c_M / c_L at which a (smaller m) and b cost the same: r m_a + l_a =
    r m_b + l_b. NaN where m_b <= m_a (degenerate draw)."""
    dm = mb - ma
    return np.where(dm > 0, (la - lb) / np.where(dm > 0, dm, 1.0), np.nan)


def frontier(name, inst, seeds, n_boot):
    methods = [mt for mt in METHODS if mt in set(inst["method"])]
    sums, cnts = seed_sums(inst, methods, seeds)
    pt = sums.sum(axis=0) / cnts.sum(axis=0)[:, None]          # (M, Q)
    idx = seed_boot_index(len(seeds), n_boot, RNG_SEED)
    bm = boot_means(sums, cnts, idx)                            # (B, M, Q)
    lo, hi = np.percentile(bm, [2.5, 97.5], axis=0)
    qm, ql = METRICS.index("m"), METRICS.index("l")
    hull = lower_left_hull(pt[:, qm], pt[:, ql])
    hull_names = [methods[i] for i in hull]
    on_hull_draws = np.zeros(len(methods))
    for d in range(n_boot):
        for i in lower_left_hull(bm[d, :, qm], bm[d, :, ql]):
            on_hull_draws[i] += 1
    rows = []
    for j, mt in enumerate(methods):
        r = {"input": name, "row_type": "method", "method": mt,
             "on_hull": mt in hull_names, "hull_share": on_hull_draws[j] / n_boot,
             "n_instances": int(cnts[:, j].sum())}
        for q, met in enumerate(METRICS):
            r[met], r[f"{met}_lo"], r[f"{met}_hi"] = pt[j, q], lo[j, q], hi[j, q]
        rows.append(r)
    # instance-level paired bootstrap (the paper's original CI; NOT inferential,
    # it treats the instances of a seed as independent -- kept only to document
    # the reproduction of the paper's interval)
    keys = ["amount_ratio", "n_decoys", "seed"]
    wide_m = inst.pivot_table(index=keys, columns="method", values="m")
    wide_l = inst.pivot_table(index=keys, columns="method", values="l")
    n_inst = len(wide_m)
    iidx = np.random.default_rng(RNG_SEED).integers(0, n_inst, (n_boot, n_inst))
    for a, b in zip(hull[:-1], hull[1:]):
        rb = crossover(bm[:, a, qm], bm[:, a, ql], bm[:, b, qm], bm[:, b, ql])
        ok = np.isfinite(rb)
        r0 = float(crossover(pt[a, qm], pt[a, ql], pt[b, qm], pt[b, ql]))
        rlo, rhi = np.percentile(rb[ok], [2.5, 97.5])
        A, Bm = methods[a], methods[b]
        ri = crossover(wide_m[A].to_numpy()[iidx].mean(1),
                       wide_l[A].to_numpy()[iidx].mean(1),
                       wide_m[Bm].to_numpy()[iidx].mean(1),
                       wide_l[Bm].to_numpy()[iidx].mean(1))
        oki = np.isfinite(ri)
        ilo, ihi = np.percentile(ri[oki], [2.5, 97.5])
        rows.append({"input": name, "row_type": "crossover",
                     "method": f"{A}|{Bm}", "r": r0,
                     "r_lo": float(rlo), "r_hi": float(rhi),
                     "n_degenerate": int((~ok).sum()), "n_boot": n_boot,
                     "r_lo_instance": float(ilo), "r_hi_instance": float(ihi),
                     "n_degenerate_instance": int((~oki).sum())})
    return pd.DataFrame(rows), methods, pt, bm


def stop_gate(fr: pd.DataFrame) -> list:
    """Frozen-file reproduction of Table 7 and Fig. 8. Returns failure messages."""
    fails = []
    mrows = fr[fr["row_type"] == "method"].set_index("method")
    for mt, (m7, l7) in TABLE7.items():
        m, l = mrows.loc[mt, "m"], mrows.loc[mt, "l"]
        if round(m, 1) != m7 or round(l, 1) != l7:
            fails.append(f"Table 7 {mt}: m/l {m:.2f}/{l:.2f} vs {m7}/{l7}")
    hull = sorted(mrows.index[mrows["on_hull"]].tolist())
    if hull != GATE_HULL:
        fails.append(f"hull {hull} vs {GATE_HULL}")
    xr = fr[fr["row_type"] == "crossover"].set_index("method")
    for (a, b), r7 in GATE_R.items():
        key = f"{a}|{b}"
        if key not in xr.index or round(xr.loc[key, "r"], 2) != r7:
            fails.append(f"crossover {key}: "
                         f"{xr['r'].get(key, float('nan')):.3f} vs {r7}")
    return fails


# ---------------------------------------------------------------------------
# 4. SENSITIVITY
# ---------------------------------------------------------------------------
def costs(mlb, cB, cL):
    """mlb (..., M, 3) = (m, l, b); cB, cL broadcastable grids -> (..., M, *grid)."""
    m, l, b = mlb[..., 0], mlb[..., 1], mlb[..., 2]
    ext = (Ellipsis,) + (None,) * np.ndim(cB)
    return m[ext] + cB * b[ext] + cL * l[ext]


def sensitivity(name, methods, pt, bm, step, n_boot_sens, fr_rows):
    grid = np.round(np.arange(0.0, 3.0 + step / 2, step), 10)
    cB, cL = np.meshgrid(grid, grid, indexing="ij")             # (G, G)
    qi = [METRICS.index(q) for q in ("m", "l", "b")]
    mlb = pt[:, qi]                                             # (M, 3)
    C = costs(mlb, cB, cL)                                      # (M, G, G)
    order = np.argsort(C, axis=0, kind="stable")
    win, run = order[0], order[1]
    cw = np.take_along_axis(C, win[None], 0)[0]
    cr = np.take_along_axis(C, run[None], 0)[0]
    bmlb = bm[:n_boot_sens][:, :, qi]                           # (B, M, 3)
    share = np.empty_like(cB)
    for i in range(len(grid)):                                  # chunk over c_B
        Cb = costs(bmlb, cB[i], cL[i])                          # (B, M, G)
        wb = np.argmin(Cb, axis=1)                              # (B, G)
        share[i] = (wb == win[i][None]).mean(axis=0)

    # uniform case c_L = c_B: C = (1 + c_B) m, so the minimum-m method wins
    jm = int(np.argmin(mlb[:, 0]))
    diag = np.isclose(cB, cL)
    assert (win[diag] == jm).all(), "uniform case: winner is not the minimum-m method"
    # analytic rule for c_L > c_B: winner at r_eff from the hull crossovers
    xr = fr_rows[fr_rows["row_type"] == "crossover"]
    hull = [methods.index(xr["method"].iloc[0].split("|")[0])] if len(xr) else [jm]
    hull += [methods.index(p.split("|")[1]) for p in xr["method"]]
    rs = xr["r"].to_numpy()                                     # decreasing in m order
    up = cL > cB + 1e-12
    reff = (1 + cB[up]) / (cL[up] - cB[up])
    # hull[0] (min m) wins for r_eff > rs[0], hull[1] for rs[1] < r_eff < rs[0], ...
    pos = np.searchsorted(-rs, -reff, side="right")
    pred = np.array(hull)[pos]
    near = np.zeros_like(reff, dtype=bool)
    for r in rs:
        near |= np.isclose(reff, r, rtol=1e-9)
    bad = (pred != win[up]) & ~near
    assert not bad.any(), f"analytic rule disagrees on {bad.sum()} grid points"
    low = ~up & ~diag
    low_rule = (win[low] == jm).all()

    df = pd.DataFrame({"input": name, "c_B": cB.ravel(), "c_L": cL.ravel(),
                       "winner": np.array(methods)[win.ravel()],
                       "win_share": share.ravel(),
                       "runner_up": np.array(methods)[run.ravel()],
                       "rel_gap": (cr / cw - 1).ravel()})
    info = {"uniform_winner": methods[jm], "n_diag": int(diag.sum()),
            "below_diag_all_min_m": bool(low_rule), "grid": grid,
            "win": win, "share": share, "methods": methods}
    return df, info


# ---------------------------------------------------------------------------
# 5. FIGURES
# ---------------------------------------------------------------------------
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
        "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": 300,
        "pdf.fonttype": 42})
    return plt


def _save(fig, outdir: Path, stem: str):
    # fixed figure width (no tight bbox): full text width 6.85 in
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=300)


def _place_labels(ax, fig, names, x, y, line_xy, fontsize=7):
    """Direct labels without overlaps: for each point (by decreasing y) try four
    offsets (up-right, down-right, up-left, down-left) and keep the one whose
    estimated text box overlaps the fewest markers, hull-line samples and labels
    already placed. Box size is estimated from the string length in points."""
    fig.canvas.draw()
    to_px = ax.transData.transform
    pt = fig.dpi / 72.0
    P = to_px(np.column_stack([x, y]))
    L = to_px(np.asarray(line_xy)) if len(line_xy) > 1 else np.empty((0, 2))
    samples = (np.concatenate([np.linspace(L[i], L[i + 1], 40)
                               for i in range(len(L) - 1)]) if len(L) > 1
               else np.empty((0, 2)))
    placed = []
    cands = [(6, 3, "left", "bottom"), (6, -3, "left", "top"),
             (-6, 3, "right", "bottom"), (-6, -3, "right", "top")]

    def box(px, w, h, c):
        dx, dy, ha, va = c
        x0 = px[0] + dx * pt - (w if ha == "right" else 0)
        y0 = px[1] + dy * pt - (h if va == "top" else 0)
        return x0, y0, x0 + w, y0 + h

    def hits(bx, pts, pad):
        return int(((pts[:, 0] > bx[0] - pad) & (pts[:, 0] < bx[2] + pad)
                    & (pts[:, 1] > bx[1] - pad) & (pts[:, 1] < bx[3] + pad)).sum())

    for i in sorted(range(len(names)), key=lambda i: -y[i]):
        w = 0.52 * fontsize * len(names[i].replace("$", "")) * pt
        h = 1.2 * fontsize * pt
        best = None
        for c in cands:
            bx = box(P[i], w, h, c)
            sc = 10 * hits(bx, np.delete(P, i, axis=0), 5 * pt)                 + hits(bx, samples, 1 * pt)
            sc += 10 * sum(not (bx[2] < q[0] or bx[0] > q[2] or bx[3] < q[1]
                                or bx[1] > q[3]) for q in placed)
            if best is None or sc < best[0]:
                best = (sc, c, bx)
        placed.append(best[2])
        dx, dy, ha, va = best[1]
        ax.annotate(names[i], (x[i], y[i]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va,
                    fontsize=fontsize, color="0.15")


def fig_frontier(fr_rows, outdir, stem):
    plt = _style()
    mr = fr_rows[fr_rows["row_type"] == "method"].set_index("method")
    xr = fr_rows[fr_rows["row_type"] == "crossover"]
    methods = mr.index.tolist()
    m, l = mr["m"].to_numpy(), mr["l"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 3.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, wspace=0.08)
    r = np.logspace(-1, 1, 400)
    Cr = r[None, :] * m[:, None] + l[:, None]
    rel = Cr / Cr.min(axis=0)
    for j, mt in enumerate(methods):
        hull = bool(mr.loc[mt, "on_hull"])
        ax1.plot(r, rel[j], color=COLOR[mt], lw=1.6 if hull else 1.1,
                 ls="-" if hull else (0, (4, 2)), label=LABEL[mt],
                 zorder=3 if hull else 2)
    for _, x in xr.iterrows():
        ax1.axvline(x["r"], color="0.35", ls=":", lw=0.8, zorder=1)
        ax1.text(x["r"], 1.0, f"{x['r']:.2f}", transform=ax1.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=7, color="0.25")
    ax1.set_xscale("log")
    ax1.set_xlim(r[0], r[-1])
    ax1.set_ylim(0.98, min(1.6, float(rel.max()) * 1.02))
    ax1.set_xlabel(r"Cost ratio $r = c_M / c_L$  ($c_B = 0$)")
    ax1.set_ylabel("Cost relative to best method")
    ax1.grid(alpha=0.2, lw=0.5)
    ax1.set_title("(a)", loc="left", fontsize=9, pad=10)

    hull_pts = mr[mr["on_hull"]].sort_values("m")
    ax2.plot(hull_pts["m"], hull_pts["l"], color="0.3", lw=0.9, zorder=1)
    for mt in methods:
        row = mr.loc[mt]
        on = bool(row["on_hull"])
        ax2.errorbar(row["m"], row["l"],
                     xerr=[[row["m"] - row["m_lo"]], [row["m_hi"] - row["m"]]],
                     yerr=[[row["l"] - row["l_lo"]], [row["l_hi"] - row["l"]]],
                     fmt="none", ecolor="0.7", elinewidth=0.6, capsize=0,
                     zorder=2)
        ax2.scatter(row["m"], row["l"], s=36 if on else 26,
                    marker="o" if on else "s", color=COLOR[mt],
                    edgecolor="white", linewidth=1.0, zorder=4 if on else 3)

    span = (m.max() - m.min()) or 1.0
    ax2.set_xlim(m.min() - 0.15 * span, m.max() + 0.25 * span)
    ax2.set_xlabel(r"Missed illicit accounts $m$")
    ax2.set_ylabel(r"Legitimate-community accounts flagged $l$")
    ax2.grid(alpha=0.2, lw=0.5)
    ax2.set_title("(b)", loc="left", fontsize=9, pad=10)
    _place_labels(ax2, fig, [LABEL[t] for t in methods], m, l,
                  hull_pts[["m", "l"]].to_numpy())
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower center",
               ncol=len(methods), frameon=False, handlelength=2.2,
               columnspacing=1.2)
    _save(fig, outdir, stem)
    plt.close(fig)


def fig_sensitivity(info, fr_rows, outdir, stem):
    plt = _style()
    plt.rcParams.update({"hatch.color": "0.2", "hatch.linewidth": 0.5})
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    methods, grid, win, share = (info["methods"], info["grid"], info["win"],
                                 info["share"])
    present = sorted(set(win.ravel().tolist()))
    cmap = ListedColormap([COLOR[mt] for mt in methods])
    step = grid[1] - grid[0]
    edges = np.concatenate([grid - step / 2, [grid[-1] + step / 2]])
    fig = plt.figure(figsize=(6.85, 3.3))
    ax = fig.add_axes([0.08, 0.13, 0.385, 0.385 * 6.85 / 3.3])   # square axes
    ax.pcolormesh(edges, edges, win.T, cmap=cmap, vmin=-0.5,
                  vmax=len(methods) - 0.5, shading="flat", alpha=0.85,
                  rasterized=True)
    if (share < 0.95).any():
        ax.contourf(grid, grid, share.T, levels=[0, 0.95], colors="none",
                    hatches=["//////"])
    ax.plot([0, 3], [0, 3], color="black", lw=1.0, ls="--")
    ax.text(2.45, 2.3, r"$c_L = c_B$", rotation=45, fontsize=7.5,
            ha="center", va="center")
    ax.axvline(0, color="black", lw=2.2, clip_on=False)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[0], edges[-1])
    ax.set_xlabel(r"Background false-positive cost $c_B / c_M$")
    ax.set_ylabel(r"Legitimate-community cost $c_L / c_M$")
    handles = [Patch(fc=COLOR[methods[i]], alpha=0.85, label=LABEL[methods[i]])
               for i in present]
    handles += [Patch(fc="white", ec="0.3", hatch="//////",
                      label="bootstrap win share $<$ 0.95"),
                Line2D([], [], color="black", ls="--", lw=1.0,
                       label=r"uniform cost: $c_L = c_B$"),
                Line2D([], [], color="black", lw=2.2,
                       label=r"$c_{\mathrm{B}} = 0$ (Fig. 9)")]
    ax.legend(handles=handles, frameon=False, loc="upper left",
              bbox_to_anchor=(1.04, 1.0), borderaxespad=0)
    _save(fig, outdir, stem)
    plt.close(fig)


def _figure_only(stem, infos, sens_all, res_dir, fig_dir):
    """Redraw one figure, write no CSV. For a sensitivity figure, check that the
    recomputed map (winner, win share) equals the committed cost_sensitivity.csv."""
    suffix = {"rerun": "", "frozen": "_frozen", "p0": "_p0"}
    for name, (info, fr_rows) in infos.items():
        if stem == f"fig_cost_frontier{suffix[name]}":
            fig_frontier(fr_rows, fig_dir, stem)
        elif stem == f"fig_cost_sensitivity{suffix[name]}":
            committed = res_dir / "cost_sensitivity.csv"
            if committed.exists():
                old = pd.read_csv(committed)
                old = old[old["input"] == name].reset_index(drop=True)
                new = next(s for s in sens_all if s["input"].iloc[0] == name)
                new = new.reset_index(drop=True)
                same = (len(old) == len(new)
                        and np.allclose(old[["c_B", "c_L"]], new[["c_B", "c_L"]])
                        and (old["winner"] == new["winner"]).all()
                        and np.array_equal(old["win_share"].to_numpy(),
                                           new["win_share"].to_numpy()))
                print(f"map vs {committed.as_posix()} (input {name}): "
                      f"{len(new)} grid points, winner and win_share "
                      f"{'identical' if same else 'DIFFER'}")
                if not same:
                    raise SystemExit("sensitivity map changed; figure not drawn")
            fig_sensitivity(info, fr_rows, fig_dir, stem)
        else:
            continue
        print(f"redrew {fig_dir.as_posix()}/{stem}.pdf, .png (no CSV written)")
        return
    raise SystemExit(f"--figure-only {stem}: no such figure for inputs "
                     f"{list(infos)}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sa-rerun", action="store_true",
                    help=f"add the 'rerun' input ({SA_RERUN})")
    ap.add_argument("--p0", action="store_true", help=f"add the 'p0' input ({P0})")
    ap.add_argument("--nboot", type=int, default=10_000,
                    help="seed draws for the crossover CIs and mean CIs")
    ap.add_argument("--nboot-sens", type=int, default=1000,
                    help="seed draws for the sensitivity win shares")
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS))
    ap.add_argument("--smoke", action="store_true",
                    help="200 draws, step 0.1, outputs to results/revision/smoke/")
    ap.add_argument("--figure-only", dest="figure_only", default=None,
                    metavar="STEM",
                    help="redraw only this figure (e.g. fig_cost_sensitivity); "
                         "no CSV is written. A sensitivity map is compared "
                         "with the committed cost_sensitivity.csv.")
    args = ap.parse_args()
    if args.smoke:
        args.nboot, args.nboot_sens, args.step = 200, 200, 0.1
    res_dir = Path("results/revision/smoke" if args.smoke else "results/revision")
    fig_dir = Path("results/revision/smoke" if args.smoke else "figures/revision")
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(TEST_SEEDS)[:args.nseeds]

    names = ["frozen"] + (["rerun"] if args.sa_rerun else []) + \
        (["p0"] if args.p0 else [])
    inst_all, fr_all, sens_all, infos = [], [], [], {}
    for name in names:
        df = load_input(name)
        df = df[df["seed"].isin(seeds)]
        inst = instance_counts(df, name)
        fr_rows, methods, pt, bm = frontier(name, inst, seeds, args.nboot)
        if name == "frozen" and args.nseeds == len(TEST_SEEDS):
            fails = stop_gate(fr_rows)
            if fails:
                print("STOP GATE FAILED (frozen file does not reproduce the paper):")
                for f in fails:
                    print("  " + f)
                print(fr_rows.round(3).to_string())
                raise SystemExit(1)
            print("stop gate: Table 7, hull and crossovers reproduce from the "
                  "frozen file")
        sens, info = sensitivity(name, methods, pt, bm, args.step,
                                 args.nboot_sens, fr_rows)
        inst_all.append(inst)
        fr_all.append(fr_rows)
        sens_all.append(sens)
        infos[name] = (info, fr_rows)
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(f"\n== {name} ==")
            cols = ["method", "recall", "m", "m_lo", "m_hi", "l", "l_lo", "l_hi",
                    "b", "on_hull", "hull_share"]
            print(fr_rows[fr_rows["row_type"] == "method"][cols]
                  .round(3).to_string(index=False))
            print(fr_rows[fr_rows["row_type"] == "crossover"]
                  [["method", "r", "r_lo", "r_hi", "n_degenerate",
                    "r_lo_instance", "r_hi_instance"]]
                  .round(3).to_string(index=False))
            print(f"uniform case c_L = c_B: winner {info['uniform_winner']} on all "
                  f"{info['n_diag']} diagonal points; c_L < c_B all won by the "
                  f"minimum-m method: {info['below_diag_all_min_m']}")
            print("grid winners (share of grid):",
                  sens["winner"].value_counts(normalize=True).round(3).to_dict())
            print(f"min win_share {sens['win_share'].min():.3f}; share of grid with "
                  f"win_share < 0.95: {(sens['win_share'] < 0.95).mean():.3f}")

    if args.figure_only:
        _figure_only(args.figure_only, infos, sens_all, res_dir, fig_dir)
        return
    pd.concat(inst_all).to_csv(res_dir / "cost_instances.csv", index=False)
    pd.concat(fr_all).to_csv(res_dir / "cost_frontier.csv", index=False)
    pd.concat(sens_all).to_csv(res_dir / "cost_sensitivity.csv", index=False)
    for name, (info, fr_rows) in infos.items():
        suffix = {"rerun": "", "frozen": "_frozen", "p0": "_p0"}[name]
        fig_frontier(fr_rows, fig_dir, f"fig_cost_frontier{suffix}")
        fig_sensitivity(info, fr_rows, fig_dir, f"fig_cost_sensitivity{suffix}")
    print(f"\nwrote {res_dir}/cost_instances.csv, cost_frontier.csv, "
          f"cost_sensitivity.csv; figures in {fig_dir}/")


if __name__ == "__main__":
    main()
