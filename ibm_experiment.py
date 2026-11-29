"""Generalization test of the hardened pipeline on the real IBM/AMLSim dataset.

Runs the SAME flow-aware decomposition + densest-k pipeline used on synthetic data,
unchanged, on a windowed slice of real laundering data, and scores it against two
controls on the IDENTICAL objective/budget:

  - weighted-degree baseline : top-|flagged| accounts by W~ degree (trivial control).
  - FlowScope-style deflation : repeated source->middle->dest flow blocks (the
    portfolio's flow detector) on the same graph.

Two metric families bridge the dataset's TRANSACTION labels to the pipeline's ACCOUNT
output (the label-mismatch trap):
  PRIMARY   laundering-transaction coverage : fraction of fraud tx with both / >=1
            endpoint flagged.
  SECONDARY account recall (overall + per typology) and precision.

Everything is scored against the window's recall CEILING (fraud accounts that survived
label-free denoising) -- you cannot recover what denoising discarded.

The backend is a CLASSICAL Ocean sampler by default ('sa'); ORBIT is reachable with
--backend orbit only in an ORBIT-enabled environment. The public demo and this script
need only the classical stack.

Outputs (to --out-dir):
  ibm_results.csv            : tidy per-method metrics.
  ibm_candidate_recall.csv   : union recall vs alert depth.
  ibm_alerts.csv             : the ranked alert queue (density pipeline).
  fig_ibm_generalization.png : the two-panel result figure.

Multi-window mode (E2.15, referee response plan Step 7)
-------------------------------------------------------
One window is insufficient evidence for a negative generalization claim.
Passing --t-starts (several disjoint window starts) and/or --budgets (several
alert depths, i.e. max_candidates values) switches to multi-window mode:

  python ibm_experiment.py --data-dir ibm --t-starts 5 15 25 35 45 \
      --budgets 20 40 --t-window 10 --backend sa

Per (window, budget): the SAME pipeline + controls at matched budget, scored
per window against that window's own recall ceiling. W~ is built once per
window and reused across budgets. Windows with no in-window fraud accounts
are recorded and skipped. Multi-window mode writes ONLY:

  ibm_results_multiwindow.csv : per-(window, budget, method) metric rows.
  fig_ibm_multiwindow.png     : per-window points with mean +- spread.

and never touches the frozen single-window artifacts. The default invocation
(no --t-starts, no --budgets) is byte-identical to the legacy single-window
behavior.
"""
from __future__ import annotations
import argparse
import os
import time
import numpy as np
import pandas as pd

from ibm_loader import load_amlsim, window_and_denoise


# ---------------------------------------------------------------------------
# metric helpers -------------------------------------------------------------
# ---------------------------------------------------------------------------
def _recall(flagged: set, target: set) -> float:
    return len(flagged & target) / len(target) if target else float("nan")


def tx_coverage(flagged: set, fraud_edges) -> tuple:
    """(both-endpoints, >=1-endpoint) coverage of the laundering transactions."""
    if not fraud_edges:
        return float("nan"), float("nan")
    both = sum(1 for s, d in fraud_edges if s in flagged and d in flagged)
    anyv = sum(1 for s, d in fraud_edges if s in flagged or d in flagged)
    return both / len(fraud_edges), anyv / len(fraud_edges)


def score_method(name, flagged, w, budget) -> dict:
    both, anyv = tx_coverage(flagged, w.fraud_edges)
    row = {"method": name, "budget_accounts": budget,
           "tx_cov_both": both, "tx_cov_any": anyv,
           "recall_all": _recall(flagged, w.ring),
           "precision": (len(flagged & w.ring) / len(flagged)) if flagged else float("nan")}
    for t, accts in sorted(w.by_typology.items()):
        row[f"recall_{t}"] = _recall(flagged, accts)
    return row


# ---------------------------------------------------------------------------
# the three detectors --------------------------------------------------------
# ---------------------------------------------------------------------------
def run_density_pipeline(prep, backend, expand_size, max_candidates,
                         reads, sweeps, seed, n_replicas):
    from pipeline import run_pipeline
    res = run_pipeline(prepared=prep, backend=backend, expand_size=expand_size,
                       max_candidates=max_candidates, reads=reads, sweeps=sweeps,
                       seed=seed, n_replicas=n_replicas)
    flagged = set()
    for a in res["alerts"]:
        flagged |= set(a.accounts)
    return res, flagged


def degree_baseline(W, budget) -> set:
    """Top-`budget` accounts by positive W~ weighted degree -- the trivial control."""
    wdeg = np.maximum(np.asarray(W, dtype=float), 0.0).sum(axis=1)
    return set(int(i) for i in np.argsort(-wdeg)[:budget])


def flowscope_deflation(G, budget, k_block=8, max_rounds=80, time_budget=120.0) -> set:
    """Repeated FlowScope-style flow blocks (find, remove, repeat) until ~`budget`
    accounts are flagged. The flow detector half of the portfolio, on the same graph."""
    from baselines import flowscope_topk
    flagged, H, t0 = set(), G.copy(), time.time()
    rounds = 0
    while (len(flagged) < budget and rounds < max_rounds
           and time.time() - t0 < time_budget and H.number_of_nodes() > 5):
        S, _ = flowscope_topk(H, k=k_block)
        if not S:
            break
        flagged |= set(int(x) for x in S)
        H.remove_nodes_from(S)
        rounds += 1
    return flagged


# ---------------------------------------------------------------------------
# candidate-recall vs alert depth (no solving) -------------------------------
# ---------------------------------------------------------------------------
def candidate_recall_curve(W, w, depths, expand_size) -> pd.DataFrame:
    from candidates import seed_and_expand
    rows = []
    for mc in depths:
        cands = seed_and_expand(W, expand_size=expand_size, max_candidates=mc)
        union = set()
        for c in cands:
            union |= set(c.nodes)
        row = {"max_candidates": mc, "accounts_in_candidates": len(union),
               "union_recall_all": _recall(union, w.ring)}
        for t, accts in sorted(w.by_typology.items()):
            row[f"union_recall_{t}"] = _recall(union, accts)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figure ---------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Display names for the `method` key (reviewer C8). The CSV key stays
# "density pipeline (QUBO)"; figures show the solver actually run (the
# classical SA backend, the default and the only public one).
METHOD_LABELS = {"density pipeline (QUBO)": "density pipeline (SA)"}


def plot_results(results: pd.DataFrame, curve: pd.DataFrame, w,
                 path: str | None = None, titles: bool = True,
                 figsize=(13, 4.8), method_labels: dict | None = None,
                 typology_labels: dict | None = None):
    """Two panels: matched-budget recall by method and typology, and candidate
    union recall vs alert depth. `w` needs only `.by_typology` (its keys).
    titles=False drops the axis titles and suptitle (revision figure style).
    method_labels / typology_labels: display-name maps (labels.py); None keeps
    METHOD_LABELS and the key with "_" -> "-" (the default output)."""
    import matplotlib.pyplot as plt
    mlab = METHOD_LABELS if method_labels is None else method_labels
    typs = sorted(w.by_typology.keys())

    def tlab(t):
        return (t.replace("_", "-") if typology_labels is None
                else typology_labels.get(t, t))
    cats = ["recall_all"] + [f"recall_{t}" for t in typs]
    catlab = ["all illicit"] + [tlab(t) for t in typs]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=figsize)

    # left: matched-budget recall by method and typology
    methods = list(results["method"])
    x = np.arange(len(cats))
    width = 0.8 / max(len(methods), 1)
    colors = {"density pipeline (QUBO)": "#2ca02c",
              "weighted-degree (control)": "#999999",
              "FlowScope deflation": "#1f77b4"}
    for j, m in enumerate(methods):
        rrow = results[results["method"] == m].iloc[0]
        vals = [rrow.get(c, np.nan) for c in cats]
        axL.bar(x + j * width - 0.4 + width / 2, vals, width,
                label=mlab.get(m, m), color=colors.get(m, None))
    axL.axhline(1.0, ls="--", c="#cc3333", lw=1, alpha=0.8)
    axL.text(-0.4, 1.02, "recall ceiling = 1.00 (survived denoise)",
             ha="left", va="bottom", fontsize=8, color="#cc3333")
    axL.set_xticks(x)
    axL.set_xticklabels(catlab)
    axL.set_ylabel("account recall (matched flagged-account budget)")
    axL.set_ylim(0, 1.08)
    axL.legend(frameon=False, fontsize=8, loc="center right",
               bbox_to_anchor=(0.99, 0.6))
    if titles:
        axL.set_title("No magnitude-based detector recovers smurfed\ncycle/fan laundering",
                      fontsize=10)

    # right: candidate union recall vs alert depth
    axR.plot(curve["accounts_in_candidates"], curve["union_recall_all"],
             "-o", color="#2ca02c", label="all illicit")
    for t in typs:
        axR.plot(curve["accounts_in_candidates"], curve[f"union_recall_{t}"],
                 "-o", alpha=0.7, label=tlab(t))
    axR.set_xlabel("accounts flagged (decomposition depth)")
    axR.set_ylabel("candidate-union recall")
    axR.set_ylim(0, 1.05)
    axR.legend(frameon=False, fontsize=8, loc="upper left")
    if titles:
        axR.set_title("Even the decomposition CEILING climbs slowly\n"
                      "with depth -- signal is dispersed, not dense", fontsize=10)
        fig.suptitle("IBM AMLSim generalization test: hardened pipeline on real, "
                     "out-of-distribution laundering", fontsize=11, y=1.02)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig




# ---------------------------------------------------------------------------
# E2.15 -- multi-window / multi-budget mode (referee response plan, Step 7) --
# ---------------------------------------------------------------------------
def run_window_budget(prep, w, args, max_candidates: int) -> list:
    """One (window, budget) arm: density pipeline at this alert depth, then the
    two controls at the pipeline's realized account budget. Returns tagged
    metric rows (list of dicts)."""
    res, flagged_d = run_density_pipeline(
        prep, args.backend, args.expand_size, max_candidates,
        args.reads, args.sweeps, args.seed, args.n_replicas)
    budget = len(flagged_d)
    flagged_deg = degree_baseline(prep.W, budget)
    flagged_fs = flowscope_deflation(prep.G, budget)
    rows = [score_method("density pipeline (QUBO)", flagged_d, w, budget),
            score_method("weighted-degree (control)", flagged_deg, w,
                         len(flagged_deg)),
            score_method("FlowScope deflation", flagged_fs, w,
                         len(flagged_fs))]
    for r in rows:
        r.update(t_start=w.meta["t_start"], t_window=w.meta["t_window"],
                 max_candidates=max_candidates,
                 recall_ceiling=w.recall_ceiling,
                 n_accounts=len(w.labels), n_fraud_accounts=len(w.ring),
                 n_fraud_tx=len(w.fraud_edges))
    return rows


def plot_multiwindow(df: pd.DataFrame, path: str) -> None:
    """Per-window points, mean +- min/max spread bars, one panel per metric.
    Marker shape encodes the budget (max_candidates). No titles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("recall_all", "account recall (vs window ceiling)"),
               ("tx_cov_any", "tx coverage (>=1 endpoint)")]
    methods = list(dict.fromkeys(df.method))
    budgets = sorted(df.max_candidates.unique())
    markers = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 3.6))
    axes = np.atleast_1d(axes)
    xs = np.arange(len(methods))
    for ax, (metric, label) in zip(axes, metrics):
        for bi, b in enumerate(budgets):
            g = df[df.max_candidates == b]
            off = (bi - (len(budgets) - 1) / 2) * 0.18
            for mi, m in enumerate(methods):
                vals = g[g.method == m][metric].dropna().values
                if not len(vals):
                    continue
                ax.scatter(np.full(len(vals), mi + off), vals, s=14,
                           marker=markers[bi % len(markers)], alpha=0.55,
                           color=f"C{bi}",
                           label=(f"depth {b}" if mi == 0 else None))
                mu = vals.mean()
                ax.plot([mi + off - 0.07, mi + off + 0.07], [mu, mu],
                        color=f"C{bi}", lw=2)
                ax.plot([mi + off, mi + off], [vals.min(), vals.max()],
                        color=f"C{bi}", lw=0.8, alpha=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([m.split(" (")[0] for m in methods],
                           fontsize=8, rotation=12)
        ax.set_ylabel(label)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8, frameon=False)
        ax.text(0.02, 0.96, f"({chr(ord('a') + list(axes).index(ax))})",
                transform=ax.transAxes, va="top", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {path}", flush=True)


def main_multiwindow(args) -> None:
    from pipeline import prepare

    t_starts = args.t_starts if args.t_starts is not None else [args.t_start]
    budgets = args.budgets if args.budgets is not None else [20, 40]

    os.makedirs(args.out_dir, exist_ok=True) if args.out_dir else None
    results_dir = args.out_dir or args.results_dir
    figures_dir = args.out_dir or args.figures_dir
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    tx, accounts, alerts = load_amlsim(args.data_dir)
    rows, skipped = [], []
    for t0 in t_starts:
        w = window_and_denoise(tx, alerts, t_start=t0, t_window=args.t_window,
                               k_core_k=args.k_core, max_nodes=args.max_nodes)
        print(f"\n{w.summary()}", flush=True)
        if not w.ring:
            print(f"  window t_start={t0}: no in-window fraud accounts -- "
                  f"skipped", flush=True)
            skipped.append(t0)
            continue
        t = time.time()
        prep = prepare(transactions=w.transactions, labels=w.labels,
                       pattern_of=w.pattern_of, objective="anomaly")
        print(f"  W~ {prep.W.shape} in {time.time() - t:.0f}s", flush=True)
        for mc in budgets:
            t = time.time()
            rows.extend(run_window_budget(prep, w, args, mc))
            print(f"  depth {mc}: done in {time.time() - t:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(results_dir, "ibm_results_multiwindow.csv")
    df.round(4).to_csv(out_csv, index=False)
    print(f"\nrows: {len(df)} -> {out_csv}"
          + (f"  (skipped windows: {skipped})" if skipped else ""), flush=True)

    print("\n== E2.15 mean +- std over windows, by method x depth ==")
    for metric in ("recall_all", "tx_cov_any", "tx_cov_both", "precision"):
        agg = df.groupby(["method", "max_candidates"])[metric] \
                .agg(["mean", "std", "count"]).round(3)
        print(f"\n  {metric}:")
        print(agg.to_string())

    plot_multiwindow(df, os.path.join(figures_dir, "fig_ibm_multiwindow.png"))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ibm")
    ap.add_argument("--results-dir", default="results",
                    help="CSVs go here (the notebook reads this dir)")
    ap.add_argument("--figures-dir", default="figures",
                    help="figure goes here (the notebook reads this dir)")
    ap.add_argument("--out-dir", default=None,
                    help="if set, overrides results/figures dirs; everything goes here")
    ap.add_argument("--t-start", type=int, default=45)
    ap.add_argument("--t-window", type=int, default=10)
    ap.add_argument("--k-core", type=int, default=2)
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--backend", default="sa", choices=["sa", "orbit"])
    ap.add_argument("--expand-size", type=int, default=28)
    ap.add_argument("--max-candidates", type=int, default=40)
    ap.add_argument("--reads", type=int, default=120)
    ap.add_argument("--sweeps", type=int, default=700)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--n-replicas", type=int, default=6)
    ap.add_argument("--t-starts", nargs="+", type=int, default=None,
                    help="E2.15 multi-window mode: several disjoint window "
                         "starts (each of width --t-window)")
    ap.add_argument("--budgets", nargs="+", type=int, default=None,
                    help="E2.15: several alert depths (max_candidates values); "
                         "default in multi-window mode: [20, 40]")
    args = ap.parse_args()

    if args.t_starts is not None or args.budgets is not None:
        return main_multiwindow(args)

    os.makedirs(args.out_dir, exist_ok=True) if args.out_dir else None
    results_dir = args.out_dir or args.results_dir
    figures_dir = args.out_dir or args.figures_dir
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    tx, accounts, alerts = load_amlsim(args.data_dir)
    w = window_and_denoise(tx, alerts, t_start=args.t_start, t_window=args.t_window,
                           k_core_k=args.k_core, max_nodes=args.max_nodes)
    print(w.summary(), flush=True)

    # build the honest objective W~ once; reuse it for every method ----------
    from pipeline import prepare, alerts_to_frame
    t = time.time()
    prep = prepare(transactions=w.transactions, labels=w.labels,
                   pattern_of=w.pattern_of, objective="anomaly")
    print(f"\nbuilt anomaly objective W~ {prep.W.shape} in {time.time()-t:.0f}s",
          flush=True)

    # 1) density pipeline (classical backend) -------------------------------
    t = time.time()
    res, flagged_d = run_density_pipeline(
        prep, args.backend, args.expand_size, args.max_candidates,
        args.reads, args.sweeps, args.seed, args.n_replicas)
    budget = len(flagged_d)
    print(f"density pipeline: {len(res['alerts'])} alerts, {budget} accounts "
          f"flagged, {time.time()-t:.0f}s", flush=True)

    # 2) controls at matched budget -----------------------------------------
    flagged_deg = degree_baseline(prep.W, budget)
    flagged_fs = flowscope_deflation(prep.G, budget)

    rows = [score_method("density pipeline (QUBO)", flagged_d, w, budget),
            score_method("weighted-degree (control)", flagged_deg, w, len(flagged_deg)),
            score_method("FlowScope deflation", flagged_fs, w, len(flagged_fs))]
    results = pd.DataFrame(rows)

    # 3) candidate-recall vs depth ------------------------------------------
    curve = candidate_recall_curve(prep.W, w, depths=[12, 30, 60, 120],
                                   expand_size=args.expand_size)

    # 4) persist -------------------------------------------------------------
    results.round(3).to_csv(os.path.join(results_dir, "ibm_results.csv"), index=False)
    curve.round(3).to_csv(os.path.join(results_dir, "ibm_candidate_recall.csv"),
                          index=False)
    alerts_to_frame(res["alerts"]).drop(columns="accounts").to_csv(
        os.path.join(results_dir, "ibm_alerts.csv"), index=False)
    plot_results(results, curve, w,
                 path=os.path.join(figures_dir, "fig_ibm_generalization.png"))

    print("\n== PRIMARY: laundering-transaction coverage (density pipeline) ==")
    r0 = results.iloc[0]
    print(f"  both endpoints flagged : {r0['tx_cov_both']:.3f}")
    print(f"  >=1 endpoint flagged   : {r0['tx_cov_any']:.3f}")
    print("\n== matched-budget recall by method ==")
    show = ["method", "budget_accounts", "recall_all"] + \
           [f"recall_{t}" for t in sorted(w.by_typology)]
    with pd.option_context("display.width", 200):
        print(results[show].round(3).to_string(index=False))
    print(f"\nwrote CSVs to {results_dir}/ and figure to {figures_dir}/", flush=True)


if __name__ == "__main__":
    main()