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
def plot_results(results: pd.DataFrame, curve: pd.DataFrame, w,
                 path: str | None = None):
    import matplotlib.pyplot as plt
    typs = sorted(w.by_typology.keys())
    cats = ["recall_all"] + [f"recall_{t}" for t in typs]
    catlab = ["all illicit"] + [t.replace("_", "-") for t in typs]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.8))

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
                label=m, color=colors.get(m, None))
    axL.axhline(1.0, ls="--", c="#cc3333", lw=1, alpha=0.8)
    axL.text(-0.4, 1.02, "recall ceiling = 1.00 (survived denoise)",
             ha="left", va="bottom", fontsize=8, color="#cc3333")
    axL.set_xticks(x)
    axL.set_xticklabels(catlab)
    axL.set_ylabel("account recall (matched flagged-account budget)")
    axL.set_ylim(0, 1.08)
    axL.legend(frameon=False, fontsize=8, loc="center right",
               bbox_to_anchor=(0.99, 0.6))
    axL.set_title("No magnitude-based detector recovers smurfed\ncycle/fan laundering",
                  fontsize=10)

    # right: candidate union recall vs alert depth
    axR.plot(curve["accounts_in_candidates"], curve["union_recall_all"],
             "-o", color="#2ca02c", label="all illicit")
    for t in typs:
        axR.plot(curve["accounts_in_candidates"], curve[f"union_recall_{t}"],
                 "-o", alpha=0.7, label=t.replace("_", "-"))
    axR.set_xlabel("accounts flagged (decomposition depth)")
    axR.set_ylabel("candidate-union recall")
    axR.set_ylim(0, 1.05)
    axR.legend(frameon=False, fontsize=8, loc="upper left")
    axR.set_title("Even the decomposition CEILING climbs slowly\n"
                  "with depth -- signal is dispersed, not dense", fontsize=10)

    fig.suptitle("IBM AMLSim generalization test: hardened pipeline on real, "
                 "out-of-distribution laundering", fontsize=11, y=1.02)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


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
    args = ap.parse_args()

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