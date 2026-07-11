"""Generate the canonical hybrid-pipeline artifacts: decomposition-validity table /
figure and an end-to-end ranked alert queue with evidence bundles.

Usage:
    python run_pipeline_demo.py validity --nseeds 20
    python run_pipeline_demo.py alerts sa --seed 100 --reads 400 --sweeps 2500

Functions
---------
stage_validity(seeds, expand_size, max_candidates, ...) -> None : write the
    decomposition-validity results.
stage_alerts(backend, seed, amount_ratio, ...) -> None : write the alert queue +
    evidence bundle for one instance.
"""
from __future__ import annotations
import sys
import time
import numpy as np
import pandas as pd

# Ensure output directories exist (idempotent; data -> results/, images -> figures/).
from pathlib import Path
for _d in ("figures", "results"):
    Path(_d).mkdir(parents=True, exist_ok=True)


# ===========================================================================
# STAGE 1 -- DECOMPOSITION VALIDITY (classical, the first-class result) ------
# ===========================================================================
def stage_validity(seeds, expand_size: int, max_candidates: int,
                   amount_ratio: float, background_density: float,
                   n_decoys: int, p: float):
    from candidates import validity_over_seeds, plot_decomposition_validity

    t0 = time.time()
    summary, per_seed = validity_over_seeds(
        list(seeds), amount_ratio=amount_ratio,
        background_density=background_density, n_decoys=n_decoys,
        include_cycle=True, expand_size=expand_size,
        max_candidates=max_candidates, objective="anomaly", p=p)

    print("== decomposition validity (per-typology coverage, "
          f"{len(list(seeds))} seeds) ==")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string(index=False))

    overall_best = float(per_seed["overall_best"].mean())
    overall_union = float(per_seed["overall_union"].mean())
    mean_ncand = float(per_seed["n_candidates"].mean())
    mean_size = float(per_seed["mean_candidate_size"].mean())
    print(f"\nmean overall best-candidate recall (all illicit): {overall_best:.3f}")
    print(f"mean overall union recall        (all illicit): {overall_union:.3f}")
    print(f"mean #candidates / instance: {mean_ncand:.1f}, "
          f"mean candidate size: {mean_size:.1f} "
          f"(full graph N=100 -> ORBIT-sized subproblems)")

    title_extra = (f"hard cell r{amount_ratio:g}/d{background_density:g}/"
                   f"{n_decoys} decoy + long cycle, {summary['n_seeds'].max()} seeds; "
                   f"mean {mean_ncand:.1f} candidates/instance @ mean size "
                   f"{mean_size:.0f} (vs N=100)")
    plot_decomposition_validity(summary, "figures/fig_decomposition_validity.png",
                                title_extra=title_extra)

    summary.to_csv("results/decomposition_validity.csv", index=False)
    per_seed.to_csv("results/decomposition_validity_per_seed.csv", index=False)
    with open("results/decomposition_validity_summary.txt", "w") as f:
        f.write(f"seeds={list(seeds)}\n")
        f.write(f"expand_size={expand_size} max_candidates={max_candidates} "
                f"p={p}\n")
        f.write(f"cell: amount_ratio={amount_ratio} "
                f"background_density={background_density} n_decoys={n_decoys} "
                f"include_cycle=True\n")
        f.write(f"overall_best_candidate_recall={overall_best:.4f}\n")
        f.write(f"overall_union_recall={overall_union:.4f}\n")
        f.write(f"mean_n_candidates={mean_ncand:.3f}\n")
        f.write(f"mean_candidate_size={mean_size:.3f}\n")
        f.write(summary.to_string(index=False) + "\n")
    print(f"\nwrote figures/fig_decomposition_validity.png, "
          f"results/decomposition_validity*.csv ({time.time()-t0:.0f}s)")


# ===========================================================================
# STAGE 2 -- END-TO-END RANKED ALERT QUEUE (the analyst deliverable) --------
# ===========================================================================
def stage_alerts(backend: str, seed: int, amount_ratio: float,
                 background_density: float, n_decoys: int, expand_size: int,
                 max_candidates: int, max_alerts: int, reads: int, sweeps: int,
                 n_replicas: int, p: float):
    from data_generator import generate, hard_benchmark
    from pipeline import (run_pipeline, alerts_to_frame, format_alert,
                          pipeline_recall)

    t0 = time.time()
    params = hard_benchmark(amount_ratio=amount_ratio,
                            background_density=background_density,
                            n_decoys=n_decoys, include_cycle=True, seed=seed)
    toy = generate(seed=seed, params=params)
    ring = {a for a, l in toy.labels.items() if l == 1}

    beta_scale = 2.0 if backend == "sa" else 1.0
    res = run_pipeline(toy=toy, backend=backend, k="auto",
                       expand_size=expand_size, max_candidates=max_candidates,
                       max_alerts=max_alerts, reads=reads, sweeps=sweeps,
                       beta_scale=beta_scale, seed=seed, n_replicas=n_replicas,
                       objective="anomaly", p=p)
    alerts = res["alerts"]

    adf = alerts_to_frame(alerts)
    print(f"== ranked alert queue ({backend.upper()}, seed {seed}, "
          f"hard cell r{amount_ratio:g}/d{background_density:g}/"
          f"{n_decoys} decoy + cycle) ==")
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(adf.drop(columns="accounts").to_string(index=False))

    rec = pipeline_recall(res, ring)
    print("\n== end-to-end recall (stage-separated) ==")
    print(f"  candidate-gen union recall : {rec['candidate_union_recall']:.3f}  "
          f"(does decomposition preserve the launderers?)")
    print(f"  pipeline recall            : {rec['pipeline_recall']:.3f}  "
          f"(what survives the per-candidate densest-k)")
    print(f"  pipeline precision         : {rec['pipeline_precision']:.3f}")
    print(f"  alerts / flagged accounts  : {rec['n_alerts']} / "
          f"{rec['n_flagged_accounts']}")

    print("\n== top alert evidence bundle ==")
    top_txt = format_alert(alerts[0], labels=toy.labels) if alerts else "(no alerts)"
    print(top_txt)

    # persist the analyst-facing artifacts
    adf_out = adf.copy()
    adf_out["accounts"] = adf_out["accounts"].map(
        lambda xs: " ".join(str(x) for x in xs))
    adf_out.to_csv(f"results/pipeline_alerts_{backend}.csv", index=False)

    with open(f"results/pipeline_evidence_{backend}.txt", "w") as f:
        f.write(f"backend={backend} seed={seed} N={toy.params.N}\n")
        f.write(f"cell: amount_ratio={amount_ratio} "
                f"background_density={background_density} n_decoys={n_decoys} "
                f"include_cycle=True\n")
        f.write(f"candidate_union_recall={rec['candidate_union_recall']:.4f} "
                f"pipeline_recall={rec['pipeline_recall']:.4f} "
                f"pipeline_precision={rec['pipeline_precision']:.4f}\n")
        f.write(f"n_alerts={rec['n_alerts']} "
                f"n_flagged_accounts={rec['n_flagged_accounts']}\n\n")
        for a in alerts:
            f.write(format_alert(a, labels=toy.labels) + "\n\n")

    print(f"\nwrote results/pipeline_alerts_{backend}.csv, "
          f"results/pipeline_evidence_{backend}.txt ({time.time()-t0:.0f}s)", flush=True)


# ===========================================================================
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["validity", "alerts"])
    ap.add_argument("backend", nargs="?", default="sa", choices=["sa", "orbit"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--nseeds", type=int, default=20,
                    help="validity: number of TEST_SEEDS to average over")
    ap.add_argument("--amount-ratio", type=float, default=4.0)
    ap.add_argument("--background-density", type=float, default=0.10)
    ap.add_argument("--n-decoys", type=int, default=1)
    ap.add_argument("--expand-size", type=int, default=25)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--max-alerts", type=int, default=5)
    ap.add_argument("--reads", type=int, default=300)
    ap.add_argument("--sweeps", type=int, default=2000)
    ap.add_argument("--n-replicas", type=int, default=8)
    ap.add_argument("--p", type=float, default=2.0)
    args = ap.parse_args()

    if args.stage == "validity":
        from seeds import TEST_SEEDS
        stage_validity(list(TEST_SEEDS)[:args.nseeds], args.expand_size,
                       args.max_candidates, args.amount_ratio,
                       args.background_density, args.n_decoys, args.p)
    else:
        stage_alerts(args.backend, args.seed, args.amount_ratio,
                     args.background_density, args.n_decoys, args.expand_size,
                     args.max_candidates, args.max_alerts, args.reads,
                     args.sweeps, args.n_replicas, args.p)