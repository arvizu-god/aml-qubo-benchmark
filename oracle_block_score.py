"""Oracle block score: does each true typology block beat the best same-size set
found by local search on W~? (reviewer C1)

Purpose
-------
Feeds the second clause of the C1 decision rule ("the true cycle block scores below
the best set of the same size found by local search"). For each planted block B the
induced W~ weight of B itself (an oracle that knows the labels) is compared with the
best n = |B| account set local search finds on the same matrix. Done at the frozen
p = 2 and at p = 0 (no directionality reweighting). p = 0 is an ablation setting of
Eq. (3); epsilon = 0.05 and robust normalization stay frozen.

Instance: the Table 2 typology instance (topology_breakdown.hard_instance settings:
amount_ratio=4.0, background_density=0.10, n_decoys=1, include_cycle=True), N = 100,
on seeds.TEST_SEEDS (100 to 119). Groups and the instance builder come from
typology_survival.build.

Per seed x block x p:
  n            |B|
  obj_true     induced W~ weight of B  (solvers.induced)
  obj_found    induced weight of S_found = solvers.local_search_densest_k(W~, n,
               restarts=10, seed=LS_SEED).S  (greedy start + 9 random starts,
               1-swap hill climb; LS_SEED = 0 fixed)
  ratio        obj_true / obj_found
  true_wins    obj_true >= obj_found - 1e-9
  overlap      |S_found & B| / n
  legit_in_found  |S_found & legit_community|

Summary per block and p: mean ratio with a seed-clustered 95% percentile bootstrap
CI (stats_clustered.seed_boot_index / clustered_mean_ci, 10000 draws, rng 0; one
row per seed, so this resamples the 20 seeds), share of seeds where the true block
wins, mean overlap, mean legit_in_found.

Inputs   none (instances are generated from the seed).
Outputs  results/revision/oracle_block_score.csv          (one row per seed x block x p)
         results/revision/oracle_block_score_summary.csv  (one row per block x p)
         --smoke writes both to results/revision/smoke/.

Usage
-----
    python oracle_block_score.py --smoke         # 2 seeds, writes to smoke/
    python oracle_block_score.py                 # 20 test seeds
    python oracle_block_score.py --nseeds 10
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graph import build_gprime
from anomaly import build_anomaly_matrix
from solvers import induced, local_search_densest_k
from seeds import TEST_SEEDS
from stats_clustered import seed_boot_index, clustered_mean_ci
from typology_survival import build, EPS_FROZEN

BLOCKS = ["mixing_pool", "scatter_gather", "smurf_fan", "long_cycle",
          "legit_community"]
P_VALUES = [0.0, 2.0]
RESTARTS = 10
LS_SEED = 0
TOL = 1e-9
N_BOOT = 10_000
BOOT_RNG = 0


def run(seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        G, N, groups = build(seed)
        Gp = build_gprime(G, epsilon=EPS_FROZEN, normalize=True, norm="robust")
        legit = set(groups["legit_community"])
        for p in P_VALUES:
            W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
            for b in BLOCKS:
                B = groups[b]
                n = len(B)
                obj_true = induced(W, B)
                res = local_search_densest_k(W, n, restarts=RESTARTS, seed=LS_SEED)
                S = set(res.S)
                assert len(S) == n
                obj_found = induced(W, res.S)
                rows.append(dict(
                    seed=seed, block=b, p=p, n=n,
                    obj_true=obj_true, obj_found=obj_found,
                    ratio=obj_true / obj_found if obj_found > 0 else float("nan"),
                    true_wins=bool(obj_true >= obj_found - TOL),
                    overlap=len(S & set(B)) / n,
                    legit_in_found=len(S & legit),
                    S_found=" ".join(map(str, sorted(S)))))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, seeds) -> pd.DataFrame:
    idx = seed_boot_index(len(seeds), N_BOOT, BOOT_RNG)
    rows = []
    for b in BLOCKS:
        for p in P_VALUES:
            g = df[(df.block == b) & (df.p == p)]
            m, lo, hi = clustered_mean_ci(g.ratio, g.seed, seeds, idx)
            rows.append(dict(block=b, p=p, n_seeds=len(g), ratio_mean=m,
                             ratio_lo=lo, ratio_hi=hi,
                             true_wins_share=float(g.true_wins.mean()),
                             overlap_mean=float(g.overlap.mean()),
                             legit_in_found_mean=float(g.legit_in_found.mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="2 seeds, output to results/revision/smoke/")
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS),
                    help="first n of seeds.TEST_SEEDS (default 20)")
    ap.add_argument("--out-dir", dest="out_dir", default=None,
                    help="output folder (default results/revision)")
    args = ap.parse_args()

    nseeds = 2 if args.smoke else args.nseeds
    seeds = list(TEST_SEEDS)[:nseeds]
    out_dir = Path(args.out_dir or ("results/revision/smoke" if args.smoke
                                    else "results/revision"))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    df = run(seeds)
    summ = summarize(df, seeds)
    df.to_csv(out_dir / "oracle_block_score.csv", index=False)
    summ.to_csv(out_dir / "oracle_block_score_summary.csv", index=False)
    print(f"seeds {seeds[0]}..{seeds[-1]} (n={len(seeds)}), {len(df)} rows, "
          f"{time.perf_counter() - t0:.1f} s -> {out_dir}")

    pd.set_option("display.width", 200)
    print("\nsummary per block and p")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
