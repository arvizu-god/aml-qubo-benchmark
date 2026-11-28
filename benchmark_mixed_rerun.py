"""Rerun arms of the mixed hard family with the fixed run_method (reviewer C4, C1).

Purpose
-------
C4 cost model. The frozen results/benchmark_mixed.csv was made before the P1 fix of
benchmark_run.run_method (CLAUDE.md F4): for sa, recall is the mean over the repeats
but precision, f1 and decoy_caught come from the last repeat only. The cost model
prices decoy_caught (l), so the sa arm is rerun here with the fixed run_method, where
every set metric is the mean over repeats.

Step 7 of P5 (C1 trade-off in cost terms): the same family rerun at p = 0. At p != 2
THIS IS AN EXPLICIT ABLATION of the frozen preprocessing (CLAUDE.md rule 3): only the
directionality exponent p of Eq. (3) changes; robust normalization (log1p, 99th pct,
clip), epsilon = 0.05 and directionality mode with agg = max stay frozen. Nothing is
re-tuned.

Settings (same as the frozen mixed run). REPRODUCE.md section 2 gives
`benchmark_run.py --full --instance-family mixed --reads 250 --sweeps 1500
--repeats 3`, but the frozen sa rows are reproduced by the benchmark_run.py CLI
defaults reads 200, sweeps 1200, repeats 3 (checked 2026-11-28 on cell ratio 1,
decoys 2, seed 100: objective_best 104.3080 and mean recall 0.3576 match only at
200/1200 among 250/1500, 200/1200, 300/2000, 400/2500); milp_time_limit 15 =
run_grid default:
  cells   make_hard_mixed.mixed_cells(): amount_ratio {1, 2, 4, 8} x n_decoys {2, 3},
          density 0.10, N = 150, k = |ring| = 55
  seeds   seeds.TEST_SEEDS (100 to 119)
  sa      reads 200, sweeps 1200, 3 repeats with SA seeds 0, 1, 2 (run_method)
  others  solver defaults through run_method (deterministic, one run)
The frozen file used 3 repeats (sa recall x 55 x 3 is an integer on every row).

Difference from the frozen driver: run_method is called directly, not through
run_cell, so the per-instance 15 s MILP target (_opt_target) used only for opt_gap
and TTS is skipped. opt_gap, tts99_s, p_success and target_proved are not written.
All other run_method fields are unchanged.

Inputs   none (instances are generated from cell and seed).
Outputs  long CSV, one row per cell x seed x method (condition = p, epsilon):
         amount_ratio, background_density, n_decoys, seed, k, p, epsilon, method,
         feasible_rate, objective_best, objective_median, recall, precision, f1,
         decoy_caught, size_ok_rate, size_mean, milp_proved, wall_s_median,
         objective, feasible, note.
         Default --out results/revision/benchmark_mixed_sa_rerun.csv (p = 2, sa).
         --smoke writes to results/revision/smoke/.

Usage
-----
    python benchmark_mixed_rerun.py --smoke                       # 2 cells x 2 seeds, sa, p=2
    python benchmark_mixed_rerun.py                               # sa arm, p = 2
    python benchmark_mixed_rerun.py --p 0 --methods greedy local_search sa topk_degree \
        flowscope --out results/revision/benchmark_mixed_p0.csv
    python benchmark_mixed_rerun.py --methods topk_degree greedy local_search flowscope \
        --out results/revision/smoke/identity_p2.csv              # identity check
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from benchmark import EPSILON
from benchmark_run import run_method
from make_hard_mixed import make_mixed_instance, mixed_cells
from seeds import TEST_SEEDS

READS, SWEEPS, REPEATS, MILP_TL = 200, 1200, 3, 15.0
DROP = ("S", "_tts_cache")


def run(cells, seeds, methods, p: float, reads: int = READS,
        sweeps: int = SWEEPS, verbose: bool = True) -> pd.DataFrame:
    rows = []
    t0 = time.perf_counter()
    for ci, cell in enumerate(cells):
        for seed in seeds:
            inst = make_mixed_instance(cell, seed, p=p)
            for m in methods:
                r = run_method(m, inst, objective="anomaly", repeats=REPEATS,
                               reads=reads, sweeps=sweeps,
                               milp_time_limit=MILP_TL)
                for c in DROP:
                    r.pop(c, None)
                r.update(amount_ratio=cell.amount_ratio,
                         background_density=cell.background_density,
                         n_decoys=cell.n_decoys, seed=seed, k=inst.k, p=p,
                         epsilon=EPSILON, reads=reads, sweeps=sweeps,
                         repeats=REPEATS)
                rows.append(r)
        if verbose:
            print(f"  cell {ci + 1}/{len(cells)} ratio={cell.amount_ratio:g} "
                  f"decoys={cell.n_decoys} done ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
    df = pd.DataFrame(rows)
    front = ["amount_ratio", "background_density", "n_decoys", "seed", "k", "p",
             "epsilon", "method"]
    return df[front + [c for c in df.columns if c not in front]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--p", type=float, default=2.0,
                    help="directionality exponent (2 = frozen; other = ablation)")
    ap.add_argument("--methods", nargs="+", default=["sa"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--reads", type=int, default=READS)
    ap.add_argument("--sweeps", type=int, default=SWEEPS)
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS))
    ap.add_argument("--smoke", action="store_true",
                    help="2 cells x 2 seeds, output to results/revision/smoke/")
    args = ap.parse_args()

    cells = list(mixed_cells())
    seeds = list(TEST_SEEDS)[:args.nseeds]
    if args.smoke:
        cells, seeds = cells[:2], seeds[:2]
    if args.out is None:
        name = ("benchmark_mixed_sa_rerun.csv" if args.p == 2.0
                else f"benchmark_mixed_p{args.p:g}.csv")
        args.out = str(Path("results/revision") / ("smoke" if args.smoke else "")
                       / name)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    print(f"mixed rerun: {len(cells)} cells x {len(seeds)} seeds x "
          f"{len(args.methods)} methods {args.methods}, p={args.p:g}, "
          f"eps={EPSILON}, reads={args.reads}, sweeps={args.sweeps}, "
          f"repeats={REPEATS}",
          flush=True)
    t0 = time.perf_counter()
    df = run(cells, seeds, args.methods, args.p, args.reads, args.sweeps)
    df.to_csv(args.out, index=False)
    print(df.groupby("method")[["recall", "decoy_caught", "objective_median",
                                "wall_s_median"]].mean().round(4).to_string())
    print(f"wrote {args.out} ({len(df)} rows, {time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
