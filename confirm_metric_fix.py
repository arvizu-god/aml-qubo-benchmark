"""Confirmation run of the per-repeat metric fix in run_method (reviewer C2).

Purpose
-------
After rev(C2) fixed benchmark_run.run_method (precision, F1, decoy_caught and |S|
are now per-repeat means, like recall), this reruns one frozen grid cell with
the fixed code and checks that, for sa, precision == recall and F1 == recall on
every instance and size_ok_rate == 1. topk_degree is the deterministic control.
Recall is also set side by side with the frozen rows of the same cell, for
information only (the frozen run used an older environment).

The benchmark_run CLI cannot select a single cell, so this calls run_cell.

Inputs
------
benchmark.make_instance (frozen preprocessing), results/benchmark_results.csv
(read-only, for the side-by-side recall).

Outputs
-------
results/revision/confirm_metric_fix.csv   one row per seed x method (long format)
(--smoke writes results/revision/smoke/confirm_metric_fix.csv)

Usage
-----
    python confirm_metric_fix.py                 # cell r=2, d=0.10, decoys=1, 20 test seeds
    python confirm_metric_fix.py --smoke         # 2 seeds, reads 50, sweeps 200
    python confirm_metric_fix.py --nseeds 5
Frozen solver settings (REPRODUCE.md): reads 250, sweeps 1500, repeats 3,
milp_time_limit 15 s for the shared target. SA seeds are fixed (seed = repeat).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import Cell
from benchmark_run import run_cell
from seeds import TEST_SEEDS

CELL = Cell(2.0, 0.10, 1)
METHODS = ["sa", "topk_degree"]
TOL = 1e-12


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="2 seeds, reads 50, sweeps 200, output under smoke/")
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS))
    ap.add_argument("--reads", type=int, default=250)
    ap.add_argument("--sweeps", type=int, default=1500)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        args.nseeds, args.reads, args.sweeps = min(args.nseeds, 2), 50, 200
    out = Path(args.out or ("results/revision/smoke/confirm_metric_fix.csv"
                            if args.smoke else
                            "results/revision/confirm_metric_fix.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = list(TEST_SEEDS)[:args.nseeds]

    t0 = time.perf_counter()
    df = run_cell(CELL, seeds, METHODS, objective="anomaly",
                  repeats=args.repeats, reads=args.reads, sweeps=args.sweeps,
                  milp_time_limit=15.0)
    df = df.drop(columns=["S"])
    df.insert(0, "condition", "smoke" if args.smoke else "frozen_settings")
    df.to_csv(out, index=False)
    print(f"cell r={CELL.amount_ratio:g} d={CELL.background_density:g} "
          f"decoys={CELL.n_decoys}, {len(seeds)} seeds, reads={args.reads} "
          f"sweeps={args.sweeps} repeats={args.repeats}  "
          f"({time.perf_counter() - t0:.0f}s)")

    sa = df[df["method"] == "sa"]
    checks = {
        "sa precision == recall (exact)": int((sa["precision"] == sa["recall"]).sum()),
        "sa |precision - recall| <= 1e-12": int(((sa["precision"] - sa["recall"]).abs() <= TOL).sum()),
        "sa |f1 - recall| <= 1e-12": int(((sa["f1"] - sa["recall"]).abs() <= TOL).sum()),
        "sa size_ok_rate == 1": int((sa["size_ok_rate"] == 1.0).sum()),
        "all size_ok_rate == 1": int((df["size_ok_rate"] == 1.0).sum()),
        "milp_proved is NaN": int(df["milp_proved"].isna().sum()),
    }
    for name, n in checks.items():
        tot = len(df) if name.startswith(("all", "milp")) else len(sa)
        print(f"  {name:36s} {n}/{tot}")

    fz = pd.read_csv("results/benchmark_results.csv")
    fz = fz[(fz.amount_ratio == CELL.amount_ratio)
            & (fz.background_density == CELL.background_density)
            & (fz.n_decoys == CELL.n_decoys) & fz.seed.isin(seeds)
            & fz.method.isin(METHODS)]
    cmp_ = df.merge(fz[["method", "seed", "recall", "precision"]],
                    on=["method", "seed"], suffixes=("", "_frozen"))
    for m in METHODS:
        c = cmp_[cmp_.method == m]
        print(f"  {m:12s} recall new {c.recall.mean():.4f} vs frozen "
              f"{c.recall_frozen.mean():.4f}; rows with equal recall "
              f"{int(np.isclose(c.recall, c.recall_frozen, atol=TOL, rtol=0).sum())}/{len(c)}; "
              f"frozen precision != recall on "
              f"{int(((c.precision_frozen - c.recall_frozen).abs() > TOL).sum())}/{len(c)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
