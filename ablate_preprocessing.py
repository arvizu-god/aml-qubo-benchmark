"""Preprocessing ablation: per-typology recall under p x epsilon, with a random
reference (reviewer C1, C10).

THIS IS AN EXPLICIT ABLATION of the frozen preprocessing (CLAUDE.md rule 3). The
directionality exponent p of Eq. (3) and the pruning threshold epsilon are varied;
everything else stays frozen (robust normalization: log1p, 99th percentile, clip;
directionality mode with agg = max). Nothing is re-tuned.

Purpose
-------
C1: separate the effect of the objective from the effect of preprocessing. The C1
decision rule (CLAUDE.md) is read off the density methods (greedy, local_search,
milp, sa) at p = 0, epsilon = 0.05: if their long-cycle recall stays at or below
the random level k/N = 0.40 (and the true cycle block scores below the best
same-size set, measured in oracle_block_score.py), the blind spot is attributed to
the objective; if the cycle recovers at p = 0, to the directionality reweighting.
C10: the "random" method gives the per-typology recall of a uniformly random
k-subset of all N accounts (1,000 draws per instance), the 0.40 reference.

Instance: the Table 2 typology instance, topology_breakdown.hard_instance(seed,
p=p, epsilon=eps) (amount_ratio 4.0, background_density 0.10, n_decoys 1,
include_cycle True), N = 100, k = |ring| = 40, seeds.TEST_SEEDS (100 to 119).

Conditions: p in {0, 0.5, 1, 2} x epsilon in {0, 0.05}; (p=2, eps=0.05) is frozen.
Methods (via topology_breakdown.instance_rows, same dispatch as the frozen table):
  greedy, local_search (solver defaults: 5 restarts, seed 0), topk_degree,
  milp (15 s time limit; backend CBC by default, --milp-backend to change;
        milp_proved = certified optimum, which CBC never issues). CBC at 15 s
        reproduces the frozen results/topology_breakdown.csv milp rows exactly;
        HiGHS at 15 s returns incumbents at about half the local_search objective
        (CLAUDE.md F14). The backend used is stored in column milp_backend.
  sa (400 reads, 2,500 sweeps, seed = instance seed),
  random (1,000 uniform k-subsets, rng = instance seed)   -> input_graph "W~"
  flowscope reads the raw directed graph G and does not depend on p or epsilon:
  run once per seed, rows copied to every condition    -> input_graph "G (raw)"
  (random reads no graph: input_graph "none".)

Inputs   none (instances are generated from the seed).
Outputs  results/revision/ablation_preprocessing.csv
            long: seed, p, epsilon, method, input_graph, typology, recall, size_ok,
            milp_proved, milp_backend (one row per seed x condition x method x typology; typology
            covers the four illicit typologies, OVERALL and legit_community)
         results/revision/ablation_preprocessing_summary.csv
            mean recall per condition x method x typology with a seed-clustered 95%
            percentile bootstrap CI (stats_clustered, 10,000 draws, rng 0)
         --smoke writes both to results/revision/smoke/.

Usage
-----
    python ablate_preprocessing.py --smoke            # 2 seeds, p {0,2}, eps 0.05
    python ablate_preprocessing.py                    # full grid, 20 test seeds
    python ablate_preprocessing.py --nseeds 5
    python ablate_preprocessing.py --report-only      # re-print report from CSVs
    python ablate_preprocessing.py --methods milp --update
        # rerun only the milp rows and replace them in the existing long CSV,
        # then rebuild the summary (smoke: add --smoke)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from seeds import TEST_SEEDS
from stats_clustered import seed_boot_index, clustered_mean_ci
from topology_breakdown import (hard_instance, instance_rows, ROW_ORDER,
                                TYPOLOGY_LABELS)

P_VALUES = [0.0, 0.5, 1.0, 2.0]
EPS_VALUES = [0.0, 0.05]
SMOKE_P = [0.0, 2.0]
SMOKE_EPS = [0.05]
W_METHODS = ["greedy", "local_search", "milp", "sa", "topk_degree", "random"]
METHOD_ORDER = ["flowscope", "greedy", "local_search", "milp", "sa",
                "topk_degree", "random"]
DENSITY = ["greedy", "local_search", "milp", "sa"]
MILP_TIME_LIMIT = 15.0
MILP_BACKEND = "cbc"
SA_READS = 400
SA_SWEEPS = 2500
N_EXPECTED = 100
K_EXPECTED = 40
RANDOM_LEVEL = K_EXPECTED / N_EXPECTED
N_BOOT = 10_000
BOOT_RNG = 0
FROZEN = (2.0, 0.05)
LONG_NAME = "ablation_preprocessing.csv"
SUMMARY_NAME = "ablation_preprocessing_summary.csv"


def input_graph(m: str) -> str:
    return {"flowscope": "G (raw)", "random": "none"}.get(m, "W~")


def run(seeds, p_values, eps_values, out_path: Path | None = None,
        methods=METHOD_ORDER, milp_backend: str = MILP_BACKEND) -> pd.DataFrame:
    w_methods = [m for m in W_METHODS if m in methods]
    rows = []
    for seed in seeds:
        t_seed = time.perf_counter()
        # flowscope: raw G only, one run per seed, copied to every condition
        W0, ring0, pats0, G0, _, legit0 = hard_instance(seed)
        fs = (instance_rows(seed, W0, ring0, pats0, legit0, G0, ["flowscope"])
              if "flowscope" in methods else [])
        timings = []
        for p in p_values:
            for eps in eps_values:
                t0 = time.perf_counter()
                W, ring, pats, G, toy, legit = hard_instance(seed, p=p, epsilon=eps)
                assert W.shape[0] == N_EXPECTED, W.shape
                assert len(ring) == K_EXPECTED, len(ring)
                assert ring == ring0 and legit == legit0
                rs = instance_rows(seed, W, ring, pats, legit, G, w_methods,
                                   milp_time_limit=MILP_TIME_LIMIT,
                                   reads=SA_READS, sweeps=SA_SWEEPS,
                                   milp_backend=milp_backend)
                for r in fs + rs:
                    rows.append(dict(r, p=p, epsilon=eps,
                                     input_graph=input_graph(r["method"]),
                                     milp_backend=(milp_backend
                                                   if r["method"] == "milp"
                                                   else None)))
                timings.append(time.perf_counter() - t0)
        print(f"seed {seed}: {time.perf_counter() - t_seed:.1f} s "
              f"(per condition {np.mean(timings):.1f} s)", flush=True)
        if out_path is not None:      # checkpoint after every seed
            _frame(rows).to_csv(out_path, index=False)
    return _frame(rows)


COLS = ["seed", "p", "epsilon", "method", "input_graph", "typology", "recall",
        "size_ok", "milp_proved", "milp_backend"]


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLS)


def merge_update(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Replace in `old` every row whose method appears in `new` (same seeds and
    conditions required), keep the rest, and return a frame in a fixed order."""
    meths = set(new.method)
    key = ["seed", "p", "epsilon"]
    old_cells = set(map(tuple, old[old.method.isin(meths)][key].drop_duplicates()
                        .to_numpy()))
    new_cells = set(map(tuple, new[key].drop_duplicates().to_numpy()))
    assert old_cells == new_cells, "update covers different seeds/conditions"
    old = old.reindex(columns=COLS)
    out = pd.concat([old[~old.method.isin(meths)], new], ignore_index=True)
    out["_m"] = out.method.map({m: i for i, m in enumerate(METHOD_ORDER)})
    out["_t"] = out.typology.map({t: i for i, t in enumerate(ROW_ORDER)})
    return (out.sort_values(["seed", "p", "epsilon", "_m", "_t"], kind="stable")
               .drop(columns=["_m", "_t"]).reset_index(drop=True))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    seeds = sorted(df.seed.unique())
    idx = seed_boot_index(len(seeds), N_BOOT, BOOT_RNG)
    out = []
    for (p, eps, m, t), g in df.groupby(["p", "epsilon", "method", "typology"],
                                        sort=False):
        mean, lo, hi = clustered_mean_ci(g.recall, g.seed, seeds, idx)
        proved = g.milp_proved.dropna()
        be = g.milp_backend.dropna().unique() if "milp_backend" in g else []
        out.append(dict(p=p, epsilon=eps, method=m, input_graph=g.input_graph.iloc[0],
                        milp_backend=",".join(map(str, be)) if len(be) else None,
                        typology=t, n_seeds=g.seed.nunique(), recall_mean=mean,
                        recall_lo=lo, recall_hi=hi,
                        size_ok_share=float(g.size_ok.astype(bool).mean()),
                        milp_proved_share=(float(proved.astype(bool).mean())
                                           if len(proved) else np.nan)))
    s = pd.DataFrame(out)
    s["_m"] = s.method.map({m: i for i, m in enumerate(METHOD_ORDER)})
    s["_t"] = s.typology.map({t: i for i, t in enumerate(ROW_ORDER)})
    return (s.sort_values(["p", "epsilon", "_m", "_t"]).drop(columns=["_m", "_t"])
             .reset_index(drop=True))


def _label(t: str) -> str:
    lab = TYPOLOGY_LABELS.get(t, t)
    return f"*{lab}*" if t in ("long_cycle", "mixing_pool") else lab


def report(s: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    f2 = lambda v: f"{v:.2f}"
    print("\n=== mean recall per condition (rows method, cols typology; "
          "*marked* = long cycle, mixing pool) ===")
    for (p, eps), g in s.groupby(["p", "epsilon"], sort=True):
        piv = g.pivot(index="method", columns="typology", values="recall_mean")
        piv = piv.reindex([m for m in METHOD_ORDER if m in piv.index])
        piv = piv[[t for t in ROW_ORDER if t in piv.columns]]
        piv.columns = [_label(c) for c in piv.columns]
        tag = "  (frozen)" if (p, eps) == FROZEN else ""
        print(f"\n-- p = {p:g}, epsilon = {eps:g}{tag}")
        print(piv.to_string(float_format=f2))
        mp = g[(g.method == "milp") & (g.typology == "OVERALL")]
        if len(mp):
            be = mp.milp_backend.iloc[0] if "milp_backend" in mp else "?"
            print(f"   milp backend {be}, proved share: "
                  f"{mp.milp_proved_share.iloc[0]:.2f}; "
                  f"size_ok share (all methods): {g.size_ok_share.min():.2f} min")

    print("\n=== C1 rule, first clause: long-cycle recall at p = 0, eps = 0.05 "
          f"vs random level {RANDOM_LEVEL:.2f} ===")
    c = s[(s.p == 0.0) & (s.epsilon == 0.05) & (s.typology == "long_cycle")]
    if len(c):
        c = c.set_index("method").reindex([m for m in METHOD_ORDER
                                           if m in set(c.method)])
        c = c[["recall_mean", "recall_lo", "recall_hi", "n_seeds"]].copy()
        c["mean<=0.40"] = c.recall_mean <= RANDOM_LEVEL + 1e-12
        c["lo>0.40"] = c.recall_lo > RANDOM_LEVEL
        print(c.to_string(float_format=lambda v: f"{v:.3f}"))
        d = c.loc[[m for m in DENSITY if m in c.index]]
        print(f"density methods with mean <= 0.40: {int(d['mean<=0.40'].sum())}"
              f"/{len(d)}; with CI lower bound > 0.40: {int(d['lo>0.40'].sum())}"
              f"/{len(d)}")

    print("\n=== epsilon: |recall(eps=0) - recall(eps=0.05)| vs CI width at "
          "eps = 0.05 (W~ methods, random excluded) ===")
    a = s[s.epsilon == 0.0].set_index(["p", "method", "typology"])
    b = s[s.epsilon == 0.05].set_index(["p", "method", "typology"])
    j = a[["recall_mean"]].merge(b[["recall_mean", "recall_lo", "recall_hi"]],
                                 left_index=True, right_index=True, how="inner",
                                 suffixes=("_eps0", "_eps005"))
    j = j[~j.index.get_level_values("method").isin(["flowscope", "random"])]
    if len(j):
        j["diff"] = j.recall_mean_eps0 - j.recall_mean_eps005
        j["ci_width"] = j.recall_hi - j.recall_lo
        j["exceeds"] = j["diff"].abs() > j.ci_width
        print(f"cells compared: {len(j)}; |diff| > CI width: {int(j.exceeds.sum())}; "
              f"max |diff| = {j['diff'].abs().max():.4f}; "
              f"min CI width = {j.ci_width.min():.4f}")
        if j.exceeds.any():
            print(j[j.exceeds].to_string(float_format=lambda v: f"{v:.3f}"))
    else:
        print("(no epsilon = 0 cells in this run)")

    print("\n=== C10: random reference at the frozen setting (p = 2, eps = 0.05) ===")
    r = s[(s.method == "random") & (s.p == FROZEN[0]) & (s.epsilon == FROZEN[1])]
    if len(r):
        r = r.set_index("typology").reindex([t for t in ROW_ORDER
                                             if t in set(r.typology)])
        print(r[["recall_mean", "recall_lo", "recall_hi", "n_seeds"]]
              .to_string(float_format=lambda v: f"{v:.4f}"))
        print(f"analytic k/N = {RANDOM_LEVEL:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="2 seeds, p in {0, 2}, eps 0.05, output to results/revision/smoke/")
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS),
                    help="first n of seeds.TEST_SEEDS (default 20)")
    ap.add_argument("--out-dir", dest="out_dir", default=None,
                    help="output folder (default results/revision)")
    ap.add_argument("--report-only", action="store_true",
                    help="read the summary CSV in out-dir and print the report")
    ap.add_argument("--methods", default=",".join(METHOD_ORDER),
                    help="comma-separated subset of " + ",".join(METHOD_ORDER))
    ap.add_argument("--milp-backend", dest="milp_backend", default=MILP_BACKEND,
                    choices=["cbc", "highs", "auto"],
                    help=f"MILP backend (default {MILP_BACKEND})")
    ap.add_argument("--update", action="store_true",
                    help="replace the rows of --methods in the existing long CSV "
                         "in out-dir instead of writing a new one")
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = set(methods) - set(METHOD_ORDER)
    if bad:
        ap.error(f"unknown methods {sorted(bad)}")

    out_dir = Path(args.out_dir or ("results/revision/smoke" if args.smoke
                                    else "results/revision"))
    if args.report_only:
        report(pd.read_csv(out_dir / SUMMARY_NAME))
        return
    nseeds = 2 if args.smoke else args.nseeds
    seeds = list(TEST_SEEDS)[:nseeds]
    p_values = SMOKE_P if args.smoke else P_VALUES
    eps_values = SMOKE_EPS if args.smoke else EPS_VALUES
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"seeds {seeds[0]}..{seeds[-1]} (n={len(seeds)}), p {p_values}, "
          f"eps {eps_values}, methods {methods}, milp backend {args.milp_backend}"
          f"{' (update)' if args.update else ''} -> {out_dir}", flush=True)
    long_path = out_dir / LONG_NAME
    if args.update:
        old = pd.read_csv(long_path)
        new = run(seeds, p_values, eps_values, out_dir / ("partial_" + LONG_NAME),
                  methods=methods, milp_backend=args.milp_backend)
        df = merge_update(old, new)
        assert len(df) == len(old), (len(df), len(old))
        (out_dir / ("partial_" + LONG_NAME)).unlink(missing_ok=True)
    else:
        df = run(seeds, p_values, eps_values, long_path, methods=methods,
                 milp_backend=args.milp_backend)
    df.to_csv(long_path, index=False)
    s = summarize(df)
    s.to_csv(out_dir / SUMMARY_NAME, index=False)
    print(f"{len(df)} long rows, {len(s)} summary rows, "
          f"{time.perf_counter() - t0:.1f} s total", flush=True)
    report(s)


if __name__ == "__main__":
    main()
