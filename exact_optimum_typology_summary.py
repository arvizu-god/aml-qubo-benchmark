"""Exact-optimum study by typology: summary tables (reviewers C1, C2).

Purpose
-------
The frozen exact-optimum study (exact_optimum_recall.py, results/
exact_optimum_recall.csv) certifies the full-graph densest-k optimum only on
small instances that plant one scatter-gather ring plus one honest decoy (F8).
This script summarises the same study run on the other typologies and on the
Eq. (3) exponent p = 0 (exact_optimum_recall.py --typology ... --p ... --ties):

  long_cycle    p in {0, 2}
  mixing_pool   p in {0, 2}
  scatter_gather p = 0   (new)  and p = 2 (the FROZEN file, read-only)

C1: is the recall of the certified optimum, per typology, at or below what a
flow heuristic (flowscope) or the random reference k/N gets, with and without
the directionality reweighting? C2: separates proved optima (`proved`, the
HiGHS MIP gap certificate, cross-checked against brute force) from heuristic
values; reports how often local_search and sa reach the proved optimum.

p = 0 rows are an explicit ablation of the frozen preprocessing (CLAUDE.md
rule 3); everything else (robust normalization, epsilon = 0.05, agg = max,
amount_ratio 2.0, background density 0.10, one decoy, camouflage 0.3) is frozen.

Inputs (read-only, pandas)
--------------------------
results/exact_optimum_recall.csv                              scatter_gather, p=2
results/revision/exact_optimum_recall_<typology>_p<p>.csv     the five new runs
(--smoke reads results/revision/smoke/ for the new runs instead)

Outputs (in --out-dir, default results/revision; --smoke: results/revision/smoke)
---------------------------------------------------------------------------------
exact_optimum_typology_long.csv
    one row per typology x p x N x seed x method: k, recall, objective,
    exact_objective, reaches_opt (|objective - exact| <= 1e-6, the surrogate
    tolerance of exact_optimum_recall.py), proved, agree, n_optima
    (NaN for the frozen file, which has no tie census).
exact_optimum_typology_summary.csv
    one row per typology x p x N x method: n_instances, recall_mean, random_kN,
    reach_share (non-exact methods), n_proved and n_agree (exact rows),
    max_n_optima (exact rows).
exact_optimum_typology_pooled.csv
    one row per typology x p x contrast: pooled over N, paired difference
    recall(exact) - recall(other), seed-clustered 95% percentile bootstrap CI
    (resample seeds, keep all N of each sampled seed; 10,000 draws, rng 0;
    stats_clustered.clustered_mean_ci) and the exact Wilcoxon signed-rank p on
    the per-seed mean differences (stats_clustered.wilcoxon_exact). Contrasts:
    exact - flowscope (asked), exact - topk_degree.

Usage
-----
    python exact_optimum_typology_summary.py              # full, 10 seeds
    python exact_optimum_typology_summary.py --smoke      # smoke inputs, 500 draws
    python exact_optimum_typology_summary.py --nseeds 5   # first 5 seeds only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from small_instances import amount_bands
from stats_clustered import (clustered_mean_ci, seed_boot_index,
                             wilcoxon_exact, RNG_SEED, ROUND_DP)

FROZEN = "results/exact_optimum_recall.csv"
CONFIGS = [("scatter_gather", 2.0), ("scatter_gather", 0.0),
           ("long_cycle", 0.0), ("long_cycle", 2.0),
           ("mixing_pool", 0.0), ("mixing_pool", 2.0)]
CONTRASTS = [("exact", "flowscope"), ("exact", "topk_degree")]
REACH_TOL = 1e-6


def load(root: str, nseeds: int | None) -> pd.DataFrame:
    frames = []
    for typ, p in CONFIGS:
        if typ == "scatter_gather" and p == 2.0:
            path = Path(FROZEN)
        else:
            path = Path(root) / f"exact_optimum_recall_{typ}_p{p:g}.csv"
        if not path.exists():
            print(f"  missing {path}, skipped")
            continue
        d = pd.read_csv(path)
        d["typology"], d["p"], d["source"] = typ, p, str(path).replace("\\", "/")
        if "n_optima" not in d.columns:
            d["n_optima"] = np.nan
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    if nseeds is not None:
        keep = sorted(df["seed"].unique())[:nseeds]
        df = df[df["seed"].isin(keep)]
    ex = (df[df["method"] == "exact"]
          .set_index(["typology", "p", "N", "seed"])["objective"]
          .rename("exact_objective"))
    df = df.join(ex, on=["typology", "p", "N", "seed"])
    df["reaches_opt"] = (df["objective"] - df["exact_objective"]).abs() <= REACH_TOL
    cols = ["typology", "p", "N", "k", "seed", "method", "recall", "objective",
            "exact_objective", "reaches_opt", "proved", "agree", "n_optima",
            "decoy_caught", "source"]
    return df[cols].sort_values(["typology", "p", "N", "seed", "method"])


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["typology", "p", "N", "method"], as_index=False)
    out = g.agg(k=("k", "first"), n_instances=("seed", "nunique"),
                recall_mean=("recall", "mean"),
                reach_share=("reaches_opt", "mean"),
                n_proved=("proved", "sum"), n_agree=("agree", "sum"),
                max_n_optima=("n_optima", "max"))
    out["random_kN"] = out["k"] / out["N"]
    is_ex = out["method"] == "exact"
    out.loc[is_ex, "reach_share"] = np.nan
    out.loc[~is_ex, ["n_proved", "max_n_optima"]] = np.nan
    return out


def pooled(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    for (typ, p), sub in df.groupby(["typology", "p"]):
        wide = sub.pivot_table(index=["N", "seed"], columns="method",
                               values="recall")
        seeds = sorted(wide.index.get_level_values("seed").unique())
        idx = seed_boot_index(len(seeds), n_boot, RNG_SEED)
        for a, b in CONTRASTS:
            d = (wide[a] - wide[b]).round(ROUND_DP)
            lab = d.index.get_level_values("seed")
            mean, lo, hi = clustered_mean_ci(d.to_numpy(), lab, seeds, idx)
            per_seed = d.groupby(level="seed").mean().round(ROUND_DP)
            rows.append({"typology": typ, "p": p, "contrast": f"{a} - {b}",
                         "n_seeds": len(seeds), "n_pairs": int(d.notna().sum()),
                         "mean_diff": mean, "ci_lo": lo, "ci_hi": hi,
                         "wilcoxon_p_seed": wilcoxon_exact(per_seed.to_numpy()),
                         "n_boot": n_boot})
    return pd.DataFrame(rows)


def print_bands(Ns):
    print("== amount bands (amount_ratio 2.0, honest band (1, 10)) ==")
    for typ in ("scatter_gather", "long_cycle", "mixing_pool"):
        for N in Ns:
            b = amount_bands(N, typ)
            extra = (f", source_out {b['source_out']}" if "source_out" in b else "")
            print(f"  {typ:15s} N={N:>2} k={b['k']}  {b['shape']:28s} "
                  f"edge band {b['edge_band']}{extra}, decoy {b['decoy_band']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nseeds", type=int, default=None)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--out-dir", default=None, dest="out_dir")
    args = ap.parse_args()
    root = "results/revision/smoke" if args.smoke else "results/revision"
    out_dir = Path(args.out_dir or root)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_boot = 500 if args.smoke else args.boot

    df = load(root, args.nseeds)
    print_bands(sorted(df["N"].unique()))
    summ = summarise(df)
    pool = pooled(df, n_boot)
    df.to_csv(out_dir / "exact_optimum_typology_long.csv", index=False)
    summ.to_csv(out_dir / "exact_optimum_typology_summary.csv", index=False)
    pool.to_csv(out_dir / "exact_optimum_typology_pooled.csv", index=False)

    rec = summ.pivot_table(index=["typology", "p", "N"], columns="method",
                           values="recall_mean")
    reach = summ.pivot_table(index=["typology", "p", "N"], columns="method",
                             values="reach_share")
    ex = summ[summ["method"] == "exact"].set_index(["typology", "p", "N"])
    tab = pd.DataFrame({
        "k": ex["k"], "random_kN": ex["random_kN"],
        "rec_exact": rec["exact"], "rec_flowscope": rec["flowscope"],
        "rec_topk": rec["topk_degree"],
        "ls_reach": reach["local_search"], "sa_reach": reach["sa"],
        "proved": ex["n_proved"].astype(int).astype(str) + "/"
                  + ex["n_instances"].astype(str),
        "agree": ex["n_agree"].astype(int), "max_optima": ex["max_n_optima"],
    })
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n== per typology x p x N (means over seeds) ==")
        print(tab.round(3).to_string())
        print("\n== pooled over N, recall(exact) - recall(other), seed-clustered CI ==")
        print(pool.round(4).to_string(index=False))
    print(f"\nwrote {out_dir}/exact_optimum_typology_{{long,summary,pooled}}.csv")
