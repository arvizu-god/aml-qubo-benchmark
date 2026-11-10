"""Per-typology signal survival through the preprocessing pipeline (reviewer C1).

Purpose
-------
Measures, without solving anything, how much of each typology's internal weight
survives each preprocessing stage, so the effect of preprocessing can be separated
from the effect of the objective. This is a measurement script, not an ablation of
the reported pipeline: it rebuilds G' and W~ at non-frozen settings (epsilon 0,
no normalization, global_max normalization, p in {0, 0.5, 1}) only to measure them.
The frozen pipeline is stage S3 at p = 2.

Instance: the Table 2 typology instance, built as in topology_breakdown.hard_instance
(data_generator.hard_benchmark with amount_ratio=4.0, background_density=0.10,
n_decoys=1, include_cycle=True), N = 100, on seeds.TEST_SEEDS (100 to 119).

Groups: mixing_pool, scatter_gather, smurf_fan, long_cycle, legit_community,
honest_background (every account not in the other groups; pattern 'honest').

Stages (matrix on which pair weights are read):
  S0   G', no normalization, epsilon 0 (raw summed flow weights)
  S1   G', robust normalization (log1p, 99th pct, clip), epsilon 0
  S2   G', robust normalization, epsilon 0.05 (frozen pruning)
  S2g  G', global_max normalization, epsilon 0.05 (leaky legacy setting)
  S3   W~ = anomaly.build_anomaly_matrix(G, G'_S2, mode="directionality", p) for
       p in {0, 0.5, 1, 2}  (agg = max, frozen; p = 2 is the frozen value)

Per seed x group x stage (x p) the columns are:
  n_accounts      |group|
  n_pairs         |group| choose 2
  n_pairs_nonzero unordered pairs inside the group with weight > 0
  mean_pair_w     sum of pair weights / n_pairs (all pairs, zeros included)
  retained_vs_S1  mean_pair_w / mean_pair_w at S1 (same seed, same group)
  retained_vs_S2  mean_pair_w / mean_pair_w at S2 (= S3 at p = 0)
  contrast        mean_pair_w / honest_background mean_pair_w (same seed, stage, p)
  mean_d          mean directionality d_i over the group (anomaly.directionality;
                  depends on G only, so it is the same on every stage)

Inputs   none (instances are generated from the seed).
Outputs  results/revision/typology_survival.csv  (long format, one row per
         seed x group x stage x p), and a printed summary of means over seeds.
         --smoke writes to results/revision/smoke/ instead.

Usage
-----
    python typology_survival.py --smoke          # 2 seeds, writes to smoke/
    python typology_survival.py                  # 20 test seeds
    python typology_survival.py --nseeds 10
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_generator import generate, hard_benchmark
from to_network import build_network
from graph import build_gprime, weight_matrix
from anomaly import build_anomaly_matrix, directionality
from seeds import TEST_SEEDS

GROUPS = ["mixing_pool", "scatter_gather", "smurf_fan", "long_cycle",
          "legit_community", "honest_background"]
P_VALUES = [0.0, 0.5, 1.0, 2.0]
EPS_FROZEN = 0.05
INSTANCE = dict(amount_ratio=4.0, background_density=0.10, n_decoys=1,
                include_cycle=True)


def build(seed: int):
    """Directed graph G, N, and account groups for one typology instance.
    Same construction as topology_breakdown.hard_instance."""
    p = hard_benchmark(seed=seed, **INSTANCE)
    toy = generate(seed=seed, params=p)
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    N = toy.params.N
    by = toy.accounts_by_pattern
    groups = {g: list(by.get(g, [])) for g in GROUPS if g != "honest_background"}
    taken = set().union(*groups.values())
    groups["honest_background"] = sorted(a for a in range(N) if a not in taken)
    assert sorted(groups["honest_background"]) == sorted(by.get("honest", [])), \
        "honest_background differs from pattern 'honest'"
    return G, N, groups


def stage_matrices(G, N):
    """[(stage, p, matrix)] for one instance."""
    out = []
    Gp0 = build_gprime(G, epsilon=0.0, normalize=False)
    out.append(("S0", np.nan, weight_matrix(Gp0, N)))
    Gp1 = build_gprime(G, epsilon=0.0, normalize=True, norm="robust")
    out.append(("S1", np.nan, weight_matrix(Gp1, N)))
    Gp2 = build_gprime(G, epsilon=EPS_FROZEN, normalize=True, norm="robust")
    out.append(("S2", np.nan, weight_matrix(Gp2, N)))
    Gp2g = build_gprime(G, epsilon=EPS_FROZEN, normalize=True, norm="global_max")
    out.append(("S2g", np.nan, weight_matrix(Gp2g, N)))
    for p in P_VALUES:
        out.append(("S3", p, build_anomaly_matrix(G, Gp2, N,
                                                  mode="directionality", p=p)))
    return out


def group_stats(W, idx):
    """(n_pairs, n_pairs_nonzero, mean_pair_w) over unordered pairs inside idx."""
    idx = np.asarray(idx, dtype=int)
    n = len(idx)
    n_pairs = n * (n - 1) // 2
    if n_pairs == 0:
        return 0, 0, float("nan")
    sub = W[np.ix_(idx, idx)]
    iu = np.triu_indices(n, k=1)
    w = sub[iu]
    return n_pairs, int((w > 0).sum()), float(w.sum() / n_pairs)


def run(seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        G, N, groups = build(seed)
        d = directionality(G, N)
        for stage, p, W in stage_matrices(G, N):
            for g in GROUPS:
                n_pairs, nz, mw = group_stats(W, groups[g])
                rows.append(dict(seed=seed, group=g, stage=stage, p=p,
                                 n_accounts=len(groups[g]), n_pairs=n_pairs,
                                 n_pairs_nonzero=nz, mean_pair_w=mw,
                                 mean_d=float(d[groups[g]].mean())))
    df = pd.DataFrame(rows)
    key = ["seed", "group"]
    s1 = df[df.stage == "S1"].set_index(key)["mean_pair_w"]
    s2 = df[df.stage == "S2"].set_index(key)["mean_pair_w"]
    ix = pd.MultiIndex.from_frame(df[key])
    df["retained_vs_S1"] = df["mean_pair_w"].to_numpy() / s1.reindex(ix).to_numpy()
    df["retained_vs_S2"] = df["mean_pair_w"].to_numpy() / s2.reindex(ix).to_numpy()
    bg = (df[df.group == "honest_background"]
          .assign(pk=lambda x: x.p.fillna(-1))
          .set_index(["seed", "stage", "pk"])["mean_pair_w"])
    bix = pd.MultiIndex.from_arrays([df.seed, df.stage, df.p.fillna(-1)])
    df["contrast"] = df["mean_pair_w"].to_numpy() / bg.reindex(bix).to_numpy()
    cols = ["seed", "group", "stage", "p", "n_accounts", "n_pairs",
            "n_pairs_nonzero", "mean_pair_w", "retained_vs_S1", "retained_vs_S2",
            "contrast", "mean_d"]
    return df[cols]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    s = df.assign(stage_p=np.where(df.p.notna(),
                                   df.stage + "_p" + df.p.astype(str), df.stage))
    order = ["S0", "S1", "S2", "S2g"] + [f"S3_p{p}" for p in P_VALUES]
    m = (s.groupby(["group", "stage_p"], sort=False)
          [["n_pairs_nonzero", "mean_pair_w", "retained_vs_S1", "retained_vs_S2",
            "contrast", "mean_d"]].mean().reset_index())
    m["group"] = pd.Categorical(m.group, GROUPS, ordered=True)
    m["stage_p"] = pd.Categorical(m.stage_p, order, ordered=True)
    return m.sort_values(["group", "stage_p"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="2 seeds, output to results/revision/smoke/")
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS),
                    help="first n of seeds.TEST_SEEDS (default 20)")
    ap.add_argument("--out", default=None,
                    help="output CSV (default results/revision/typology_survival.csv)")
    args = ap.parse_args()

    nseeds = 2 if args.smoke else args.nseeds
    seeds = list(TEST_SEEDS)[:nseeds]
    out = Path(args.out or ("results/revision/smoke/typology_survival.csv"
                            if args.smoke
                            else "results/revision/typology_survival.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    df = run(seeds)
    df.to_csv(out, index=False)
    print(f"seeds {seeds[0]}..{seeds[-1]} (n={len(seeds)}), {len(df)} rows, "
          f"{time.perf_counter() - t0:.1f} s -> {out}")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print("\nmeans over seeds per group and stage")
    print(summary(df).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
