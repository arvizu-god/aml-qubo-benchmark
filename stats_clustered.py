"""Corrected master tables and seed-clustered paired statistics (reviewers C2, C3).

Purpose
-------
Re-analyses the frozen benchmark CSVs without solving anything.

  C2  The frozen precision, F1 and decoy_caught of stochastic methods (sa) came
      from the last of `repeats` runs while recall was the mean over runs
      (benchmark_run.run_method, fixed in rev(C2)). Because k == |ring| by
      construction and every repeat returned |S| == k (feasible_rate == 1.0),
      per-repeat precision equals per-repeat recall, so the corrected precision
      and F1 equal the recall. This script asserts both conditions and writes
      corrected master tables. It also separates proved optima from best-known
      values (target_proved) and recomputes the gap to the best-known objective.
  C3  The 20 test seeds are the inferential unit. Paired recall contrasts get a
      seed-clustered bootstrap CI (resample seeds, keep all cells of each sampled
      seed) and an exact Wilcoxon signed-rank test on the 20 per-seed mean
      differences (primary). The instance-level Wilcoxon (normal approximation)
      is kept as a secondary number. Recall differences are rounded to 12
      decimals before sign, median and rank statistics: recall is a multiple
      of 1/(k*repeats), and sa's float mean otherwise turns exact zeros and
      ties into 1e-17-sized differences. The within-instance objective-recall
      Spearman rho gets a seed-clustered CI, and a grid of computation variants
      is evaluated to find which one gives which published number.

No scipy: ranks come from objective_recall_corr._rankdata, the exact Wilcoxon
null is enumerated over all 2^n sign patterns with numpy, and the normal tail
uses math.erfc.

Inputs (read-only)
------------------
results/benchmark_results.csv   grid family, 36 cells x 20 seeds x 6 methods
results/benchmark_mixed.csv     mixed family, 8 cells x 20 seeds x 6 methods

Outputs (in --out-dir, default results/revision)
------------------------------------------------
master_table_corrected.csv        grid, one row per method
master_table_mixed_corrected.csv  mixed, one row per method
paired_stats_clustered.csv        one row per family x contrast
rho_clustered.csv                 one row per family x rho computation variant

Usage
-----
    python stats_clustered.py                       # full run, 10,000 draws
    python stats_clustered.py --smoke               # 500 draws, writes to results/revision/smoke
    python stats_clustered.py --smoke --nseeds 5    # smoke on the first 5 test seeds
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from objective_recall_corr import (CELL_KEYS, INSTANCE_KEYS, _rankdata,
                                   spearman_rho, within_instance_rho,
                                   stratified_bootstrap_mean)
from seeds import TEST_SEEDS

FAMILIES = {"grid": "results/benchmark_results.csv",
            "mixed": "results/benchmark_mixed.csv"}
MASTER_OUT = {"grid": "master_table_corrected.csv",
              "mixed": "master_table_mixed_corrected.csv"}
METHODS = ["topk_degree", "greedy", "local_search", "milp", "sa", "flowscope"]
CONTRASTS = ([("sa", m) for m in ("topk_degree", "milp", "greedy",
                                  "local_search", "flowscope")]
             + [("local_search", "flowscope"), ("greedy", "flowscope"),
                ("milp", "flowscope")])
RNG_SEED = 0
FLOAT_TOL = 1e-12      # float-rounding tolerance for precision == recall checks
BEST_TOL = 1e-9        # relative tolerance for "sets the best-known objective"
ROUND_DP = 12          # recall differences rounded to this many decimals


# ---------------------------------------------------------------------------
# 1. LOAD + STRUCTURAL ASSERTIONS
# ---------------------------------------------------------------------------
def load_family(path: str, nseeds: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    keep = list(TEST_SEEDS)[:nseeds]
    return df[df["seed"].isin(keep)].reset_index(drop=True)


def check_k_equals_ring() -> dict:
    """Build one instance per family (no solving) and confirm the builders set
    k = |ring|. The code sets k=len(ring) in both builders; this checks it."""
    from benchmark import Cell, make_instance
    from make_hard_mixed import mixed_cells, make_mixed_instance
    out = {}
    g = make_instance(Cell(1.0, 0.05, 0), 100)
    m = make_mixed_instance(next(iter(mixed_cells())), 100)
    for fam, inst in (("grid", g), ("mixed", m)):
        assert inst.k == len(inst.ring), f"{fam}: k != |ring|"
        out[fam] = inst.k
    return out


def check_structure(df: pd.DataFrame, family: str, k_built: int) -> None:
    dup = df.duplicated(INSTANCE_KEYS + ["method"]).sum()
    assert dup == 0, f"{family}: {dup} duplicate (instance, method) rows"
    bad = (df["feasible_rate"] != 1.0).sum()
    assert bad == 0, f"{family}: feasible_rate != 1.0 on {bad} rows -- STOP"
    ks = df["k"].unique()
    assert len(ks) == 1 and ks[0] == k_built, f"{family}: k {ks} vs built {k_built}"
    per_inst = df.groupby(INSTANCE_KEYS)["method"].nunique()
    assert (per_inst == len(METHODS)).all(), f"{family}: missing methods"


# ---------------------------------------------------------------------------
# 2. SEED-CLUSTERED BOOTSTRAP
# ---------------------------------------------------------------------------
def seed_boot_index(n_seeds: int, n_boot: int, rng_seed: int = RNG_SEED):
    """(n_boot, n_seeds) matrix of seed positions drawn with replacement."""
    rng = np.random.default_rng(rng_seed)
    return rng.integers(0, n_seeds, size=(n_boot, n_seeds))


def clustered_mean_ci(values, seed_labels, seeds, idx, alpha: float = 0.05):
    """Mean over instances with a seed-clustered percentile CI. Each draw keeps
    every instance of each sampled seed; NaN values are dropped."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(seed_labels)
    ok = np.isfinite(v)
    sums = np.array([v[ok & (s == sd)].sum() for sd in seeds])
    cnts = np.array([(ok & (s == sd)).sum() for sd in seeds], dtype=float)
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v[ok].mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# 3. WILCOXON SIGNED-RANK (no scipy)
# ---------------------------------------------------------------------------
def wilcoxon_exact(d, chunk: int = 1 << 16) -> float:
    """Exact two-sided signed-rank p. Zeros dropped, average ranks for ties;
    the null distribution of W+ is enumerated over all 2^n sign patterns."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = d.size
    if n == 0:
        return 1.0
    if n > 26:
        raise ValueError(f"exact enumeration of 2^{n} patterns refused")
    ranks = _rankdata(np.abs(d))
    mu = ranks.sum() / 2.0
    dev_obs = abs(ranks[d > 0].sum() - mu)
    shifts = np.arange(n, dtype=np.int64)
    total, hits = 1 << n, 0
    for start in range(0, total, chunk):
        codes = np.arange(start, min(start + chunk, total), dtype=np.int64)
        bits = ((codes[:, None] >> shifts) & 1).astype(float)
        wp = (bits * ranks).sum(axis=1)     # no BLAS call (see pearson_r)
        hits += int((np.abs(wp - mu) >= dev_obs - 1e-9).sum())
    return hits / total


def wilcoxon_normal(d) -> float:
    """Two-sided signed-rank p, normal approximation. Zeros dropped (Wilcoxon's
    method), tie-corrected variance, no continuity correction."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    n = d.size
    if n == 0:
        return 1.0
    ranks = _rankdata(np.abs(d))
    wp = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    _, t = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (t ** 3 - t).sum() / 48.0
    z = (wp - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2.0))


def self_test() -> None:
    p = wilcoxon_exact([1, 2, 3, 4, 5])
    assert abs(p - 2 / 32) < 1e-12, p
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 1.0, 20)
    pe, pn = wilcoxon_exact(x), wilcoxon_normal(x)
    assert abs(pe - pn) < 0.02, (pe, pn)
    print(f"  self-test: exact p(n=5, all +) = {p:.4f} (0.0625); "
          f"n=20 exact {pe:.4f} vs normal {pn:.4f}")


# ---------------------------------------------------------------------------
# 4. CORRECTED MASTER TABLE
# ---------------------------------------------------------------------------
def master_table(df: pd.DataFrame, family: str, seeds, idx) -> pd.DataFrame:
    d = df.copy()
    best = d.groupby(INSTANCE_KEYS)["objective"].transform("max")
    d["gap_to_best_known"] = (best - d["objective"]) / best
    d["sets_best"] = d["objective"] >= best - BEST_TOL * np.maximum(1.0, best.abs())
    # |S| = k = |ring| on every repeat (asserted), so per-repeat precision equals
    # per-repeat recall and the per-repeat mean precision equals mean recall.
    d["precision_corrected"] = d["recall"]
    r = d["recall"]
    d["f1_corrected"] = np.where(r > 0, 2 * r * r / (2 * r), 0.0)
    proved = d.groupby(INSTANCE_KEYS)["target_proved"].first()

    rows = []
    for m in METHODS:
        g = d[d["method"] == m]
        rec, lo, hi = clustered_mean_ci(g["recall"], g["seed"], seeds, idx)
        diff = (g["precision"] - g["recall"]).abs()
        rows.append(dict(
            family=family, method=m, n=len(g), n_seeds=g["seed"].nunique(),
            recall=rec, recall_ci_lo=lo, recall_ci_hi=hi,
            precision_corrected=g["precision_corrected"].mean(),
            f1_corrected=g["f1_corrected"].mean(),
            precision_frozen=g["precision"].mean(), f1_frozen=g["f1"].mean(),
            n_prec_ne_rec_frozen_exact=int((g["precision"] != g["recall"]).sum()),
            n_prec_ne_rec_frozen_tol=int((diff > FLOAT_TOL).sum()),
            objective=g["objective"].mean(),
            gap_to_best_known=g["gap_to_best_known"].mean(),
            opt_gap_frozen=g["opt_gap"].mean(),
            share_sets_best_known=g["sets_best"].mean(),
            wall_s_median_mean=g["wall_s_median"].mean(),
            wall_s_median_median=g["wall_s_median"].median(),
            decoy_caught_frozen_lastrun=g["decoy_caught"].mean(),
            n_instances_proved=int(proved.sum()),
        ))
    # gap cross-check: the recomputed gap must equal the frozen opt_gap wherever
    # the target was best-known (i.e. not proved)
    nb = d[~d["target_proved"].astype(bool)]
    max_gap_diff = float((nb["gap_to_best_known"] - nb["opt_gap"]).abs().max())
    print(f"  [{family}] max |gap_to_best_known - opt_gap| on best-known "
          f"instances = {max_gap_diff:.2e}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. PAIRED CONTRASTS
# ---------------------------------------------------------------------------
def paired_contrasts(df: pd.DataFrame, family: str, seeds, idx) -> pd.DataFrame:
    piv = df.pivot_table(index=INSTANCE_KEYS, columns="method", values="recall")
    seed_lab = piv.index.get_level_values("seed").to_numpy()
    rows = []
    for a, b in CONTRASTS:
        raw = (piv[a] - piv[b]).to_numpy()
        # Recall is a multiple of 1/(k*repeats), but sa recall is a float mean of
        # repeats, so equal differences differ in the last bits (e.g. 1e-17
        # instead of 0). Rounding restores exact zeros and ties for the sign,
        # median and rank statistics.
        diff = np.round(raw, ROUND_DP)
        n_noise = int(((raw != 0) & (diff == 0)).sum())
        mean, lo, hi = clustered_mean_ci(raw, seed_lab, seeds, idx)
        per_seed = np.round([raw[seed_lab == s].mean() for s in seeds], ROUND_DP)
        sd = raw.std(ddof=1)
        rows.append(dict(
            family=family, contrast=f"{a} - {b}", mean_diff=mean,
            ci_lo=lo, ci_hi=hi, d_z=float(mean / sd) if sd > 0 else float("nan"),
            median_diff=float(np.median(diff)),
            frac_pos=float((diff > 0).mean()), frac_neg=float((diff < 0).mean()),
            frac_zero=float((diff == 0).mean()),
            wilcoxon_p_seed=wilcoxon_exact(per_seed),
            wilcoxon_p_instance=wilcoxon_normal(diff),
            n_instances=int(diff.size), n_seeds=len(seeds),
            n_float_noise_zeros=n_noise,
            frac_neg_unrounded=float((raw < 0).mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. WITHIN-INSTANCE RHO: clustered CI + computation variants
# ---------------------------------------------------------------------------
def pearson_r(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    # explicit sums: np.corrcoef/np.cov crash in the aml-qubo env (BLAS DLL)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def per_instance_rho(df, methods, obj_col, corr) -> pd.DataFrame:
    """corr: 'spearman' (as objective_recall_corr), 'spearman_r12' (recall
    rounded to ROUND_DP first, so float noise in sa's mean recall does not break
    ties with other methods), or 'pearson'."""
    f = pearson_r if corr == "pearson" else spearman_rho
    sub = df[df["method"].isin(methods)]
    rows = []
    for keys, g in sub.groupby(INSTANCE_KEYS, sort=True):
        y = g["recall"].to_numpy()
        if corr == "spearman_r12":
            y = np.round(y, ROUND_DP)
        rows.append(dict(zip(INSTANCE_KEYS, keys),
                         rho=f(g[obj_col].to_numpy(), y)))
    return pd.DataFrame(rows)


def pooled_within_rank_rho(df, methods, obj_col) -> float:
    """Pearson correlation of within-instance average ranks, pooled over all
    instances (one alternative reading of 'within-instance rho')."""
    sub = df[df["method"].isin(methods)]
    rx, ry = [], []
    for _, g in sub.groupby(INSTANCE_KEYS, sort=True):
        x, y = _rankdata(g[obj_col].to_numpy()), _rankdata(g["recall"].to_numpy())
        rx.append(x - x.mean()); ry.append(y - y.mean())
    rx, ry = np.concatenate(rx), np.concatenate(ry)
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


def rho_variants(df, family, seeds, idx, n_boot) -> pd.DataFrame:
    method_sets = {"all6": METHODS,
                   "density4": ["greedy", "local_search", "milp", "sa"]}
    for m in METHODS:
        method_sets[f"no_{m}"] = [x for x in METHODS if x != m]
    rows = []
    for ms_name, ms in method_sets.items():
        for obj_col in ("objective", "objective_best", "objective_median"):
            for corr in ("spearman", "spearman_r12", "pearson"):
                pi = per_instance_rho(df, ms, obj_col, corr)
                v = pi["rho"]
                n_nan = int(v.isna().sum())
                s_pt, s_lo, s_hi = stratified_bootstrap_mean(
                    pi, "rho", n_boot=n_boot, rng_seed=RNG_SEED)
                c_pt, c_lo, c_hi = clustered_mean_ci(v, pi["seed"], seeds, idx)
                base = dict(family=family, method_set=ms_name,
                            n_methods=len(ms), objective_col=obj_col, corr=corr,
                            frac_neg=float((v.dropna() < 0).mean()),
                            frac_neg_all=float((v < 0).sum() / len(v)),
                            frac_zero=float((v.dropna() == 0).mean()),
                            n_instances=len(v), n_nan=n_nan)
                rows.append(dict(base, aggregator="mean_of_rho_nan_dropped",
                                 mean_rho=c_pt, strat_ci_lo=s_lo,
                                 strat_ci_hi=s_hi, strat_point=s_pt,
                                 seed_ci_lo=c_lo, seed_ci_hi=c_hi))
                if n_nan:
                    v0 = v.fillna(0.0)
                    z_pt, z_lo, z_hi = clustered_mean_ci(v0, pi["seed"], seeds, idx)
                    rows.append(dict(base, aggregator="mean_of_rho_nan_as_0",
                                     mean_rho=z_pt, seed_ci_lo=z_lo,
                                     seed_ci_hi=z_hi))
                if corr == "spearman":
                    rows.append(dict(base, aggregator="pooled_within_ranks",
                                     mean_rho=pooled_within_rank_rho(df, ms, obj_col)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="500 bootstrap draws, outputs to results/revision/smoke")
    ap.add_argument("--nseeds", type=int, default=len(TEST_SEEDS),
                    help="use the first n test seeds (default all 20)")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--out-dir", dest="out_dir", default=None)
    args = ap.parse_args()
    n_boot = 500 if args.smoke else args.boot
    out = Path(args.out_dir or ("results/revision/smoke" if args.smoke
                                else "results/revision"))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    self_test()
    k_built = check_k_equals_ring()
    print(f"  k == |ring| by construction: {k_built}")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    paired, rhos = [], []
    for fam, path in FAMILIES.items():
        df = load_family(path, args.nseeds)
        check_structure(df, fam, k_built[fam])
        seeds = sorted(df["seed"].unique())
        idx = seed_boot_index(len(seeds), n_boot)
        n_inst = df.groupby(INSTANCE_KEYS).ngroups
        n_proved = int(df.groupby(INSTANCE_KEYS)["target_proved"].first().sum())
        n_opt_note = int((df.loc[df["method"] == "milp", "note"] == "Optimal").sum())
        print(f"\n== {fam}: {n_inst} instances, {len(seeds)} seeds; "
              f"target_proved {n_proved}/{n_inst}; milp note 'Optimal' "
              f"{n_opt_note}/{n_inst}; feasible_rate == 1.0 on all rows")

        mt = master_table(df, fam, seeds, idx)
        mt.to_csv(out / MASTER_OUT[fam], index=False)
        print(mt.round(4).to_string(index=False))

        pc = paired_contrasts(df, fam, seeds, idx)
        paired.append(pc)
        print(pc.round(4).to_string(index=False))

        rhos.append(rho_variants(df, fam, seeds, idx, n_boot))

    pd.concat(paired, ignore_index=True).to_csv(out / "paired_stats_clustered.csv",
                                                index=False)
    rho = pd.concat(rhos, ignore_index=True)
    rho.to_csv(out / "rho_clustered.csv", index=False)

    # reproduction check: objective_recall_corr's own pipeline on the grid
    grid = load_family(FAMILIES["grid"], args.nseeds)
    ref = within_instance_rho(grid)
    mine = per_instance_rho(grid, METHODS, "objective", "spearman")
    assert np.allclose(ref["rho"], mine["rho"], equal_nan=True)
    print("\n== rho variants (Spearman/Pearson, mean of per-instance rho) ==")
    show = rho[rho["aggregator"] != "pooled_within_ranks"]
    print(show[["family", "method_set", "objective_col", "corr", "aggregator",
                "mean_rho", "strat_ci_lo", "strat_ci_hi", "seed_ci_lo",
                "seed_ci_hi", "frac_neg", "n_nan"]].round(3).to_string(index=False))
    print("\n== pooled within-instance ranks ==")
    pw = rho[rho["aggregator"] == "pooled_within_ranks"]
    print(pw[["family", "method_set", "objective_col", "mean_rho", "frac_neg"]
             ].round(3).to_string(index=False))
    print(f"\nwrote {out}/{{{MASTER_OUT['grid']}, {MASTER_OUT['mixed']}, "
          f"paired_stats_clustered.csv, rho_clustered.csv}}  "
          f"({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
