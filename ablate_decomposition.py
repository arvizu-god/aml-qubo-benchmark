"""E2.12 -- decomposition ablation: is seed_and_expand doing the detection?

Referee response plan, Step 4. Scoped to the PIPELINE path only (per Step 0):
the grid path (Table I, the method ranking, the objective-mismatch claim) hands
the full W to every solver and involves no decomposition; this ablation tests
the alert-queue path (pipeline.run_pipeline -> candidates.seed_and_expand),
the source of ibm_alerts.csv / ibm_results.csv.

PRE-REGISTERED INTERPRETATION (fixed before running; do not move the goalposts)
-------------------------------------------------------------------------------
The diagnostic that matters is NOT final recall. It is the candidate-union
recall candidates.candidate_recall(blocks, ring)["union"]: the fraction of the
ring inside the blocks BEFORE any QUBO runs. That number upper-bounds
everything downstream.

  1. candidate_recall(flow) ~ candidate_recall(random)
       -> the decomposition is neutral. One sentence in the paper. Move on.
  2. candidate_recall(flow) >> candidate_recall(random) AND final union recall
     tracks candidate recall across arms
       -> the decomposition is doing the detection: a second preprocessing
          leak, structurally identical to the normalization leak. It becomes a
          second lead result, not an embarrassment.

"Tracks" is operationalized as the Spearman correlation between candidate
recall and final union recall over (arm, cell, seed), reported per solver.
">>" is operationalized as the paired (per cell x seed) mean difference with a
10,000-replicate bootstrap CI excluding zero.

AMENDMENT (pre-run, smoke-test stage, before any TEST-seed production run)
--------------------------------------------------------------------------
At N=100 with the shipped pipeline settings, max_candidates x expand_size
(8 x 25) >= N, so peel-and-remove partitions essentially the whole graph and
the RAW union candidate recall saturates at 1.0 for every arm BY CONSTRUCTION.
The saturation is structural, not empirical. The operative pre-registered
statistic is therefore `candidate_recall_at_budget`: the ring coverage of the
blocks the account budget B actually reaches (blocks consumed, densest first,
until their cumulative per-block budgets exhaust B) -- the upper bound that
actually binds the budgeted solve. The raw union and the best-single-candidate
concentration are still recorded; interpretation rules 1 and 2 above apply to
`candidate_recall_at_budget` unchanged.

Arms (identical instances, TEST_SEEDS, one easy and one hard grid cell)
-----------------------------------------------------------------------
  flow      : candidates.seed_and_expand on W~ (the shipped pipeline).
  random    : random node subsets, matched to flow in COUNT and SIZE
              distribution (block sizes copied from the flow arm on the same
              instance; disjoint, mirroring peel).
  component : connected components of G'; components larger than expand_size
              are split into expand_size chunks by W~ weighted degree;
              ranked by induced weight; truncated to the flow arm's count.
  full      : no decomposition -- the whole W with k = B. This IS the grid
              path, so the arm doubles as the cross-path control.

Each arm is crossed with solvers {sa, topk_degree, greedy} at matched total
account budget B = |ring|. Per-block budgets follow the pipeline as shipped
(pipeline.resolve_k(Wsub, "auto")); blocks are consumed in induced-weight
order and the flagged union is truncated at B (ties broken by within-block
weighted degree), so no arm can flag more than B accounts. n_flagged <= B is
reported: an arm whose blocks contain too few plausible accounts flags fewer.

Out: results/decomposition_ablation.csv,
     figures/fig_decomposition_ablation.png

Usage
-----
# fast smoke test (2 seeds, tiny anneals)
python ablate_decomposition.py --nseeds 2 --reads 60 --sweeps 300
# full E2.12 run (20 TEST seeds, both cells, three solvers)
python ablate_decomposition.py --nseeds 20
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from benchmark import Cell, make_instance
from candidates import Candidate, seed_and_expand, candidate_recall, _induced, \
    weighted_degree
from pipeline import resolve_k
from seeds import TEST_SEEDS
from solvers import solve

EASY_CELL = Cell(8.0, 0.10, 1)      # strong magnitude signal
HARD_CELL = Cell(1.0, 0.10, 1)      # amounts blend into background
ARMS = ("flow", "random", "component", "full")
SOLVER_SET = ("sa", "topk_degree", "greedy")

# pipeline defaults (pipeline.run_pipeline signature)
EXPAND_SIZE = 25
MAX_CANDIDATES = 8


# ---------------------------------------------------------------------------
# 1. BLOCK GENERATORS (one per arm) ------------------------------------------
# ---------------------------------------------------------------------------
def blocks_flow(inst, W) -> list:
    return seed_and_expand(W, expand_size=EXPAND_SIZE,
                           max_candidates=MAX_CANDIDATES)


def blocks_random(inst, W, flow_blocks: list, seed: int) -> list:
    """Disjoint random subsets matched to the flow arm's count and sizes."""
    rng = np.random.default_rng(10_000 + seed)
    N = W.shape[0]
    pool = rng.permutation(N).tolist()
    out = []
    for c in flow_blocks:
        if len(pool) < c.size:
            break
        members = sorted(int(pool.pop()) for _ in range(c.size))
        out.append(Candidate(members, members[0], _induced(W, members),
                             info={"arm": "random"}))
    out.sort(key=lambda c: c.induced_weight, reverse=True)
    return out


def blocks_component(inst, W, n_blocks: int) -> list:
    """Connected components of G'; oversized components split into
    EXPAND_SIZE chunks by W~ weighted degree; densest-first; truncated to the
    flow arm's block count for budget comparability."""
    deg = weighted_degree(W)
    out = []
    for comp in nx.connected_components(inst.Gp):
        nodes = sorted(int(v) for v in comp if 0 <= int(v) < W.shape[0])
        if len(nodes) < 2:
            continue
        nodes.sort(key=lambda v: -deg[v])
        for i in range(0, len(nodes), EXPAND_SIZE):
            chunk = sorted(nodes[i:i + EXPAND_SIZE])
            if len(chunk) >= 2:
                out.append(Candidate(chunk, chunk[0], _induced(W, chunk),
                                     info={"arm": "component"}))
    out.sort(key=lambda c: c.induced_weight, reverse=True)
    return out[:max(n_blocks, 1)]


def blocks_full(inst, W) -> list:
    """No decomposition: one block containing every account (the grid path)."""
    members = list(range(W.shape[0]))
    return [Candidate(members, 0, _induced(W, members), info={"arm": "full"})]


def make_blocks(arm: str, inst, W, flow_blocks: list, seed: int) -> list:
    if arm == "flow":
        return flow_blocks
    if arm == "random":
        return blocks_random(inst, W, flow_blocks, seed)
    if arm == "component":
        return blocks_component(inst, W, n_blocks=len(flow_blocks))
    if arm == "full":
        return blocks_full(inst, W)
    raise ValueError(f"unknown arm {arm!r}")


# ---------------------------------------------------------------------------
# 2. BUDGETED PER-BLOCK SOLVE -------------------------------------------------
# ---------------------------------------------------------------------------
def block_budget(cand: Candidate, W: np.ndarray, budget: int,
                 single_block: bool) -> int:
    """Per-block k: the pipeline's auto-k as shipped, except the no-decomposition
    arm, whose single block gets k = B exactly (the grid path)."""
    _, Wsub = cand.submatrix(W)
    if single_block and cand.size == W.shape[0]:
        return int(min(budget, cand.size))
    return int(min(resolve_k(Wsub, "auto"), cand.size))


def blocks_reached(blocks: list, W: np.ndarray, budget: int) -> list:
    """The densest-first prefix of blocks whose cumulative per-block budgets
    exhaust B -- the blocks a budgeted solve can actually touch."""
    reached, used = [], 0
    single = len(blocks) == 1
    for cand in blocks:
        if used >= budget:
            break
        reached.append(cand)
        used += max(block_budget(cand, W, budget - used, single), 0)
    return reached


def solve_arm(blocks: list, W: np.ndarray, method: str, budget: int,
              reads: int, sweeps: int, seed: int):
    """Solve each block (densest first) with the pipeline's auto-k budget and
    accumulate flagged ORIGINAL account ids up to `budget` total. The `full`
    arm has one block and gets k = budget exactly (the grid path).

    Returns (flagged_set, wall_s_total)."""
    flagged: list[int] = []
    wall = 0.0
    for bi, cand in enumerate(blocks):
        remaining = budget - len(flagged)
        if remaining <= 0:
            break
        idx, Wsub = cand.submatrix(W)
        kk = block_budget(cand, W, remaining, single_block=len(blocks) == 1)
        if kk < 2:
            continue
        t0 = time.perf_counter()
        if method == "sa":
            res = solve("sa", Wsub, kk, num_reads=reads, num_sweeps=sweeps,
                        seed=seed + bi)
        else:
            res = solve(method, Wsub, kk)
        wall += time.perf_counter() - t0
        S_orig = [int(idx[i]) for i in res.S]
        if len(S_orig) > remaining:                  # truncate the last block:
            dsub = np.maximum(Wsub, 0.0).sum(axis=1)  # keep heaviest members
            order = sorted(res.S, key=lambda i: -dsub[i])[:remaining]
            S_orig = [int(idx[i]) for i in order]
        flagged.extend(a for a in S_orig if a not in set(flagged))
    return set(flagged), wall


# ---------------------------------------------------------------------------
# 3. THE ABLATION -------------------------------------------------------------
# ---------------------------------------------------------------------------
def run(cells, seeds, solvers=SOLVER_SET, reads: int = 250, sweeps: int = 1500,
        verbose: bool = True) -> pd.DataFrame:
    rows = []
    for cell, tag in cells:
        cid = f"r{cell.amount_ratio:g}_d{cell.background_density:g}_k{cell.n_decoys}"
        if verbose:
            print(f"  cell {tag} ({cid}) ...", flush=True)
        for seed in seeds:
            inst = make_instance(cell, seed)
            W = inst.objective("anomaly")
            B = inst.k
            flow_blocks = blocks_flow(inst, W)
            for arm in ARMS:
                blocks = make_blocks(arm, inst, W, flow_blocks, seed)
                cov = candidate_recall(blocks, inst.ring)
                reached = blocks_reached(blocks, W, B)
                cov_b = candidate_recall(reached, inst.ring)
                sizes = [c.size for c in blocks]
                base = dict(arm=arm, cell=cid, cell_tag=tag, seed=seed,
                            k=B, n_blocks=len(blocks),
                            n_blocks_reached=len(reached),
                            mean_block_size=float(np.mean(sizes)) if sizes else 0.0,
                            accounts_in_blocks=int(len(set().union(
                                *(set(c.nodes) for c in blocks)) if blocks else set())),
                            candidate_recall_raw=cov["union"],
                            candidate_recall_at_budget=cov_b["union"],
                            candidate_best=cov["best_candidate"])
                for m in solvers:
                    flagged, wall = solve_arm(blocks, W, m, B, reads, sweeps, seed)
                    hit = flagged & inst.ring
                    rows.append({**base, "solver": m,
                                 "union_recall": len(hit) / len(inst.ring),
                                 "precision": (len(hit) / len(flagged)
                                               if flagged else 0.0),
                                 "n_flagged": len(flagged),
                                 "decoy_caught": len(flagged & inst.decoy),
                                 "wall_s": wall})
                if verbose:
                    print(f"    seed {seed:3d}  {arm:9s} cand@budget="
                          f"{cov_b['union']:.3f} (raw {cov['union']:.3f})"
                          f"  blocks={len(blocks)}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. PRE-REGISTERED VERDICT ---------------------------------------------------
# ---------------------------------------------------------------------------
def _paired_boot(diff: np.ndarray, B: int = 10_000, rng=None):
    rng = rng or np.random.default_rng(0)
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = rng.choice(diff, size=(B, diff.size), replace=True).mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def verdict(df: pd.DataFrame) -> None:
    try:
        from scipy.stats import spearmanr
    except ImportError:
        # scipy is not in environment.yml: same rho (average ranks for ties)
        # from the numpy implementation; no p-value without scipy.
        from objective_recall_corr import spearman_rho

        def spearmanr(x, y):
            return spearman_rho(x, y), float("nan")
    one = df.drop_duplicates(subset=["arm", "cell", "seed"])
    piv = one.pivot_table(index=["cell", "seed"], columns="arm",
                          values="candidate_recall_at_budget")
    raw = one.pivot_table(index=["cell", "seed"], columns="arm",
                          values="candidate_recall_raw")
    print("\n=== E2.12 pre-registered verdict " + "=" * 34)
    print("  candidate recall AT BUDGET (operative) / raw union, by arm:")
    for arm in ARMS:
        if arm in piv:
            print(f"    {arm:9s} {piv[arm].mean():.3f}  /  {raw[arm].mean():.3f}")
    if {"flow", "random"} <= set(piv.columns):
        mu, lo, hi = _paired_boot((piv["flow"] - piv["random"]).values)
        excl = not (lo <= 0.0 <= hi)
        print(f"\n  paired flow - random difference: {mu:+.3f}  "
              f"95% CI [{lo:+.3f}, {hi:+.3f}]"
              + ("  <-- CI EXCLUDES ZERO" if excl else "  (CI includes zero)"))
        if not excl:
            print("  outcome 1: decomposition is NEUTRAL. One sentence in the paper.")
        else:
            print("  flow >> random. Check tracking below before concluding"
                  " outcome 2 (decomposition is doing the detection).")
    print("\n  tracking: Spearman(candidate_recall_at_budget, union_recall):")
    for m in sorted(df.solver.unique()):
        g = df[df.solver == m]
        if g.candidate_recall_at_budget.nunique() < 2:
            print(f"    {m:12s} rho=undefined (statistic constant)")
            continue
        rho, pv = spearmanr(g.candidate_recall_at_budget, g.union_recall)
        ptxt = f"{pv:.2e}" if np.isfinite(pv) else "n/a (scipy absent)"
        print(f"    {m:12s} rho={rho:+.3f}  p={ptxt}  (n={len(g)})")
    print("=" * 68)


# ---------------------------------------------------------------------------
# 5. FIGURE (no titles; panel letters only) -----------------------------------
# ---------------------------------------------------------------------------
def _ci95(x, boot: int = 2000, rng=None):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = rng or np.random.default_rng(0)
    means = rng.choice(x, size=(boot, x.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def make_figure(df: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = list(dict.fromkeys(df.cell_tag))
    fig, axes = plt.subplots(1, 1 + len(tags), figsize=(4.0 * (1 + len(tags)), 3.6))
    axes = np.atleast_1d(axes)

    # (a) candidate-union recall by arm, hue = cell
    axA = axes[0]
    one = df.drop_duplicates(subset=["arm", "cell", "seed"])
    xs = np.arange(len(ARMS))
    width = 0.8 / max(len(tags), 1)
    for i, tag in enumerate(tags):
        g = one[one.cell_tag == tag]
        mu = [g[g.arm == a].candidate_recall_at_budget.mean() for a in ARMS]
        err = [np.abs(np.array(_ci95(g[g.arm == a].candidate_recall_at_budget.values))
                      - (mu[j] if np.isfinite(mu[j]) else 0.0))
               for j, a in enumerate(ARMS)]
        axA.bar(xs + i * width, mu, width=width, label=tag,
                yerr=np.array(err).T, capsize=2, error_kw={"lw": 0.8})
    axA.set_xticks(xs + width * (len(tags) - 1) / 2)
    axA.set_xticklabels(ARMS, fontsize=8)
    axA.set_ylabel("candidate recall at budget (before solve)")
    axA.set_ylim(0, 1.05)
    axA.legend(fontsize=8, frameon=False)
    axA.text(0.02, 0.96, "(a)", transform=axA.transAxes, va="top", fontsize=11)

    # (b), (c) final union recall by arm x solver, one panel per cell
    solvers = sorted(df.solver.unique())
    for pi, tag in enumerate(tags):
        ax = axes[1 + pi]
        g0 = df[df.cell_tag == tag]
        width2 = 0.8 / max(len(solvers), 1)
        for i, m in enumerate(solvers):
            g = g0[g0.solver == m]
            mu = [g[g.arm == a].union_recall.mean() for a in ARMS]
            err = [np.abs(np.array(_ci95(g[g.arm == a].union_recall.values))
                          - (mu[j] if np.isfinite(mu[j]) else 0.0))
                   for j, a in enumerate(ARMS)]
            ax.bar(xs + i * width2, mu, width=width2, label=m,
                   yerr=np.array(err).T, capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks(xs + width2 * (len(solvers) - 1) / 2)
        ax.set_xticklabels(ARMS, fontsize=8)
        ax.set_ylabel(f"union recall at budget $B$ ({tag})")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, frameon=False)
        ax.text(0.02, 0.96, f"({chr(ord('b') + pi)})", transform=ax.transAxes,
                va="top", fontsize=11)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {path}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nseeds", type=int, default=2,
                    help="how many TEST seeds (max 20)")
    ap.add_argument("--solvers", nargs="+", default=list(SOLVER_SET))
    ap.add_argument("--reads", type=int, default=250)
    ap.add_argument("--sweeps", type=int, default=1500)
    args = ap.parse_args()

    seeds = list(TEST_SEEDS)[: max(1, min(args.nseeds, len(list(TEST_SEEDS))))]
    cells = [(EASY_CELL, "easy"), (HARD_CELL, "hard")]
    print(f"E2.12 decomposition ablation: cells easy+hard, TEST seeds {seeds}, "
          f"solvers={args.solvers}")

    df = run(cells, seeds, solvers=tuple(args.solvers),
             reads=args.reads, sweeps=args.sweeps)

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    out_csv = "results/decomposition_ablation.csv"
    df.to_csv(out_csv, index=False)
    print(f"rows: {len(df)} -> {out_csv}")

    verdict(df)
    make_figure(df, "figures/fig_decomposition_ablation.png")