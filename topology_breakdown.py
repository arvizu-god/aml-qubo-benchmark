"""Per-topology recall: complementary blind spots across methods.

Functions
---------
hard_instance(seed, amount_ratio, ..., p, epsilon) -> tuple : one hard labelled
    instance with all typologies (cycle on); returns (W, ring, pats, G, toy, legit).
random_topology_recall(N, k, groups, n_draws, rng_seed) -> dict : expected recall
    per group of a uniformly random k-subset of all N accounts (Monte Carlo).
instance_rows(seed, W, ring, pats, legit, G, methods, ...) -> list[dict] : per-seed
    long rows (method, typology, recall, size_ok, milp_proved) for one instance.
per_topology_recall(seeds, methods, ..., p, epsilon) -> pd.DataFrame : recall per
    planted topology per method, over seeds (+ a legit_community flag-rate row).
recall_matrix(df) -> pd.DataFrame : method x topology recall pivot.
plot_topology_breakdown(df, path) -> None : per-topology recall figure.

Defaults (p = 2, epsilon = 0.05) are the frozen setting of
results/topology_breakdown.csv. Other p / epsilon values are ablation settings
(reviewer C1, see ablate_preprocessing.py). Machine keys are used in CSVs; display
names come from TYPOLOGY_LABELS (reviewer C8).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from data_generator import generate, hard_benchmark
from to_network import build_network
from graph import build_gprime
from anomaly import build_anomaly_matrix
from qubo import signal_alpha
from solvers import solve

TOPOLOGY_ORDER = ["mixing_pool", "scatter_gather", "smurf_fan", "long_cycle"]
# One display name per typology (reviewer C8). CSV keys stay machine keys.
TYPOLOGY_LABELS = {"scatter_gather": "scatter-gather chain",
                   "mixing_pool": "mixing pool",
                   "smurf_fan": "smurf fan",
                   "long_cycle": "long cycle",
                   "legit_community": "legitimate dense community"}
LEGIT = "legit_community"
ROW_ORDER = TOPOLOGY_ORDER + ["OVERALL", LEGIT]
RANDOM_DRAWS = 1000


def hard_instance(seed: int, amount_ratio: float = 4.0,
                  background_density: float = 0.10, n_decoys: int = 1,
                  include_cycle: bool = True, objective: str = "anomaly",
                  p: float = 2.0, epsilon: float = 0.05):
    """One labelled hard instance carrying all four illicit typologies (cycle on)
    plus an honest dense decoy, on the anomaly objective by default.

    p, epsilon : Eq. (3) directionality exponent and pruning threshold. The
        defaults (2.0, 0.05) are the frozen setting; anything else is an ablation.
    Returns (W, ring, pats, G, toy, legit); pats excludes the legit community,
    legit is the set of legit_community accounts (empty if n_decoys = 0)."""
    gp = hard_benchmark(amount_ratio=amount_ratio,
                        background_density=background_density,
                        n_decoys=n_decoys, include_cycle=include_cycle, seed=seed)
    toy = generate(seed=seed, params=gp)
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=epsilon, normalize=True, norm="robust")
    N = toy.params.N
    if objective == "raw":
        from graph import weight_matrix
        W = weight_matrix(Gp, N)
    else:
        W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
    ring = {a for a, l in toy.labels.items() if l == 1}
    pats = {kind: set(v) for kind, v in toy.accounts_by_pattern.items()
            if kind not in ("honest", LEGIT)}
    legit = set(toy.accounts_by_pattern.get(LEGIT, []))
    return W, ring, pats, G, toy, legit


def random_topology_recall(N: int, k: int, groups: dict,
                           n_draws: int = RANDOM_DRAWS, rng_seed: int = 0) -> dict:
    """Expected recall on each group of a uniformly random k-subset of all N
    accounts, estimated from n_draws draws with np.random.default_rng(rng_seed).
    Analytic value is k / N for every group."""
    rng = np.random.default_rng(rng_seed)
    member = np.zeros((n_draws, N), dtype=bool)
    for d in range(n_draws):
        member[d, rng.choice(N, size=k, replace=False)] = True
    out = {}
    for g, accts in groups.items():
        idx = np.fromiter(sorted(accts), dtype=int)
        out[g] = float(member[:, idx].mean()) if len(idx) else 0.0
    return out


def instance_rows(seed: int, W, ring: set, pats: dict, legit: set, G,
                  methods, milp_time_limit: float = 15.0, reads: int = 400,
                  sweeps: int = 2500, k: int | None = None,
                  milp_backend: str = "auto") -> list:
    """Per-seed long rows for one instance: one row per method x typology, plus
    OVERALL (recall on the whole ring) and legit_community (flag rate on the honest
    community, only if it exists). k defaults to |ring|.

    Columns: seed, method, typology, recall, size_ok (|S| == k), milp_proved
    (res.info['optimal'] for milp, else None). method 'random' is the Monte Carlo
    expectation of a uniformly random k-subset (rng seeded with the instance seed).
    milp_backend is passed to solvers.milp_solve ("auto" = HiGHS if highspy is
    installed, else CBC; the frozen table matches CBC at 15 s, CLAUDE.md F14)."""
    k = len(ring) if k is None else k
    N = W.shape[0]
    groups = dict(pats)
    groups["OVERALL"] = ring
    if legit:
        groups[LEGIT] = legit
    rows = []
    for m in methods:
        proved = None
        if m == "random":
            rec = random_topology_recall(N, k, groups, RANDOM_DRAWS, rng_seed=seed)
            size_ok = True
        else:
            if m == "milp":
                res = solve("milp", W, k, time_limit=milp_time_limit,
                            backend=milp_backend)
                proved = bool(res.info.get("optimal", False))
            elif m == "sa":
                res = solve("sa", W, k, num_reads=reads, num_sweeps=sweeps, seed=seed)
            elif m == "orbit":
                res = solve("orbit", W, k, full_sweeps=sweeps)
            elif m == "flowscope":
                res = solve("flowscope", W, k, G=G)
            else:
                res = solve(m, W, k)
            S = set(res.S)
            size_ok = len(S) == k
            rec = {g: (len(S & a) / len(a) if a else 0.0) for g, a in groups.items()}
        for g in groups:
            rows.append({"seed": seed, "method": m, "typology": g,
                         "recall": rec[g], "size_ok": size_ok,
                         "milp_proved": proved})
    return rows


def per_topology_recall(seeds=range(100, 105),
                        methods=("milp", "sa", "flowscope"),
                        objective="anomaly", milp_time_limit: float = 15.0,
                        reads: int = 400, sweeps: int = 2500,
                        p: float = 2.0, epsilon: float = 0.05,
                        milp_backend: str = "auto") -> pd.DataFrame:
    """Recall of each method on EACH planted typology, averaged over seeds. k is
    the total illicit count (every method gets the same budget). MILP and SA are
    both densest-k (exact vs annealed) so their agreement isolates 'solver' from
    'objective'; FlowScope is the flow contrast. Supports any solvers.solve method
    (greedy, local_search, topk_degree, ...) and 'random'. A legit_community row per
    method gives the flag rate on the honest dense community."""
    acc: dict = {}
    for seed in seeds:
        W, ring, pats, G, _, legit = hard_instance(seed, objective=objective,
                                                   p=p, epsilon=epsilon)
        for r in instance_rows(seed, W, ring, pats, legit, G, methods,
                               milp_time_limit=milp_time_limit, reads=reads,
                               sweeps=sweeps, milp_backend=milp_backend):
            acc.setdefault((r["method"], r["typology"]), []).append(r["recall"])

    rows = []
    for (m, kind), v in acc.items():
        rows.append({"method": m, "topology": kind,
                     "recall_mean": float(np.mean(v)),
                     "recall_std": float(np.std(v)), "n_seeds": len(v)})
    df = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(ROW_ORDER)}
    df["_o"] = df["topology"].map(lambda t: order.get(t, 9))
    return df.sort_values(["method", "_o"]).drop(columns="_o").reset_index(drop=True)


def recall_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """method x topology recall table (means), columns in density order."""
    piv = df.pivot(index="method", columns="topology", values="recall_mean")
    cols = [c for c in ROW_ORDER if c in piv.columns]
    return piv[cols].round(2)


def plot_topology_breakdown(df: pd.DataFrame, path=None):
    """Grouped bars: x = typology (density-ordered), one bar per method. Shows the
    density methods' monotone fall-off with sparsity and FlowScope's opposite
    profile -- the complementary blind spots."""
    import matplotlib.pyplot as plt
    topos = [t for t in TOPOLOGY_ORDER if t in df["topology"].unique()]
    methods = list(dict.fromkeys(df["method"]))
    x = np.arange(len(topos)); w = 0.8 / max(len(methods), 1)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(11, 4.6))
    for i, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("topology")
        means = [sub.loc[t, "recall_mean"] if t in sub.index else 0 for t in topos]
        errs = [sub.loc[t, "recall_std"] if t in sub.index else 0 for t in topos]
        ax.bar(x + i * w, means, w, yerr=errs, capsize=3, label=m,
               color=cmap(i % 10))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([TYPOLOGY_LABELS[t] for t in topos], fontsize=9)
    ax.set_ylabel("recall"); ax.set_ylim(0, 1.05)
    ax.set_title("Per-typology recall: detection is typology-dependent, no objective wins all\n"
                 "FlowScope owns the mixing pool and long cycle (flow-structured); density/degree "
                 "methods own the\nscatter-gather chain (hub-structured); all weak on the smurf fan; "
                 "the QUBO annealer wins no typology",
                 fontsize=9.8)
    ax.legend(frameon=False, ncol=len(methods))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nseeds", type=int, default=5)
    ap.add_argument("--objective", default="anomaly", choices=["anomaly", "raw"])
    ap.add_argument("--out-dir", dest="out_dir", default=".",
                    help="output folder (default: current directory, as before)")
    ap.add_argument("--milp-backend", dest="milp_backend", default="auto",
                    choices=["auto", "highs", "cbc"],
                    help="MILP backend (default auto = HiGHS when highspy is "
                         "installed). The frozen milp rows were made with CBC.")
    args = ap.parse_args()
    from pathlib import Path
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    seeds = range(100, 100 + args.nseeds)
    # baselines (topk_degree, greedy) added alongside the densest-k QUBO methods
    # (milp exact, sa annealed) and the flow contrast (flowscope), so the
    # per-typology table also shows sa failing to beat the trivial baseline
    # within each typology, not just in aggregate.
    methods = ("topk_degree", "greedy", "milp", "sa", "flowscope")

    df = per_topology_recall(seeds=seeds, methods=methods, objective=args.objective,
                             milp_backend=args.milp_backend)
    df.to_csv(out / "topology_breakdown.csv", index=False)
    print(recall_matrix(df).to_string())
    plot_topology_breakdown(df, out / "fig_topology_breakdown.png")
    print(f"\nwrote topology_breakdown.csv, fig_topology_breakdown.png -> {out}")