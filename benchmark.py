"""Hard-benchmark difficulty grid and labelled instance construction.

Defines the reduced difficulty grid (amount_ratio x background_density x n_decoys)
and materializes labelled instances carrying both the raw flow objective and the
anomaly objective.

Functions / classes
-------------------
Cell(amount_ratio, background_density, n_decoys) : one grid cell; `.params(seed)`
    -> GenParams.
grid_cells() -> iterator[Cell] : all cells of the reduced grid.
Instance : a built instance (toy, G, Gp, W, W_anom, ring, decoy, k);
    `.objective('anomaly'|'raw')` -> np.ndarray weight matrix to optimise.
make_instance(cell, seed, epsilon, norm, p) -> Instance : build one labelled
    instance. in: Cell + seed; out: Instance.
cell_difficulty(cell, seeds) -> dict : structural leak/difficulty probes per cell.
grid_difficulty_table(seeds) -> pd.DataFrame : difficulty probes over the whole grid.
plot_difficulty(df, path) -> None : difficulty-grid figure.
save_grid_instances(out_dir, seed, ...) -> None : persist a labelled instance.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import pandas as pd

from data_generator import hard_benchmark, generate, save_toy
from to_network import build_network
from graph import build_gprime, weight_matrix
from anomaly import build_anomaly_matrix
from leak_repro import survivor_counts, trivial_selector, score


# ---------------------------------------------------------------------------
# 1. GRID DEFINITION ---------------------------------------------------------
# ---------------------------------------------------------------------------
AMOUNT_RATIOS = (1.0, 2.0, 4.0, 8.0)
BACKGROUND_DENSITIES = (0.05, 0.10, 0.20)
N_DECOYS = (0, 1, 3)

# fixed generator features (NOT swept) -- the realism the toy lacked
CAMOUFLAGE_FRAC = 0.3
EPSILON = 0.05
NORM = "robust"


@dataclass(frozen=True)
class Cell:
    amount_ratio: float
    background_density: float
    n_decoys: int

    def params(self, seed: int):
        return hard_benchmark(
            amount_ratio=self.amount_ratio,
            background_density=self.background_density,
            n_decoys=self.n_decoys,
            camouflage_frac=CAMOUFLAGE_FRAC,
            seed=seed)


def grid_cells():
    """All 36 cells of the reduced difficulty grid."""
    for r, d, c in itertools.product(AMOUNT_RATIOS, BACKGROUND_DENSITIES, N_DECOYS):
        yield Cell(amount_ratio=r, background_density=d, n_decoys=c)


# ---------------------------------------------------------------------------
# 2. MATERIALIZE ONE INSTANCE -----------------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class Instance:
    toy: object
    G: object
    Gp: object
    W: np.ndarray          # raw flow-aware objective (the earlier / leak-probe)
    ring: set          # illicit accounts (label == 1)
    decoy: set         # honest LegitCommunity accounts (label == 0, role legit)
    k: int             # = |ring|, the size budget
    W_anom: np.ndarray = None   # anomaly-normalized objective (the honest one)
    p: float = 2.0              # directionality exponent used for W_anom

    def objective(self, which: str = "anomaly") -> np.ndarray:
        """The weight matrix a solver should optimise. 'anomaly' (default) is the
        honest-hard objective; 'raw' is the the earlier magnitude objective kept
        for the leak contrast."""
        if which == "raw":
            return self.W
        if which == "anomaly":
            return self.W_anom if self.W_anom is not None else self.W
        raise ValueError(f"unknown objective {which!r}")


def make_instance(cell: Cell, seed: int, epsilon: float = EPSILON,
                  norm: str = NORM, p: float = 2.0) -> Instance:
    """Build a labelled hard-benchmark instance with the robust preprocessing.
    Carries BOTH objectives: raw flow weight W (the leak probe) and the 
    anomaly-normalized objective W_anom (directionality-modulated, the honest-hard
    objective Days 5-7 benchmark on)."""
    toy = generate(seed=seed, params=cell.params(seed))
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, epsilon=epsilon, normalize=True, norm=norm)
    N = toy.params.N
    W = weight_matrix(Gp, N)
    W_anom = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
    ring = {a for a, l in toy.labels.items() if l == 1}
    decoy = {a for a, kk in toy.pattern_of.items() if kk == "legit_community"}
    return Instance(toy=toy, G=G, Gp=Gp, W=W, ring=ring, decoy=decoy,
                    k=len(ring), W_anom=W_anom, p=p)


# ---------------------------------------------------------------------------
# 3. PER-CELL DIFFICULTY (the leak probe) -----------------------------------
# ---------------------------------------------------------------------------
def _ring_over_other(Gp, ring: set) -> float:
    """mean ring-internal edge weight / mean non-ring edge weight. ->1 == hard,
    inf == every non-ring edge was pruned (the leak)."""
    rw, ow = [], []
    for a, c, d in Gp.edges(data=True):
        (rw if a in ring and c in ring else ow).append(d["weight"])
    if not ow:
        return float("inf")
    if not rw:
        return 0.0
    return float(np.mean(rw) / np.mean(ow))


def cell_difficulty(cell: Cell, seeds) -> dict:
    """Average the leak diagnostics for one cell over `seeds`."""
    honest_frac, ring_other, rec_triv, decoy_triv = [], [], [], []
    for s in seeds:
        inst = make_instance(cell, s)
        N = inst.toy.params.N
        sc = survivor_counts(inst.Gp, inst.ring, N)
        honest_frac.append(sc["honest_surviving"] / max(sc["honest_total"], 1))
        ring_other.append(_ring_over_other(inst.Gp, inst.ring))
        S_triv = trivial_selector(inst.Gp, N, inst.k)
        rec, _ = score(S_triv, inst.ring)
        rec_triv.append(rec)
        decoy_triv.append(len(S_triv & inst.decoy))
    finite = [x for x in ring_other if np.isfinite(x)]
    return {
        "amount_ratio": cell.amount_ratio,
        "background_density": cell.background_density,
        "n_decoys": cell.n_decoys,
        "k": inst.k,
        "honest_surv_frac": float(np.mean(honest_frac)),
        "ring_over_other": float(np.mean(finite)) if finite else float("inf"),
        "recall_trivial": float(np.mean(rec_triv)),
        "decoy_trivial": float(np.mean(decoy_triv)),
        "leaks": bool(np.mean(rec_triv) >= 0.95 and np.mean(honest_frac) <= 0.02),
    }


def grid_difficulty_table(seeds=range(0, 5)) -> pd.DataFrame:
    """Difficulty diagnostics for every grid cell (one row per cell)."""
    rows = [cell_difficulty(cell, seeds) for cell in grid_cells()]
    df = pd.DataFrame(rows)
    return df.sort_values(["n_decoys", "background_density", "amount_ratio"]
                          ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. FIGURE -- the difficulty surface (does the benchmark leak?) ------------
# ---------------------------------------------------------------------------
def plot_difficulty(df: pd.DataFrame, path: str | None = None):
    """One panel per decoy count: trivial-selector recall vs amount ratio, one
    line per background density. A leaky benchmark sits at recall=1 everywhere;
    ours falls toward chance as the amount ratio -> 1, i.e. when magnitude can no
    longer separate rings from honest/decoy traffic."""
    import matplotlib.pyplot as plt

    decoys = sorted(df["n_decoys"].unique())
    fig, axes = plt.subplots(1, len(decoys), figsize=(5 * len(decoys), 4.2),
                             sharey=True)
    if len(decoys) == 1:
        axes = [axes]
    for ax, nd in zip(axes, decoys):
        sub = df[df["n_decoys"] == nd]
        for dens in sorted(sub["background_density"].unique()):
            s = sub[sub["background_density"] == dens].sort_values("amount_ratio")
            ax.plot(s["amount_ratio"], s["recall_trivial"], marker="o",
                    label=f"density {dens:g}")
        ax.axhline(1.0, ls="--", c="#d62728", lw=1, alpha=0.7)
        ax.set_title(f"{nd} decoy communit{'y' if nd == 1 else 'ies'}")
        ax.set_xlabel("illicit / honest amount ratio")
        ax.set_xscale("log", base=2)
        ax.set_xticks(AMOUNT_RATIOS)
        ax.set_xticklabels([f"{r:g}" for r in AMOUNT_RATIOS])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("recall of trivial top-k-degree selector")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Benchmark difficulty: a trivial heuristic only wins when "
                 "magnitude leaks the answer (dashed = perfect leak)", fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 5. SAVE GRID ARTIFACTS -----------------------------------------------------
# ---------------------------------------------------------------------------
def save_grid_instances(out_dir: str = "data/grid", seed: int = 100,
                        cells=None) -> list:
    """Persist one labelled CSV pair per cell at a fixed seed (for the report's
    'data used' deliverable and the Streamlit demo's instance picker)."""
    import os
    cells = list(cells if cells is not None else grid_cells())
    written = []
    for cell in cells:
        toy = generate(seed=seed, params=cell.params(seed))
        sub = (f"r{cell.amount_ratio:g}_d{cell.background_density:g}"
               f"_k{cell.n_decoys}")
        d = os.path.join(out_dir, sub)
        save_toy(toy, d)
        written.append(d)
    return written


if __name__ == "__main__":
    SEEDS = range(0, 5)
    print(f"Hard-benchmark difficulty grid: {len(list(grid_cells()))} cells, "
          f"seeds={list(SEEDS)}\n")
    df = grid_difficulty_table(SEEDS)

    show = df.copy()
    show["ring_over_other"] = show["ring_over_other"].map(
        lambda x: "inf" if not np.isfinite(x) else f"{x:.2f}")
    with pd.option_context("display.width", 200,
                           "display.max_columns", None,
                           "display.max_rows", None):
        print(show.to_string(index=False))

    n_leak = int(df["leaks"].sum())
    print(f"\ncells that leak (trivial recall>=0.95 AND honest survivors<=2%): "
          f"{n_leak}/{len(df)}")
    print(f"mean honest survivor fraction: {df['honest_surv_frac'].mean():.2f}")
    print(f"mean trivial-selector recall:  {df['recall_trivial'].mean():.2f} "
          f"(1.0 == fully leaked)")

    df.to_csv("grid_difficulty.csv", index=False)
    plot_difficulty(df, "fig_difficulty.png")
    print("\nwrote grid_difficulty.csv and fig_difficulty.png")