"""Inclusion-frequency confidence and candidate-ring diversity from samples.

Turns a sampler's full state distribution into account confidence and a set of
distinct near-optimal rings, with autocorrelation handled by thinning + dedupe.

Functions / classes
-------------------
sample_energies(samples, W, k, alpha) -> np.ndarray : offset-free energy per sample.
autocorrelation_diagnostic(samples, n_replicas) -> dict : within-replica
    autocorrelation ratio (lower = more correlated).
Elite : deduped elite states (states, energies, multiplicity, k).
elite_states(samples, W, k, occurrences, alpha, elite_frac, feasible_only) -> Elite :
    thin to the lowest-energy fraction and dedupe to unique configurations.
inclusion_frequency(elite, weighted) -> np.ndarray : p_i = fraction of elite states
    containing account i.
pair_frequency(elite, weighted) -> np.ndarray : p_ij for stable suspicious pairs.
confidence_ranked_accounts(elite, ring, ...) -> pd.DataFrame : accounts by confidence.
precision_at_k(elite, ring, weighted) -> float : precision of the top-k confident.
diversity_metrics(elite, energy_band) -> dict : n_distinct rings, mean pairwise
    Jaccard, normalized entropy, best energy.
plot_inclusion_frequency(elite, ring, path) -> None : confidence figure.
plot_diversity(elite, ring, path, max_rings) -> None : distinct-rings figure.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from qubo import qubo_matrix, signal_alpha


# ---------------------------------------------------------------------------
# 0. PER-SAMPLE ENERGY (offset-free) ----------------------------------------
# ---------------------------------------------------------------------------
def sample_energies(samples: np.ndarray, W: np.ndarray, k: int,
                    alpha: float | None = None) -> np.ndarray:
    """Matrix-convention energy x^T Q x for every sampled row."""
    W = np.asarray(W, dtype=float)
    if alpha is None:
        alpha = signal_alpha(W, k)
    Q = qubo_matrix(W, k, alpha)
    X = np.asarray(samples, dtype=float)
    return np.einsum("ij,jk,ik->i", X, Q, X)


# ---------------------------------------------------------------------------
# 1. AUTOCORRELATION DIAGNOSTIC ----------------------------------------------
# ---------------------------------------------------------------------------
def autocorrelation_diagnostic(samples: np.ndarray, n_replicas: int = None) -> dict:
    """Quantify how non-independent consecutive samples are. Mean Hamming distance
    between consecutive rows, vs the ~N/2 expected for independent random bitstrings.
    A small ratio means strong autocorrelation -> thinning/dedup is required before
    any frequency claim. (For ORBIT pass n_replicas so consecutive-within-replica
    pairs are compared, not the seam between replicas.)"""
    X = np.asarray(samples, dtype=int)
    n, N = X.shape
    if n < 2:
        return {"mean_consecutive_hamming": float("nan"), "indep_baseline": N / 2,
                "autocorr_ratio": float("nan")}
    if n_replicas and n % n_replicas == 0:
        per = n // n_replicas
        d = []
        for r in range(n_replicas):
            blk = X[r * per:(r + 1) * per]
            d.append(np.abs(np.diff(blk, axis=0)).sum(axis=1))
        ham = np.concatenate(d)
    else:
        ham = np.abs(np.diff(X, axis=0)).sum(axis=1)
    mean_ham = float(ham.mean())
    return {"mean_consecutive_hamming": mean_ham, "indep_baseline": N / 2.0,
            "autocorr_ratio": mean_ham / (N / 2.0)}


# ---------------------------------------------------------------------------
# 2. THIN + DEDUPE TO ELITE UNIQUE STATES ------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class Elite:
    states: np.ndarray        # (M, N) unique elite configurations (0/1)
    energies: np.ndarray      # (M,) their offset-free energy
    multiplicity: np.ndarray  # (M,) how many raw samples collapsed into each
    k: int
    feasible_only: bool


def elite_states(samples: np.ndarray, W: np.ndarray, k: int,
                 occurrences: np.ndarray | None = None,
                 alpha: float | None = None, elite_frac: float = 0.1,
                 feasible_only: bool = True, max_states: int | None = None) -> Elite:
    """Thin raw samples to the lowest-energy `elite_frac`, then DEDUPE to unique
    configurations (collapsing autocorrelated repeats), keeping a multiplicity
    count. feasible_only restricts to |S| = k (the analyst only cares about valid
    size-k rings). Elites are sorted by energy (best first)."""
    X = np.asarray(samples, dtype=np.int8)
    W = np.asarray(W, dtype=float)
    if alpha is None:
        alpha = signal_alpha(W, k)
    E = sample_energies(X, W, k, alpha)
    occ = (np.asarray(occurrences, dtype=int) if occurrences is not None
           else np.ones(len(X), dtype=int))

    keep = np.ones(len(X), dtype=bool)
    if feasible_only:
        keep &= (X.sum(axis=1) == k)
    if not keep.any():                       # nothing feasible -> relax
        keep = np.ones(len(X), dtype=bool)
        feasible_only = False
    Xf, Ef, occf = X[keep], E[keep], occ[keep]

    # energy cutoff for the elite fraction (always keep at least the best state)
    n_elite = max(1, int(np.ceil(elite_frac * len(Xf))))
    thr = np.partition(Ef, min(n_elite, len(Ef) - 1))[min(n_elite, len(Ef) - 1)] \
        if len(Ef) > 1 else Ef[0]
    emask = Ef <= thr
    Xe, Ee, occe = Xf[emask], Ef[emask], occf[emask]

    # dedupe identical rows, summing multiplicity (autocorrelation collapse)
    uniq, inv = np.unique(Xe, axis=0, return_inverse=True)
    inv = inv.ravel()
    mult = np.zeros(len(uniq), dtype=int)
    np.add.at(mult, inv, occe)
    uE = np.array([Ee[inv == i][0] for i in range(len(uniq))])

    order = np.argsort(uE)
    uniq, uE, mult = uniq[order], uE[order], mult[order]
    if max_states is not None:
        uniq, uE, mult = uniq[:max_states], uE[:max_states], mult[:max_states]
    return Elite(uniq, uE, mult, k, feasible_only)


# ---------------------------------------------------------------------------
# 3. INCLUSION FREQUENCY (account confidence) --------------------------------
# ---------------------------------------------------------------------------
def inclusion_frequency(elite: Elite, weighted: bool = False) -> np.ndarray:
    """p_i = fraction of elite states that include account i. weighted=True weights
    each unique state by its multiplicity (raw-sample support); weighted=False
    treats each distinct low-energy ring equally (diversity-respecting). Returns a
    length-N vector."""
    S = elite.states.astype(float)
    if weighted:
        w = elite.multiplicity.astype(float)
        return (w[:, None] * S).sum(axis=0) / max(w.sum(), 1e-12)
    return S.mean(axis=0) if len(S) else np.zeros(S.shape[1])


def pair_frequency(elite: Elite, weighted: bool = False) -> np.ndarray:
    """p_ij = fraction of elite states containing BOTH i and j -- stable suspicious
    pairs (an account-pair an analyst can trust co-occur in laundering blocks)."""
    S = elite.states.astype(float)
    if not len(S):
        N = elite.states.shape[1]
        return np.zeros((N, N))
    if weighted:
        w = elite.multiplicity.astype(float); wsum = max(w.sum(), 1e-12)
        P = (S * w[:, None]).T @ S / wsum
    else:
        P = S.T @ S / len(S)
    np.fill_diagonal(P, 0.0)
    return P


def confidence_ranked_accounts(elite: Elite, ring: set | None = None,
                               weighted: bool = False,
                               top: int | None = None) -> pd.DataFrame:
    """Accounts ranked by inclusion frequency (confidence). If ground-truth ring
    is given, flags each and so the table doubles as a precision@rank readout."""
    p = inclusion_frequency(elite, weighted=weighted)
    rows = [{"account": int(i), "confidence": float(p[i]),
             "is_ring": (int(i) in ring) if ring is not None else None}
            for i in np.argsort(p)[::-1]]
    df = pd.DataFrame(rows)
    if top:
        df = df.head(top)
    return df.reset_index(drop=True)


def precision_at_k(elite: Elite, ring: set, weighted: bool = False) -> float:
    """Precision of the top-k confidence-ranked accounts against the ring (k =
    elite.k). The headline 'does confidence ranking surface the right accounts'."""
    df = confidence_ranked_accounts(elite, ring, weighted=weighted, top=elite.k)
    return float(df["is_ring"].mean()) if len(df) else 0.0


# ---------------------------------------------------------------------------
# 4. CANDIDATE-RING DIVERSITY ------------------------------------------------
# ---------------------------------------------------------------------------
def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    A, B = set(np.where(a)[0]), set(np.where(b)[0])
    return len(A & B) / len(A | B) if (A | B) else 1.0


def diversity_metrics(elite: Elite, energy_band: float | None = None) -> dict:
    """Quantify how many DISTINCT good candidate rings the run offers (the alert-
    queue value). Within an energy band above the best elite state:
      * n_distinct       - number of unique feasible rings
      * mean_jaccard     - mean pairwise Jaccard SIMILARITY between distinct rings
                           (lower = more diverse alternatives)
      * entropy_norm     - Shannon entropy of the multiplicity distribution,
                           normalised to [0,1] (1 = mass spread evenly over rings)
      * best_energy      - the elite minimum (offset-free)."""
    if not len(elite.states):
        return {"n_distinct": 0, "mean_jaccard": float("nan"),
                "entropy_norm": float("nan"), "best_energy": float("nan")}
    best = elite.energies.min()
    if energy_band is not None:
        m = elite.energies <= best + energy_band
        States, mult = elite.states[m], elite.multiplicity[m]
    else:
        States, mult = elite.states, elite.multiplicity

    M = len(States)
    if M > 1:
        js = [_jaccard(States[i], States[j])
              for i in range(M) for j in range(i + 1, M)]
        mean_j = float(np.mean(js))
    else:
        mean_j = 1.0
    p = mult / mult.sum()
    ent = -np.sum(p * np.log(p + 1e-12))
    ent_norm = float(ent / np.log(M)) if M > 1 else 0.0
    return {"n_distinct": int(M), "mean_jaccard": mean_j,
            "entropy_norm": ent_norm, "best_energy": float(best)}


# ---------------------------------------------------------------------------
# 5. FIGURES -----------------------------------------------------------------
# ---------------------------------------------------------------------------
def plot_inclusion_frequency(elite: Elite, ring: set, path=None,
                             weighted: bool = False, backend: str = "sa"):
    """Sorted inclusion-frequency bars, coloured by ground truth. Ring accounts
    cluster at high confidence, honest accounts at low -- the separation IS the
    confidence signal an analyst would triage on."""
    import matplotlib.pyplot as plt
    p = inclusion_frequency(elite, weighted=weighted)
    order = np.argsort(p)[::-1]
    pv = p[order]
    colors = ["#2ca02c" if int(i) in ring else "#bbbbbb" for i in order]
    show = (pv > 1e-9)
    pv, colors = pv[show], [c for c, s in zip(colors, show) if s]

    fig, ax = plt.subplots(figsize=(max(6, 0.12 * len(pv) + 2), 3.6))
    ax.bar(range(len(pv)), pv, color=colors, width=1.0)
    ax.axvline(elite.k - 0.5, ls="--", c="#d62728", lw=1,
               label=f"top-k cutoff (k={elite.k})")
    ax.set_xlabel("accounts ranked by inclusion frequency")
    ax.set_ylabel("p$_i$ = confidence")
    ax.set_title(f"{backend.upper()} inclusion-frequency confidence "
                 f"({len(elite.states)} distinct elite rings)\n"
                 "green = ground-truth illicit, grey = honest", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def plot_diversity(elite: Elite, ring: set, path=None, max_rings: int = 12,
                   backend: str = "sa"):
    """Membership heatmap of the top distinct elite rings (rows = candidate rings
    best-first, columns = accounts that appear in any of them), plus a Jaccard
    similarity matrix. Shows the alert queue: several overlapping-but-distinct
    near-optimal rings, not one answer."""
    import matplotlib.pyplot as plt
    States = elite.states[:max_rings]
    used = np.where(States.any(axis=0))[0]
    if len(used) == 0:
        used = np.arange(min(elite.states.shape[1], 1))
    M = States[:, used]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6),
                                   gridspec_kw={"width_ratios": [2.2, 1]})
    ax1.imshow(M, aspect="auto", cmap="Greens", interpolation="nearest")
    ax1.set_xticks(range(len(used)))
    ax1.set_xticklabels([str(int(u)) for u in used], fontsize=6, rotation=90)
    for tick, u in zip(ax1.get_xticklabels(), used):
        tick.set_color("#2ca02c" if int(u) in ring else "#999999")
    ax1.set_yticks(range(len(M)))
    ax1.set_yticklabels([f"ring {i+1} (E={elite.energies[i]:.1f})"
                         for i in range(len(M))], fontsize=7)
    ax1.set_xlabel("account (green label = illicit)")
    ax1.set_title("Top distinct candidate rings (membership)", fontsize=10)

    J = np.ones((len(States), len(States)))
    for i in range(len(States)):
        for j in range(len(States)):
            J[i, j] = _jaccard(States[i], States[j])
    im = ax2.imshow(J, cmap="viridis", vmin=0, vmax=1)
    ax2.set_title("pairwise Jaccard\n(1=identical, low=diverse)", fontsize=10)
    ax2.set_xticks(range(len(States))); ax2.set_yticks(range(len(States)))
    fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.suptitle(f"{backend.upper()} candidate-ring diversity (alert queue)",
                 fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sa", choices=["sa", "orbit"])
    ap.add_argument("--reads", type=int, default=400)
    ap.add_argument("--sweeps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    from benchmark import Cell, make_instance
    from calibrate_solver import solve_backend
    inst = make_instance(Cell(2.0, 0.10, 1), seed=args.seed)
    W = inst.objective("anomaly"); a = signal_alpha(W, inst.k)
    r = solve_backend(args.backend, W, inst.k, a, beta_scale=1.0,
                      seed=args.seed, reads=args.reads, sweeps=args.sweeps)

    nrep = 8 if args.backend == "orbit" else None
    ac = autocorrelation_diagnostic(r.samples, n_replicas=nrep)
    print(f"autocorrelation: mean consecutive Hamming {ac['mean_consecutive_hamming']:.2f} "
          f"vs independent baseline {ac['indep_baseline']:.1f} "
          f"(ratio {ac['autocorr_ratio']:.2f}; <1 => correlated, thinning needed)")

    elite = elite_states(r.samples, W, inst.k, occurrences=r.occurrences,
                         elite_frac=0.1)
    print(f"elite: {len(elite.states)} distinct feasible rings "
          f"(best energy {elite.energies.min():.2f})")
    print(f"precision@k (confidence ranking) : {precision_at_k(elite, inst.ring):.3f}")
    print(f"diversity: {diversity_metrics(elite, energy_band=2.0)}")

    plot_inclusion_frequency(elite, inst.ring,
                             f"fig_confidence_{args.backend}.png",
                             backend=args.backend)
    plot_diversity(elite, inst.ring, f"fig_diversity_{args.backend}.png",
                   backend=args.backend)
    print(f"wrote fig_confidence_{args.backend}.png, "
          f"fig_diversity_{args.backend}.png")
