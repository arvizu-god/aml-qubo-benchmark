"""Backend-swappable solve + joint alpha x beta calibration.

Functions / classes
-------------------
CalResult : one calibration row (alpha_mult, beta_scale, recall, feasible-rate, ...).
matrix_energy(W, k, alpha, S) -> float : offset-free QUBO energy of a set S.
solve_backend(backend, W, k, alpha, beta_scale, reads, sweeps, ...) -> dict :
    solve with 'sa' or 'orbit' under a beta_scale multiplier; out: {S, energy,
    feasible, samples, ...}.
setting_quality(backend, instances, alpha_mult, beta_scale, ...) -> dict :
    mean quality of one (alpha_mult, beta_scale) over instances.
calibrate(backend, instances, alpha_mults, beta_scales, ...) -> pd.DataFrame :
    full calibration sweep. in: instances + grids; out: per-setting metrics frame.
best_setting(df) -> dict : best feasible (alpha_mult, beta_scale) row.
energy_sanity(backend, N, k, seed, reads, sweeps) -> dict : verify the sampler reaches
    the proven MILP optimum on a small instance (energy/set match, opt_gap).
plot_calibration(df, metric, path) -> None : calibration heatmap.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
import pandas as pd

from qubo import build_qubo, qubo_matrix, signal_alpha, selected
from solve import solve_qubo
from solvers import induced, local_search_densest_k, milp_solve


# ---------------------------------------------------------------------------
# 0. RESULT + offset-free energy --------------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class CalResult:
    S: list
    objective: float          # induced W~ weight on the selected set
    energy: float             # MATRIX-convention energy x^T Q x (offset-free)
    feasible: bool
    wall_time_s: float
    samples: np.ndarray | None = None
    occurrences: np.ndarray | None = None


def matrix_energy(W: np.ndarray, k: int, alpha: float, S) -> float:
    """x^T Q x for the selection S, in the offset-free convention both backends
    share (qubo_matrix drops the constant alpha*k^2)."""
    Q = qubo_matrix(W, k, alpha)
    x = np.zeros(W.shape[0]); x[list(S)] = 1.0
    return float(x @ Q @ x)


# ---------------------------------------------------------------------------
# 1. BACKEND ABSTRACTION -----------------------------------------------------
# ---------------------------------------------------------------------------
def solve_backend(backend: str, W: np.ndarray, k: int, alpha: float,
                  beta_scale: float = 1.0, seed: int = 0,
                  reads: int = 300, sweeps: int = 2000,
                  n_replicas: int = 8) -> CalResult:
    """One solve at a fixed (alpha, beta_scale). The beta schedule is AUTO-DERIVED
    from the QUBO energy scale (qubo.auto_beta_range) and its cold end multiplied
    by beta_scale, so the same calibration transfers across problem size (a fixed
    absolute beta does not -- the finding). Returns a CalResult whose energy
    is offset-free (matrix convention) so SA and ORBIT compare.

    backend="sa"    : dwave SimulatedAnnealingSampler, beta_range=[bs, be*scale].
    backend="orbit" : ORBIT LocalSolver (an ORBIT-enabled environment), same scaled schedule."""
    from qubo import auto_beta_range
    W = np.asarray(W, dtype=float)
    bs, be = auto_beta_range(W, k, alpha)
    be *= beta_scale
    if backend == "sa":
        ss = solve_qubo(build_qubo(W, k, alpha), num_reads=reads,
                        num_sweeps=sweeps, seed=seed, beta_range=[bs, be])
        S = selected(ss.first.sample)
        order = list(ss.variables); inv = np.argsort(order)
        samples = ss.record.sample[:, inv].astype(np.int8)
        occ = ss.record.num_occurrences.astype(int)
        return CalResult(sorted(S), induced(W, S), matrix_energy(W, k, alpha, S),
                         len(S) == k, ss.info.get("wall_time_s", float("nan")),
                         samples=samples, occurrences=occ)
    if backend == "orbit":
        from solvers import orbit_solve
        r = orbit_solve(W, k, alpha=alpha, full_sweeps=sweeps,
                        beta_start=bs, beta_end=be, n_replicas=n_replicas)
        return CalResult(r.S, r.objective, matrix_energy(W, k, alpha, r.S),
                         r.feasible, r.wall_time_s, samples=r.samples,
                         occurrences=r.occurrences)
    raise ValueError(f"unknown backend {backend!r}")


# ---------------------------------------------------------------------------
# 2. QUALITY OF ONE SETTING (averaged over seeds) ----------------------------
# ---------------------------------------------------------------------------
def _recall(S, ring) -> float:
    S, ring = set(S), set(ring)
    return len(S & ring) / len(ring) if ring else 0.0


def setting_quality(backend, instances, alpha_mult, beta_scale,
                    objective="anomaly", reads=300, sweeps=2000, seed=0,
                    best_known=None) -> dict:
    """Average solver quality at (alpha_mult x signal_alpha, beta_scale) over a
    list of benchmark Instances. beta_scale multiplies the auto-derived cold-end
    beta. best_known maps instance index -> a reference objective (e.g.
    local-search) so objective_ratio in [0,1] is comparable across instances."""
    recs, ratios, feas, sizes, walls = [], [], [], [], []
    for idx, inst in enumerate(instances):
        W = inst.objective(objective)
        a = alpha_mult * signal_alpha(W, inst.k)
        r = solve_backend(backend, W, inst.k, a, beta_scale=beta_scale,
                          seed=seed, reads=reads, sweeps=sweeps)
        recs.append(_recall(r.S, inst.ring))
        feas.append(float(r.feasible))
        sizes.append(len(r.S))
        walls.append(r.wall_time_s)
        ref = (best_known or {}).get(idx)
        if ref and ref > 0:
            ratios.append(max(0.0, r.objective) / ref)
    return {
        "alpha_mult": alpha_mult, "beta_scale": beta_scale,
        "recall": float(np.mean(recs)),
        "objective_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        "feasible_rate": float(np.mean(feas)),
        "mean_size": float(np.mean(sizes)),
        "wall_s": float(np.mean(walls)),
    }


# ---------------------------------------------------------------------------
# 3. THE 2-D CALIBRATION SWEEP ----------------------------------------------
# ---------------------------------------------------------------------------
DEFAULT_ALPHA_MULTS = (0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_BETA_SCALES = (0.5, 1.0, 2.0, 4.0)


def calibrate(backend="sa", instances=None, alpha_mults=DEFAULT_ALPHA_MULTS,
              beta_scales=DEFAULT_BETA_SCALES, objective="anomaly",
              reads=300, sweeps=2000, seed=0) -> pd.DataFrame:
    """Joint alpha x beta sweep -> one row per (alpha_mult, beta_scale). Quality is
    averaged over the supplied calibration instances (draw them from TUNING_SEEDS).
    A local-search reference per instance anchors objective_ratio in [0,1]. The
    beta axis is a MULTIPLIER on the auto-derived cold-end beta, so the surface is
    size-transferable."""
    if instances is None:
        from benchmark import Cell, make_instance
        from seeds import TUNING_SEEDS
        cell = Cell(2.0, 0.10, 1)
        instances = [make_instance(cell, s) for s in list(TUNING_SEEDS)[:3]]

    best_known = {}
    for idx, inst in enumerate(instances):
        W = inst.objective(objective)
        best_known[idx] = local_search_densest_k(W, inst.k, seed=0).objective

    rows = []
    for am in alpha_mults:
        for bsc in beta_scales:
            rows.append(setting_quality(backend, instances, am, bsc,
                                        objective=objective, reads=reads,
                                        sweeps=sweeps, seed=seed,
                                        best_known=best_known))
    return pd.DataFrame(rows)


def best_setting(df: pd.DataFrame) -> dict:
    """Pick the canonical (alpha_mult, beta_scale): highest recall among
    cardinality-holding cells, tie-broken toward the SMALLEST alpha (least signal
    distortion) then the highest objective_ratio."""
    ok = df[df["feasible_rate"] >= 0.99]
    pool = ok if len(ok) else df
    best = pool.sort_values(
        ["recall", "alpha_mult", "objective_ratio"],
        ascending=[False, True, False]).iloc[0]
    return best.to_dict()


# ---------------------------------------------------------------------------
# 4. ENERGY SANITY-CHECK vs the EXACT OPTIMUM (small instances) -------------
# ---------------------------------------------------------------------------
def energy_sanity(backend="sa", N=14, k=4, seed=0, reads=400, sweeps=2000,
                  beta_scale=1.0) -> dict:
    """On an instance small enough for an exact MILP optimum, confirm the sampler
    reaches (or how far it sits above) the true minimum energy. Energies are in
    the offset-free matrix convention, so this transfers verbatim to ORBIT. The
    beta schedule is auto-derived (cold end x beta_scale)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((N, N))
    for i in range(k):
        for j in range(i + 1, k):
            W[i, j] = W[j, i] = rng.uniform(0.6, 1.0)
    for _ in range(2 * N):
        i, j = rng.integers(0, N, 2)
        if i != j:
            W[i, j] = W[j, i] = max(W[i, j], rng.uniform(0.0, 0.25))
    a = signal_alpha(W, k)

    mi = milp_solve(W, k, time_limit=30)
    opt_S, opt_obj = mi.S, mi.objective
    opt_E = matrix_energy(W, k, a, opt_S)

    r = solve_backend(backend, W, k, a, beta_scale=beta_scale, seed=seed,
                      reads=reads, sweeps=sweeps)
    gap = (opt_obj - r.objective) / opt_obj if opt_obj else float("nan")
    return {
        "backend": backend, "N": N, "k": k, "alpha": a,
        "milp_optimal": bool(mi.info.get("optimal")),
        "opt_S": opt_S, "opt_energy": opt_E, "opt_objective": opt_obj,
        "solver_S": r.S, "solver_energy": r.energy, "solver_objective": r.objective,
        "energy_match": abs(r.energy - opt_E) < 1e-6,
        "set_match": set(r.S) == set(opt_S),
        "opt_gap": gap, "feasible": r.feasible,
    }


# ---------------------------------------------------------------------------
# 5. FIGURE -- the calibration surface --------------------------------------
# ---------------------------------------------------------------------------
def plot_calibration(df: pd.DataFrame, metric="recall", path=None,
                     backend="sa"):
    """Heatmap of `metric` over (alpha_mult x beta_scale), with feasibility hatched
    where the cardinality constraint failed (feasible_rate < 0.99). beta_scale is
    a multiplier on the auto-derived cold-end beta. The bright plateau is the
    operating region; dim edges are the alpha-too-small (cardinality breaks) and
    alpha-too-large (signal washout) failure modes the report describes."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    am = sorted(df["alpha_mult"].unique())
    bsc = sorted(df["beta_scale"].unique())
    M = np.full((len(am), len(bsc)), np.nan)
    F = np.zeros((len(am), len(bsc)), dtype=bool)
    for _, r in df.iterrows():
        i, j = am.index(r["alpha_mult"]), bsc.index(r["beta_scale"])
        M[i, j] = r[metric]
        F[i, j] = r["feasible_rate"] < 0.99

    fig, ax = plt.subplots(figsize=(1.4 * len(bsc) + 2, 1.1 * len(am) + 2))
    im = ax.imshow(M, origin="lower", cmap="viridis", vmin=0,
                   vmax=max(1.0, np.nanmax(M)), aspect="auto")
    ax.set_xticks(range(len(bsc))); ax.set_xticklabels([f"{b:g}x" for b in bsc])
    ax.set_yticks(range(len(am)))
    ax.set_yticklabels([f"{a:g}x" for a in am])
    ax.set_xlabel(r"$\beta_{\mathrm{end}}$ scale (x auto-derived)")
    ax.set_ylabel(r"$\alpha$ (x signal_alpha)")
    for i in range(len(am)):
        for j in range(len(bsc)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < 0.6 * np.nanmax(M) else "black",
                        fontsize=8)
            if F[i, j]:
                ax.add_patch(mpatches.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                             hatch="///", edgecolor="#d62728", lw=0))
    fig.colorbar(im, ax=ax, label=metric)
    ax.set_title(f"{backend.upper()} calibration: {metric} over "
                 r"$\alpha\times\beta$ scale"
                 "\n(red hatch = cardinality |S|!=k)", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sa", choices=["sa", "orbit"])
    ap.add_argument("--reads", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=1500)
    ap.add_argument("--nseeds", type=int, default=2)
    args = ap.parse_args()

    from benchmark import Cell, make_instance
    from seeds import TUNING_SEEDS
    cell = Cell(2.0, 0.10, 1)
    insts = [make_instance(cell, s) for s in list(TUNING_SEEDS)[:args.nseeds]]

    print(f"== energy sanity-check vs exact MILP ({args.backend}) ==")
    es = energy_sanity(backend=args.backend, reads=args.reads, sweeps=args.sweeps)
    print(f"  MILP optimal proved : {es['milp_optimal']}")
    print(f"  exact   energy/obj  : {es['opt_energy']:.3f} / {es['opt_objective']:.3f}")
    print(f"  solver  energy/obj  : {es['solver_energy']:.3f} / {es['solver_objective']:.3f}")
    print(f"  energy match        : {es['energy_match']}   set match: {es['set_match']}")
    print(f"  opt_gap             : {es['opt_gap']:.3f}   feasible: {es['feasible']}")

    t0 = time.perf_counter()
    print(f"\n== joint alpha x beta calibration ({args.backend}, "
          f"{args.nseeds} tuning seeds) ==")
    df = calibrate(backend=args.backend, instances=insts, reads=args.reads,
                   sweeps=args.sweeps)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.round(3).to_string(index=False))
    print(f"\nrecommended setting: {best_setting(df)}")
    plot_calibration(df, "recall", f"fig_calibration_{args.backend}.png",
                     backend=args.backend)
    print(f"wrote fig_calibration_{args.backend}.png "
          f"({time.perf_counter() - t0:.0f}s)")
