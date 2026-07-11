"""Regenerate the SA confidence + diversity figures on the FROZEN Option A config.

Why this script instead of `python confidence.py --backend sa`:
the confidence.py __main__ path solves via calibrate_solver.solve_backend, which
AUTO-DERIVES a beta schedule (auto_beta_range) and scales it. That is a different
sampler configuration from the frozen `sa` method used in the main results table,
whose config is Option A: signal_alpha (margin 2) + sampler-default beta
(beta_range=None). This script calls solvers.sa_solve directly, so the figures are
traceable to the exact method reported in master_table.csv.

Frozen instance: Cell(amount_ratio=2.0, background_density=0.10, n_decoys=1),
robust normalization, anomaly objective. This is a standard main-grid cell; its
planted illicit set is scatter_gather(13) + smurf_fan(11) + mixing_pool(6) = 30,
so N=100 and k=30 (matches the existing SA figure).

Run in the `trinity` conda env (needs the dwave SimulatedAnnealingSampler):
    python regen_confidence_sa.py --seed 100 --reads 400 --sweeps 2500

Outputs: fig_confidence_sa.png, fig_diversity_sa.png, and a provenance line to
paste into the figure caption.
"""
from __future__ import annotations
import argparse

import numpy as np

from benchmark import Cell, make_instance
from qubo import signal_alpha
from solvers import sa_solve
from confidence import (elite_states, plot_inclusion_frequency, plot_diversity,
                        autocorrelation_diagnostic, precision_at_k,
                        diversity_metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100,
                    help="TEST-pool seed for the representative instance")
    ap.add_argument("--reads", type=int, default=400,
                    help="num_reads (match the E2.7 sampler benchmark: 400)")
    ap.add_argument("--sweeps", type=int, default=2500,
                    help="num_sweeps (match the E2.7 sampler benchmark: 2500)")
    ap.add_argument("--amount-ratio", type=float, default=2.0)
    ap.add_argument("--bg-density", type=float, default=0.10)
    ap.add_argument("--n-decoys", type=int, default=1)
    args = ap.parse_args()

    # 1. Frozen instance (robust norm, anomaly objective are the make_instance defaults).
    inst = make_instance(Cell(args.amount_ratio, args.bg_density, args.n_decoys),
                         seed=args.seed)
    W = inst.objective("anomaly")
    k = inst.k
    alpha = signal_alpha(W, k)          # Option A alpha (margin 2), pinned explicitly
    N = W.shape[0]

    # 2. Solve with the EXACT frozen `sa` method: beta_range=None => sampler default.
    res = sa_solve(W, k, alpha=alpha, num_reads=args.reads,
                   num_sweeps=args.sweeps, seed=args.seed, beta_range=None)

    # 3. Elite ensemble (feasible size-k rings, best-first, deduped).
    elite = elite_states(res.samples, W, k, occurrences=res.occurrences,
                         alpha=alpha, elite_frac=0.1)

    # 4. Diagnostics for the caption / provenance record.
    ac = autocorrelation_diagnostic(res.samples)
    prec = precision_at_k(elite, inst.ring)
    div = diversity_metrics(elite, energy_band=2.0)

    print("=" * 72)
    print("PROVENANCE (paste into the figure caption / freeze log)")
    print("=" * 72)
    print(f"  instance         : Cell(amount_ratio={args.amount_ratio}, "
          f"background_density={args.bg_density}, n_decoys={args.n_decoys})")
    print(f"  seed             : {args.seed}   (TEST pool)")
    print(f"  N, k             : N={N}, k={k}")
    print(f"  objective        : anomaly (directionality-modulated W_anom)")
    print(f"  normalization    : robust (frozen pipeline)")
    print(f"  config           : Option A -- signal_alpha(margin=2)={alpha:.4f}, "
          f"beta_range=None (sampler default)")
    print(f"  sampler          : dwave SimulatedAnnealingSampler, "
          f"reads={args.reads}, sweeps={args.sweeps}")
    print(f"  distinct elites  : {len(elite.states)}")
    print(f"  best energy      : {float(elite.energies.min()):.3f}")
    print(f"  energy spread    : {float(elite.energies.max() - elite.energies.min()):.3f} "
          f"(degeneracy: many near-equal-energy configurations)")
    print(f"  precision@k      : {prec:.3f}   (illicit fraction of the top-k confidence)")
    print(f"  diversity        : {div}")
    print(f"  autocorr ratio   : {ac['autocorr_ratio']:.2f} "
          f"(<1 => correlated draws)")
    print("=" * 72)

    # 5. Figures.
    plot_inclusion_frequency(elite, inst.ring, "fig_confidence_sa.png", backend="sa")
    plot_diversity(elite, inst.ring, "fig_diversity_sa.png", backend="sa")
    print("wrote fig_confidence_sa.png, fig_diversity_sa.png")


if __name__ == "__main__":
    main()