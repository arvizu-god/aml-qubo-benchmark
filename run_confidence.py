"""Generate the canonical confidence + diversity artifacts for one backend.

Usage: python run_confidence.py [sa|orbit]
Runs the chosen solver on a representative instance, thins/dedupes to elite states,
and writes the confidence/diversity text summary and figures.
"""
import sys, time
import multiprocessing as mp
import numpy as np
from pathlib import Path
from qubo import signal_alpha
import confidence as cf
from calibrate_solver import solve_backend


def main():
    # Ensure output directories exist (idempotent; data -> results/, images -> figures/).
    for _d in ("figures", "results"):
        Path(_d).mkdir(parents=True, exist_ok=True)

    backend = sys.argv[1] if len(sys.argv) > 1 else "sa"
    t0 = time.time()

    if backend == "sa":
        from benchmark import Cell, make_instance
        inst = make_instance(Cell(2.0, 0.10, 1), seed=100)
        W, k, ring = inst.objective("anomaly"), inst.k, inst.ring
        reads, sweeps, nrep = 500, 2500, None
    else:  # orbit at a small, cardinality-feasible size
        from scaling import scaling_instance
        W, k, ring, _G = scaling_instance(N=28, seed=100)
        reads, sweeps, nrep = 300, 2000, 8

    a = signal_alpha(W, k)
    r = solve_backend(backend, W, k, a, beta_scale=(2.0 if backend == "sa" else 1.0),
                      seed=100, reads=reads, sweeps=sweeps,
                      n_replicas=(nrep or 8))
    print(f"{backend}: |S|={len(r.S)} feasible={len(r.S)==k} "
          f"recall={len(set(r.S)&ring)/len(ring):.3f}", flush=True)

    ac = cf.autocorrelation_diagnostic(r.samples, n_replicas=nrep)
    print(f"autocorr ratio {ac['autocorr_ratio']:.3f} "
          f"(mean consec Hamming {ac['mean_consecutive_hamming']:.2f} / "
          f"baseline {ac['indep_baseline']:.1f})", flush=True)

    elite = cf.elite_states(r.samples, W, k, occurrences=r.occurrences,
                            elite_frac=0.10, feasible_only=True)
    print(f"elite: {len(elite.states)} distinct feasible rings, "
          f"best energy {elite.energies.min():.1f}", flush=True)

    pk = cf.precision_at_k(elite, ring)
    # relative energy band: 2% of |best energy| (meaningful at any scale)
    band = 0.02 * abs(float(elite.energies.min()))
    dv = cf.diversity_metrics(elite, energy_band=band)
    print(f"precision@k {pk:.3f} | diversity {dv}", flush=True)

    cf.plot_inclusion_frequency(elite, ring,
                                f"figures/fig_confidence_{backend}.png",
                                backend=backend)
    cf.plot_diversity(elite, ring, f"figures/fig_diversity_{backend}.png",
                      backend=backend)

    # persist the headline numbers
    with open(f"results/confidence_{backend}.txt", "w") as f:
        f.write(f"backend={backend} N={W.shape[0]} k={k}\n")
        f.write(f"|S|={len(r.S)} recall={len(set(r.S)&ring)/len(ring):.3f}\n")
        f.write(f"autocorr_ratio={ac['autocorr_ratio']:.3f}\n")
        f.write(f"n_distinct_elite={len(elite.states)} precision@k={pk:.3f}\n")
        f.write(f"diversity(band={band:.1f})={dv}\n")
    print(f"wrote figures/fig_confidence_{backend}.png, "
          f"figures/fig_diversity_{backend}.png ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()