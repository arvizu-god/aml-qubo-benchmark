"""Single-command the earlier pipeline: generate -> G' -> QUBO -> deflation -> metrics.

Functions
---------
run_pipeline(params, k, ...) -> dict : end-to-end synthetic run returning per-pattern
    recovery metrics. in: GenParams + budget; out: results dict.
"""

from __future__ import annotations
from data_generator import GenParams, generate
from to_network import build_network
from graph import build_gprime, weight_matrix
from qubo import build_qubo, signal_alpha
from solve import solve_qubo
from interpret import (interpret_run, print_interpretation,
                       pattern_densities, per_pattern_recovery)
from deflation import extract_multiple, assign_rounds_to_patterns

from pathlib import Path
for _d in ("figures", "results"):
    Path(_d).mkdir(parents=True, exist_ok=True)


def run_pipeline(params: GenParams | None = None, k: int = 8,
                 epsilon: float = 0.05, alpha: float | None = None,
                 deflate: int = 4, num_reads: int = 300, num_sweeps: int = 2500,
                 seed: int = 0, verbose: bool = True) -> dict:
    params = params or GenParams(seed=seed)        # default 4-pattern toy

    toy = generate(seed=seed, params=params)                       # 1. generate
    G = build_network(toy.transactions, toy.labels, toy.roles,
                      toy.pattern_of)                              # 2. network
    Gp = build_gprime(G, epsilon=epsilon, normalize=True)          # 2. G'
    W = weight_matrix(Gp, params.N)

    densities = pattern_densities(Gp, toy.accounts_by_pattern)

    if deflate and deflate > 1:                                    # 3-4. deflation
        rounds = extract_multiple(W, k=k, rounds=deflate, alpha=alpha,
                                  num_reads=num_reads, num_sweeps=num_sweeps,
                                  seed=seed)
        floor = 0.05 * rounds[0]["induced_weight"] if rounds else 0.0
        tagged = assign_rounds_to_patterns(rounds, toy.pattern_of)
        recovery = per_pattern_recovery(rounds, toy.accounts_by_pattern,
                                        weight_floor=floor)
        result = {"seed": seed, "N": params.N, "k": k, "mode": "deflation",
                  "rounds": tagged, "recovery": recovery,
                  "pattern_densities": densities}
        if verbose:
            print(f"=== deflation run (seed={seed}, N={params.N}, k={k}) ===")
            print("structural G' density per planted pattern (findability):")
            for kind, m in sorted(densities.items(),
                                  key=lambda kv: -kv[1]["density"]):
                print(f"  {kind:<15} induced_w={m['induced_weight']:>6.2f}  "
                      f"w/node={m['density']:.3f}")
            print("\ndeflation rounds:")
            for rd in tagged:
                print(f"  round {rd['round']}: ~{rd['dominant_pattern']:<15} "
                      f"induced_w={rd['induced_weight']:>6.2f}")
            print("\nper-pattern recall (positive-density rounds only):")
            for kind, m in recovery.items():
                print(f"  {kind:<15} {m['recovered']}/{m['size']}  "
                      f"recall={m['recall']:.2f}")
        return result

    # single extraction
    a = alpha if alpha is not None else signal_alpha(W, k)
    ss = solve_qubo(build_qubo(W, k, a), num_reads=num_reads,
                    num_sweeps=num_sweeps, seed=seed)
    result = interpret_run(ss, Gp, toy.labels, k)
    result.update(seed=seed, mode="single", pattern_densities=densities)
    if verbose:
        print(f"=== single-extraction run (seed={seed}, N={params.N}, k={k}) ===")
        print_interpretation(result)
    return result


if __name__ == "__main__":
    run_pipeline()