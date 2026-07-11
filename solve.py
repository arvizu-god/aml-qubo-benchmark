"""Simulated-annealing wrapper (dwave-samplers) for the QUBO.

Functions
---------
solve_qubo(bqm, num_reads, num_sweeps, seed, beta_range) -> dimod.SampleSet :
    in: a BQM + sampler controls; out: a SampleSet (records and energies). Used by
    the the earlier path and as the classical-SA reference.
"""

from __future__ import annotations
import time
import dimod
from dwave.samplers import SimulatedAnnealingSampler


def solve_qubo(bqm: dimod.BinaryQuadraticModel,
               num_reads: int = 200,
               num_sweeps: int = 1000,
               seed: int | None = 0,
               beta_range: list | tuple | None = None,
               beta_schedule_type: str = "geometric") -> dimod.SampleSet:
    """Run SA on the BQM. Returns the full SampleSet (use .first for the best).

    num_reads  : independent anneals (more -> better chance of the optimum)
    num_sweeps : Metropolis sweeps per anneal (more -> better per-anneal quality)
    seed       : reproducibility
    beta_range : optional [beta_start, beta_end] inverse-temperature schedule.
                 This is the SA analogue of ORBIT's (beta_start, beta_end), so the
                 beta calibration sweeps an identical knob on both backends.
                 None -> let dwave pick the default range from the BQM energy scale.
    """
    sampler = SimulatedAnnealingSampler()
    kw = dict(num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
    if beta_range is not None:
        kw["beta_range"] = list(beta_range)
        kw["beta_schedule_type"] = beta_schedule_type
    t0 = time.perf_counter()
    ss = sampler.sample(bqm, **kw)
    ss.info["wall_time_s"] = time.perf_counter() - t0
    ss.info["num_reads"] = num_reads
    if beta_range is not None:
        ss.info["beta_range"] = list(beta_range)
    return ss