"""Fast environment smoke test for the public replication package.

Checks, in order:
  1. required third-party imports (numpy, pandas, networkx, matplotlib,
     dimod, dwave.samplers, pulp);
  2. the optional exact-certificate backend (highspy). Without it, MILP
     falls back to CBC and NO optimality certificate can be issued
     (`proved_optimal` stays False everywhere);
  3. local project imports (catches missing files immediately);
  4. presence of the shipped data and frozen result artifacts;
  5. a miniature end-to-end solve: generate -> G' -> anomaly QUBO -> SA.

Exit code 0 means the environment can run every classical experiment in
REPRODUCE.md. ORBIT (the proprietary p-bit backend used during the Trinity
Challenge) is intentionally NOT checked: it is not part of this public
package, and every script treats it as an optional backend.

Usage:  python environment_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path


def fail(msg: str) -> None:
    print(f"FAIL  {msg}")
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"ok    {msg}")


def main() -> None:
    # 1. third-party imports -------------------------------------------------
    try:
        import numpy as np
        import pandas as pd            # noqa: F401
        import networkx as nx          # noqa: F401
        import matplotlib
        matplotlib.use("Agg")
        import dimod                   # noqa: F401
        from dwave.samplers import SimulatedAnnealingSampler  # noqa: F401
        import pulp                    # noqa: F401
    except ImportError as e:
        fail(f"missing dependency: {e}\n      pip install -r requirements.txt")
    ok("third-party imports (numpy, pandas, networkx, matplotlib, dimod, "
       "dwave-samplers, pulp)")

    # 2. optional certificate backend ----------------------------------------
    try:
        import highspy                 # noqa: F401
        ok("highspy present: MILP optimality certificates available")
    except ImportError:
        print("WARN  highspy missing: exact.py falls back to CBC and cannot "
              "issue optimality certificates (proved_optimal stays False). "
              "pip install highspy")

    # 3. project imports ------------------------------------------------------
    try:
        import data_generator          # noqa: F401
        import to_network              # noqa: F401
        import graph                   # noqa: F401
        import qubo                    # noqa: F401
        import solve                   # noqa: F401
        import solvers                 # noqa: F401
        import baselines               # noqa: F401
        import exact                   # noqa: F401
        import pipeline                # noqa: F401
        import benchmark               # noqa: F401
        from seeds import TUNING_SEEDS, TEST_SEEDS
        assert set(TUNING_SEEDS).isdisjoint(TEST_SEEDS)
    except Exception as e:
        fail(f"project import failed: {e}")
    ok("project imports and disjoint seed pools")

    # 4. shipped artifacts ----------------------------------------------------
    required = [
        "data/transactions.csv",
        "data/labels.csv",
        "results/benchmark_results.csv",
        "results/master_table.csv",
    ]
    for rel in required:
        if not Path(rel).exists():
            fail(f"missing shipped artifact: {rel} (run from the repo root)")
    ok("shipped data and frozen result tables present")

    if not Path("ibm/transactions.csv").exists():
        print("note  ibm/ data absent: the AMLSim CSVs are not redistributed. "
              "See ibm/README.md to regenerate them; the IBM experiment is "
              "skipped until they are in place.")

    # 5. miniature end-to-end solve -------------------------------------------
    # generate -> G' -> anomaly objective -> SA, via the same entry points the
    # benchmark uses (benchmark.make_instance + solvers.sa_solve).
    from benchmark import Cell, make_instance
    from solvers import sa_solve

    inst = make_instance(Cell(2.0, 0.10, 1), seed=100)
    res = sa_solve(inst.W_anom, inst.k, num_reads=30, num_sweeps=200, seed=0)
    hit = len(set(res.S) & inst.ring)
    ok(f"miniature solve completed (N={inst.toy.params.N}, k={inst.k}, "
       f"|S|={len(res.S)}, feasible={res.feasible}, "
       f"ring overlap {hit}/{len(inst.ring)})")

    print("\nPASS  environment ready for the classical replication workflow")


if __name__ == "__main__":
    main()
