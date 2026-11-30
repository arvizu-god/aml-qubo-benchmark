# Objective Mismatch Limits Densest-Subgraph Detection of Money-Laundering Typologies

Replication package for the paper of the same title (A. A. Arvizu-Velazquez,
2026). Money-laundering screening under a review budget is posed as an
edge-weighted densest-k-subgraph problem on a flow-aware transaction graph,
encoded as a binary quadratic program, and evaluated per planted laundering
typology against Top-k degree and a FlowScope-style flow detector, with an
external check on IBM AMLSim. Ablations of the preprocessing, an oracle test
and certified exact optima on small networks separate the density term from
the preprocessing: the long-cycle blind spot belongs to the density term, and
the mixing-pool blind spot to the directionality reweighting. A global-maximum
normalization before pruning inflates apparent recall; the frozen pipeline uses
a robust normalization instead.

Version 1.2.0 holds the code and results of the revised manuscript; see
`CHANGELOG.md`. The result files of v1.1.0, the version behind the submitted
manuscript, are unchanged in `results/` and `figures/`, and every revision
output is in `results/revision/` and `figures/revision/`.

## Quick start

```
pip install -r requirements.txt        # or: conda env create -f environment.yml
python environment_check.py            # imports, data, miniature solve
python reproduce_all.py --quick        # every stage at tiny parameters (minutes)
python reproduce_all.py --full         # paper-grade run (many hours)
```

`highspy` is required for genuine MILP optimality certificates. Without it the
CBC fallback still runs, but `proved_optimal` remains `False` on every
instance and no certified optimality gap can be reported.

## What is here

| Path | Contents |
|---|---|
| `*.py` (root) | All library modules, experiment drivers, and verification batteries. Imports are flat; run everything from the repo root. |
| `reproduce_all.py` | One-command reproduction of every table and figure (`--quick` / `--full`, stage selection with `--only` / `--skip`). |
| `data/` | The synthetic demo transaction set and labels. All benchmark instances are regenerated from `data_generator.py` with the seeds in `seeds.py`. |
| `results/` | Frozen result CSVs exactly as used by the manuscript (raw per-instance rows plus processed summary tables). |
| `figures/` | Frozen figures as cited by the manuscript. |
| `ibm/` | Placeholder only. The IBM AMLSim CSVs are **not redistributed**; see `ibm/README.md` to regenerate them. |
| `ibm_results/` | Derived aggregate tables and the figure for the AMLSim generalization test. |
| `results/revision/`, `figures/revision/` | Outputs of the revision (v1.2.0). `results/revision/REVISION_RESULTS.md` maps every number added in the revision to its file, column and filter. |
| `REPRODUCE.md` | Artifact-by-artifact regeneration commands (what `reproduce_all.py` runs). |
| `IBM_REPRODUCE.md`, `PIPELINE_REPRODUCE.md` | Details for the AMLSim experiment and the decomposition/alert pipeline. |

## Reproducibility design

- **Disjoint seed pools.** `seeds.py` fixes `TUNING_SEEDS = range(0, 8)` for
  calibration and sweeps and `TEST_SEEDS = range(100, 120)` for every reported
  number; the pools are asserted disjoint at import.
- **Frozen preprocessing.** epsilon = 0.05 pruning with robust log-percentile
  normalization (the leak-free configuration), anomaly objective with
  directionality mode and p = 2.
- **Certified exactness only.** `exact.py` credits `proved_optimal` only when
  HiGHS reports a MIP gap at or below tolerance, never from a status string or
  wall clock. `verify_exact.py` gates this against brute-force enumeration
  (20/20 agreement at N = 18). The `opt_gap` column in the frozen grid CSVs is
  measured against the best known feasible solution, not a proved optimum,
  except where `target_proved` is `True`.
- **Two code paths, kept separate.** The grid path
  (`benchmark.make_instance` -> `benchmark_run.py`) hands the full N = 100
  matrix to every solver with no decomposition; it is the source of the main
  method-ranking table. The pipeline path (`pipeline.run_pipeline` with
  `candidates.seed_and_expand`) produces the ranked alert queue and the AMLSim
  results.

## What is intentionally not included

- **IBM AMLSim raw data.** Regenerable from the public AMLSim generator; see
  `ibm/README.md`. Only derived aggregates are shipped in `ibm_results/`.
- **No real bank transaction data are used anywhere in this work.**

## Citing

See `CITATION.cff`. Each release is archived on Zenodo; the DOI of a release
is shown on its Zenodo record. All versions:
https://doi.org/10.5281/zenodo.21312888 (v1.0.0: 10.5281/zenodo.21312889;
v1.1.0: 10.5281/zenodo.21332538; v1.2.0, revised manuscript:
10.5281/zenodo.24667164).

## License

MIT (see `LICENSE`). The AMLSim benchmark and the ORBIT software are governed
by their own licenses and are not part of this package.
