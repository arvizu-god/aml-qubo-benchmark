# Objective Mismatch and Preprocessing Leakage in Flow-Aware Densest-k-Subgraph QUBO Methods for AML Screening

Replication package for the paper of the same title (A. A. Arvizu-Velazquez,
2026; arXiv id to be added). This is a **negative benchmark**: money-laundering
ring detection is framed as an edge-weighted densest-k-subgraph problem on a
flow-aware graph G', encoded as a QUBO, and evaluated leak-free against simple
classical baselines. In the synthetic and AMLSim settings tested here, we find
no evidence that this densest-k QUBO objective improves AML group screening
over those baselines; the analysis attributes the gap to objective mismatch
and documents a preprocessing-induced recall inflation that the frozen
pipeline removes.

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

- **ORBIT.** The proprietary ORBIT 0.6.0 p-bit annealer (Quantum Dice,
  Trinity Challenge 2026 material) is not redistributable: no wheel, no
  source, and no ORBIT result rows or figures are included. The code treats
  ORBIT as an optional backend behind guarded imports, so every classical
  experiment runs without it. The published sampler benchmark covers the
  D-Wave Ocean sampler family only.
- **IBM AMLSim raw data.** Regenerable from the public AMLSim generator; see
  `ibm/README.md`. Only derived aggregates are shipped in `ibm_results/`.
- **No real bank transaction data are used anywhere in this work.**

## Data availability statement (paper text)

> The synthetic generator, experiment scripts, result CSVs, and plotting code
> are available at [repository URL] and archived at [Zenodo DOI]. The IBM
> AMLSim data are not redistributed; they can be regenerated from the public
> AMLSim benchmark using the windowing parameters specified in the appendix.
> No real bank transaction data are used in this work.

## Citing

See `CITATION.cff`. Fill in the repository URL, Zenodo DOI, and arXiv id at
release time; the tagged release must match the submitted manuscript and the
commit hash is cited in the paper.

## License

MIT (see `LICENSE`). The AMLSim benchmark and the ORBIT software are governed
by their own licenses and are not part of this package.
