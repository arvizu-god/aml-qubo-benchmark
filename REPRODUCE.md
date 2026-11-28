# Regenerating every table and figure

`python reproduce_all.py --full` runs everything below in dependency order.
This file is the artifact-by-artifact reference for running stages by hand.
All commands are executed from the repo root; outputs land in `results/` and
`figures/` (scripts that historically wrote to the root are relocated by
`reproduce_all.py`; when running by hand, move them as noted).

Environment: `pip install -r requirements.txt`. `highspy` is required for
certified MILP optimality; without it `proved_optimal` is `False` everywhere.

## 0. Environment and verification batteries

```
python environment_check.py
python verify_objective.py             # leak fix + anomaly objective
python verify_benchmark_grid.py        # hard grid + unified solver interface
python verify_exact.py --N 18 --n 20   # certificate gate: brute force vs HiGHS
                                       # -> results/exact_certificate_gate.csv
python verify_solver_benchmarks.py     # calibration / benchmark / scaling / confidence
python verify_pipeline.py              # decomposition + alert pipeline
```

## 1. E1 — classical benchmark grid (main table)

`results/benchmark_results.csv`, `results/master_table.csv`,
`figures/fig_phase_recall.png`, `figures/fig_phase_f1.png`

```
python benchmark_run.py --full --reads 250 --sweeps 1500 --repeats 3
```

36 cells x 20 test seeds x 6 classical methods
(`topk_degree, greedy, local_search, milp, sa, flowscope`). MILP dominates the
wall clock at N = 100. The `opt_gap` column is measured against the best known
feasible solution; it is a certified optimality gap only where `target_proved`
is `True`.

## 2. E6 — mixed hard family + per-typology recall

`results/benchmark_mixed.csv`, `results/master_table_mixed.csv`,
`results/mixed_topology_recall.csv`, `results/mixed_topology_recall_long.csv`,
`figures/fig_phase_mixed_recall.png`, `figures/fig_phase_mixed_f1.png`

```
python benchmark_run.py --full --instance-family mixed --reads 200 --sweeps 1200 --repeats 3
```

The frozen `results/benchmark_mixed.csv` was made with SA reads 200, sweeps 1200 and
3 repeats (the `benchmark_run.py` CLI defaults). An earlier version of this file gave
`--reads 250 --sweeps 1500`; those settings do not reproduce the frozen SA rows. Checked
2026-11-28 on cell ratio 1, decoys 2, seed 100: objective_best and mean recall match only
at 200/1200 among 250/1500, 200/1200, 300/2000 and 400/2500. The full 160-instance SA
rerun at 200/1200 (`benchmark_mixed_rerun.py`) reproduces recall and objective_best on
160/160 rows.

## 3. Sweeps

```
python sweep_alpha.py --nseeds 20
#   -> results/alpha_sweep.csv, figures/fig_alpha_sensitivity.png

python sweep_epsilon.py --cells 3 --nseeds 20 --eps 0.0 0.01 0.02 0.05 0.1 0.2
#   -> results/epsilon_sweep.csv, figures/fig_epsilon_tradeoff.png

python sweep_k.py --cells 3 --nseeds 20 --k-mult 0.5 0.75 1.0 1.25 1.5 2.0
#   -> results/k_sweep.csv, figures/fig_k_sensitivity.png
```

## 4. E4 — phase-separated scaling

`results/scaling_results.csv`, `figures/fig_scaling.png`,
`figures/fig_scaling_phases.png`

```
python scaling.py --phases --Ns 20 30 50 80 120 200 300 --nseeds 5 --repeats 3 --sweeps 2500
```

## 5. E2.7 — sampler-family benchmark (classical Ocean samplers)

`results/sampler_benchmark.csv`, `results/sampler_benchmark_summary.csv`,
`figures/fig_sampler_scaling.png`, `figures/fig_sampler_quality.png`

```
python sampler_benchmark.py --full --Ns 20 30 50 80 --nseeds 20 --reads 400 --sweeps 2500
# writes to the repo root; move the two CSVs to results/ and the two PNGs to figures/
```

The shipped frozen CSVs contain the D-Wave Ocean sampler family only. ORBIT
rows from the challenge phase are permission-gated and are not part of this
package.

## 6. Confidence / diversity (SA)

`figures/fig_confidence_sa.png`, `figures/fig_diversity_sa.png`,
`results/confidence_sa.txt`

```
python regen_confidence_sa.py --reads 400 --sweeps 2500
# writes the two PNGs to the repo root; move them to figures/
python run_confidence.py sa       # also writes results/confidence_sa.txt
```

## 7. Per-typology recall breakdown

`results/topology_breakdown.csv`, `figures/fig_topology_breakdown.png`

```
python topology_breakdown.py --nseeds 5
# writes to the repo root; move the CSV to results/ and the PNG to figures/
```

## 8. E2.10 — certified exact-optimum recall

`results/exact_optimum_recall.csv`, `results/exact_optimum_recall_paired.csv`,
`results/exact_optimum_recall_surrogate.csv` (and `_tuning` variants),
`figures/fig_exact_optimum_recall.png`

```
python exact_optimum_recall.py                       # TEST_SEEDS
python exact_optimum_recall.py --seed-pool tuning    # TUNING_SEEDS
```

Brute force is tractable to about C(28,8); N = 32 is excluded by design. The
surrogate table extends the exact-optimum argument to N beyond brute force.

## 9. E2.11 — objective-recall correlation (no new solves)

`results/objective_recall_corr.csv`,
`results/objective_recall_corr_summary.csv`,
`figures/fig_objective_vs_recall.png`

```
python objective_recall_corr.py
```

Runs on the frozen `results/benchmark_results.csv`. Reports the
within-instance Spearman rho (across methods; the headline number) and the
within-method rho (across instances; the difficulty control) with stratified
bootstrap CIs, and prints the pre-registered decision rule.

## 10. IBM / AMLSim generalization test

`ibm_results/ibm_results.csv`, `ibm_results/ibm_alerts.csv`,
`ibm_results/ibm_candidate_recall.csv`,
`ibm_results/fig_ibm_generalization.png`

Requires the non-redistributed AMLSim CSVs in `ibm/` (see `ibm/README.md`).

```
python ibm_experiment.py --data-dir ibm --out-dir ibm_results \
    --t-start 45 --t-window 10 --backend sa \
    --max-candidates 40 --reads 120 --sweeps 700 --seed 100
```

## 11. Pipeline demo (decomposition validity + ranked alerts)

```
python run_pipeline_demo.py validity --nseeds 20
python run_pipeline_demo.py alerts sa --seed 100 --reads 400 --sweeps 2500
```

## Known gaps (tracked for the journal release)

Two manuscript figures currently have no standalone regeneration script and
ship as frozen artifacts only: `figures/fig_paired_stats.png` (with
`results/paired_stats_recall.csv`) and `figures/fig_epsilon_leak.png`. The
pipeline schematics `fig1_pipeline.png` / `fig2_methods.png` are produced by
the plotting functions in `figures.py` but likewise lack a driver script.
These will gain scripts (or be regenerated into the standard flow) before the
journal submission.
