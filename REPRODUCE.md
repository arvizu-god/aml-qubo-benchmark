# Regenerating every table and figure

`python reproduce_all.py --full` runs everything below in dependency order.
This file is the artifact-by-artifact reference for running stages by hand.
All commands are executed from the repo root; outputs land in `results/` and
`figures/` (scripts that historically wrote to the root are relocated by
`reproduce_all.py`; when running by hand, move them as noted).
Revision outputs (IJDSA major revision) land in `results/revision/` and
`figures/revision/`; see section 12.

`python reproduce_all.py --quick` is a smoke test of every stage at tiny
settings. It runs in a scratch copy of the working tree (a new temp folder, or
`--sandbox DIR`), because the quick variants of sections 1 to 9 write to the
frozen `results/` and `figures/` paths. `--in-place` restores the old behaviour.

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

Revised Fig. 4 (recall vs N + wall clock by phase, from this CSV):
`figures/revision/fig4_scaling` (section 12).

## 5. E2.7 — sampler-family benchmark (classical Ocean samplers)

`results/sampler_benchmark.csv`, `results/sampler_benchmark_summary.csv`,
`figures/fig_sampler_scaling.png`, `figures/fig_sampler_quality.png`

```
python sampler_benchmark.py --full --Ns 20 30 50 80 --nseeds 20 --reads 400 --sweeps 2500
# writes to the repo root; move the two CSVs to results/ and the two PNGs to figures/
```

The shipped frozen CSVs contain the D-Wave Ocean sampler family only. ORBIT
rows from the challenge phase are permission-gated and are not part of this
package. Revised Fig. 5 (the four diagnostic panels, from the summary CSV):
`figures/revision/fig5_sampler_diagnostics` (section 12).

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
python topology_breakdown.py --nseeds 20 --milp-backend cbc
# writes to the repo root; move the CSV to results/ and the PNG to figures/
```

The frozen `results/topology_breakdown.csv` has 20 test seeds (100 to 119);
an earlier version of this file gave `--nseeds 5` (the script default), which
does not reproduce it. Its milp rows were made with CBC; the script default
`--milp-backend auto` picks HiGHS when highspy is installed and gives different
milp rows (15 s incumbents, no proof either way). Revised Fig. 2 (display names,
random reference 0.40) and its p = 0 / p = 2 version:
`figures/revision/fig2_typology`, `fig2_typology_p0_p2` (section 12).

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

## 12. Revision stages (IJDSA major revision)

Every command writes only to `results/revision/` and `figures/revision/`
(`--smoke` variants: `results/revision/smoke/`, git-ignored). Each is a stage of
`reproduce_all.py` (stage name in brackets). Full-run times are wall clock on
the machine in `results/revision/environment_report.txt`, taken from the run
logs of the committed outputs (envreport and `cost_model.py` timed separately
on 2026-11-28; that rerun reproduced the three cost CSVs byte for byte); quick
times are from `reproduce_all.py --quick` on the same machine (2026-11-28; all
25 stages, 2357 s in total, of which the original `grid` and `mixed` stages
take 424 s and 1364 s).

Table 4 (paired statistics) is now produced by `stats_clustered.py`
(`results/revision/paired_stats_clustered.csv`, seed-clustered CIs and the
seed-level exact Wilcoxon test). The frozen `results/paired_stats_recall.csv`
and `figures/fig_paired_stats.png` came from the untracked
`regen_public_figures.py` (instance-level bootstrap) and are superseded.

| Stage | Command | Outputs | Full run | Quick run |
|---|---|---|---|---|
| [envreport] C9 | `python environment_check.py --report` | `environment_report.txt` | 3.5 s | 1 s |
| [stats] C2, C3 | `python stats_clustered.py` | `master_table_corrected.csv`, `master_table_mixed_corrected.csv`, `paired_stats_clustered.csv` (Table 4), `rho_clustered.csv` | 205 s | 37 s |
| | `python confirm_metric_fix.py` | `confirm_metric_fix.csv` | 445 s | (in stats) |
| [survival] C1 | `python typology_survival.py` | `typology_survival.csv` | 1.2 s | 1 s |
| [oracle] C1 | `python oracle_block_score.py` | `oracle_block_score.csv`, `oracle_block_score_summary.csv` | 0.8 s | 1 s |
| [prepablate] C1, C10 | `python ablate_preprocessing.py` | `ablation_preprocessing.csv`, `ablation_preprocessing_summary.csv` | 4099 s + 2467 s (see note) | 84 s |
| [exacttypo] C1, C2 | `python exact_optimum_recall.py --typology T --p P --ties` for (long_cycle, 0), (long_cycle, 2), (mixing_pool, 0), (mixing_pool, 2), (scatter_gather, 0); then `python exact_optimum_typology_summary.py` | `exact_optimum_recall_<T>_p<P>{,_paired,_surrogate}.csv`, `exact_optimum_typology_{long,summary,pooled}.csv` | 929 s | 24 s |
| [cost] C4 | `python benchmark_mixed_rerun.py` | `benchmark_mixed_sa_rerun.csv` | 1286 s | 35 s |
| | `python benchmark_mixed_rerun.py --p 0 --methods greedy local_search sa topk_degree flowscope --out results/revision/benchmark_mixed_p0.csv` | `benchmark_mixed_p0.csv` | 1220 s | (not in quick) |
| | `python cost_model.py --sa-rerun --p0` | `cost_instances.csv`, `cost_frontier.csv`, `cost_sensitivity.csv`, `figures/revision/fig_cost_{frontier,sensitivity}{,_frozen,_p0}.{pdf,png}` | 9.1 s | (in cost) |
| [revfigs] C7, C8, C3, C10 | `python revision_figures.py` | `figures/revision/fig2_typology`, `fig2_typology_p0_p2`, `fig3_paired_stats`, `fig4_scaling`, `fig5_sampler_diagnostics`, `fig_amlsim_generalization`, `fig_leak_rev` (Fig. 7), `fig_mixed_rev` (Fig. 8), `fig_amlsim_windows_rev` (Fig. 11), `fig_alpha_rev` (Fig. 12), `fig_k_rev` (Fig. 13) (each `.pdf` + `.png`), `revision_figures_data.csv` | 12 s | 7 s |
| [fig1] C7, C8 | `python fig1_pipeline.py --nseeds 5` | `figures/revision/fig1_v2.{pdf,png}` (legacy pipeline), `results/revision/fig1_v2_rounds.csv` (per-round statistics, SA seeds 0 to 4; seed 0 is drawn) | 48 s | 2 s |
| | `python fig1_pipeline.py --pipeline frozen --nseeds 5` | `figures/revision/fig1_v3.{pdf,png}` (paper Fig. 1), `results/revision/fig1_v3_rounds.csv` | 50 s | 2 s |
| [supp] C7, C8 | `python supp_figures.py --nseeds 20` | `figures/revision/figS1_inclusion.{pdf,png}`, `figS2_elite_sets.{pdf,png}` (Online Resource 1, seed 100 drawn), `results/revision/supp_elite_sets.csv`, `supp_inclusion.csv` (test seeds 100 to 119) | ~220 s (est., 11 s per seed) | 3 s |
| [cost] C8 | `python cost_model.py --sa-rerun --figure-only fig_cost_sensitivity` | redraws `figures/revision/fig_cost_sensitivity` (Fig. 10) only, writes no CSV, checks the map against `cost_sensitivity.csv` (not a stage; the full `cost` stage draws it too) | 7 s | |

Notes.

- `ablate_preprocessing.py` was run in two steps: the full grid (8 p x epsilon
  conditions, 20 test seeds, milp on HiGHS, 4099 s), then the milp rows again
  on CBC (`--methods milp --update`, 2467 s; CLAUDE.md F14). Its default
  `--milp-backend` is now `cbc`, so a single `python ablate_preprocessing.py`
  gives the committed table; that single command has not been timed.
- p = 0 and epsilon = 0 rows (ablation, exact study, `benchmark_mixed_p0.csv`)
  are explicit ablations of the frozen preprocessing.
- `revision_figures.py` reads only CSVs (no solves): `results/scaling_results.csv`
  (Fig. 4), `results/sampler_benchmark_summary.csv` (Fig. 5),
  `results/topology_breakdown.csv` and
  `results/revision/ablation_preprocessing_summary.csv` (Fig. 2),
  `results/revision/paired_stats_clustered.csv` (Fig. 3),
  `ibm_results/ibm_results.csv` and `ibm_candidate_recall.csv` (AMLSim figure),
  `results/epsilon_sweep.csv` (Fig. 7), `results/benchmark_mixed.csv` (Fig. 8),
  `results/ibm_results_multiwindow.csv` (Fig. 11), `results/alpha_sweep.csv`
  (Fig. 12; the alpha = N marker is recomputed by building the 20 sweep
  instances, no solve) and `results/k_sweep.csv` (Fig. 13).
- Fig. 1 (`fig1_pipeline.py`) is not a CSV redraw: it reruns the SA
  deflation (k = 8, 4 rounds, 300 reads x 2500 sweeps, SA seed 0) on the saved
  `data/` toy. The submitted `figures/fig1_pipeline.png` had no driver, ran SA
  on the global-max-normalized G' (not on W~), and its round statistics do not
  reproduce in the current environment. `fig1_v2` reruns that legacy
  pipeline; `fig1_v3` (the paper's Fig. 1 in the revision) uses the frozen
  preprocessing (robust normalization, epsilon = 0.05, W~ of Eq. (3) with
  p = 2), a layout by planted typology, and draws the top 10% of W~ pairs.
  Round statistics vary with the SA seed (see the CSVs).
- Online Resource 1 Figs. S1-S2 (`supp_figures.py`) rerun the solve of
  `regen_confidence_sa.py` (grid cell amount ratio 2, density 0.10, one
  legitimate dense community, test seed 100; SA 400 reads x 2500 sweeps,
  elite = distinct feasible sets in the lowest-energy 10%) and redraw the
  submitted `figures/fig_confidence_sa.png` / `fig_diversity_sa.png` in the
  revision style. Seed 100 gives the same 41 elite sets and energies as the
  frozen figures. `results/confidence_sa.txt` (51 elites, recall 0.367) comes
  from `run_confidence.py`, a different SA configuration, and is not the
  source of those figures.
- Display names and method colours come from `labels.py` (reviewer C8):
  methods FlowScope, Top-$k$ degree, Greedy, Local search, MILP, SA;
  typologies from `topology_breakdown.TYPOLOGY_LABELS` (mixing pool,
  scatter-gather chain, smurf fan, long cycle, legitimate dense community)
  plus honest background; AMLSim methods density pipeline (SA), Top-$k$
  degree, FlowScope deflation; AMLSim typologies AMLSim cycle, AMLSim fan-in.
  `revision_figures.py` and `cost_model.py` import them. CSV keys and columns
  are unchanged (the `method` key in `ibm_results*.csv` stays
  "density pipeline (QUBO)", the Top-$k$ degree control stays
  "weighted-degree (control)").

Smoke commands (the quick stage runs these):

```
python environment_check.py --report
python stats_clustered.py --smoke --nseeds 2
python confirm_metric_fix.py --smoke
python typology_survival.py --smoke
python oracle_block_score.py --smoke
python ablate_preprocessing.py --smoke
python exact_optimum_recall.py --typology long_cycle --p 0 --ties --smoke   # x 5 configs
python exact_optimum_typology_summary.py --smoke
python benchmark_mixed_rerun.py --smoke
python cost_model.py --smoke
python revision_figures.py --smoke
python fig1_pipeline.py --smoke
python supp_figures.py --smoke
```

## Known gaps (tracked for the journal release)

`figures/fig_epsilon_leak.png` has no standalone regeneration script and
ships as a frozen artifact only; its revision redraw is
`figures/revision/fig_leak_rev` (`revision_figures.fig_leak`, section 12). The
pipeline schematics `fig1_pipeline.png` /
`fig2_methods.png` are produced by the plotting functions in `figures.py` but
lack a driver script. `figures/fig_paired_stats.png` is superseded by
`figures/revision/fig3_paired_stats` (section 12).
