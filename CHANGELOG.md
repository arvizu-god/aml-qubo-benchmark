# Changelog

## v1.2.0 (2026-11-29), DOI 10.5281/zenodo.24667164: revised manuscript

Code and results behind the revised manuscript "Objective Mismatch Limits
Densest-Subgraph Detection of Money-Laundering Typologies". The v1.0.0 result
files of v1.1.0 in `results/` and `figures/` are unchanged; every new output is in
`results/revision/` and `figures/revision/`. `results/revision/REVISION_RESULTS.md`
gives, for every number added in the revision, the file, column, filter and value.
`REPRODUCE.md` section 12 lists the new stages of `reproduce_all.py`.

Corrections

- `benchmark_run.run_method`: for stochastic methods (SA, several repeats)
  recall was the mean over repeats while precision, F1 and the count of selected
  legitimate-community accounts came from the last repeat. Every metric is now
  computed per repeat and averaged. Recall values are unchanged; SA precision
  and F1 now equal SA recall. Default behaviour of every other method is
  unchanged (`confirm_metric_fix.py`).
- `stats_clustered.py`: seed-clustered bootstrap intervals (the 20 test seeds
  resampled, 10,000 draws) and exact Wilcoxon signed-rank tests on per-seed
  means, replacing instance-level statistics.

New analyses

- Separation of the density term from the preprocessing on the per-typology
  instance: `typology_survival.py` (weight inside each planted block through
  normalization, pruning and reweighting), `ablate_preprocessing.py` (p in
  {0, 0.5, 1, 2} x epsilon in {0, 0.05}, with a random reference),
  `oracle_block_score.py` (true block against the best set of the same size).
- Certified exact optimum by planted typology on small networks:
  `small_instances.small_instance(typology=...)`, `exact_optimum_recall.py
  --typology --p --ties`, `exact_optimum_typology_summary.py`.
- Candidate-stage ablation on two grid cells: `ablate_decomposition.py`.
- Review-cost model with three error classes and a sensitivity map:
  `benchmark_mixed_rerun.py`, `cost_model.py`.
- Hardware and software report: `environment_check.py --report`
  (`results/revision/environment_report.txt`,
  `results/revision/environment_aml-qubo_lock.yml`).

Figures

- All figures redrawn with one name per method and typology (`labels.py`):
  `revision_figures.py`, `fig1_pipeline.py`, `supp_figures.py`.

## v1.1.0 (2026-07-13), DOI 10.5281/zenodo.21332538

Decomposition ablation, anomaly p-sweep and multi-window IBM AMLSim
experiment; frozen result files and public figures refreshed. These are the
result files of the submitted manuscript. (After this tag, commit c011086 only
removed a local plotting script from the public tree.)

## v1.0.0 (2026-07-11), DOI 10.5281/zenodo.21312889

First public replication package.
