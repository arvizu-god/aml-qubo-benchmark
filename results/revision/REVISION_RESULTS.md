# Revision results (IJDSA major revision)

Every number the revised manuscript cites from the code, grouped by reviewer
comment (C1 to C11). Each entry gives the file, column, filter and value.
Branch `revision-ijdsa`, audited at commit 0c84193 (P7 audit, 2026-11-28).

Conventions.

- Typologies are named with `topology_breakdown.TYPOLOGY_LABELS`: mixing pool,
  scatter-gather chain, smurf fan, long cycle, legitimate dense community.
  CSV keys are unchanged (`mixing_pool`, `scatter_gather`, `smurf_fan`,
  `long_cycle`, `legit_community`); they appear below only inside filter
  expressions. "honest background" means every account outside the planted
  groups. `OVERALL` rows are the four illicit typologies pooled.
- Reported numbers use the test seeds 100 to 119 (`seeds.TEST_SEEDS`), except
  the small-N exact study (10 test seeds, 100 to 109).
- "95% CI" is a seed-clustered percentile bootstrap: resample the seeds with
  replacement, keep every cell of each sampled seed, 10,000 draws, rng seed 0
  (C3). The seed is the inferential unit.
- Frozen preprocessing (robust normalization, epsilon = 0.05, directionality
  reweighting Eq. (3) with p = 2, agg = max) unless the row says p = 0 or
  epsilon = 0; those rows are explicit ablations.
- `milp` rows on the typology instance (ablation, Fig. 2) are CBC incumbents
  after a 15 s time limit; none is a proved optimum (see C2).
- Paths are relative to the repository root. `rv/` stands for `results/revision/`.

---

## Audit (P7)

| Check | Result |
|---|---|
| 1. Fresh clone of `revision-ijdsa` (0c84193), `python reproduce_all.py --quick` | PASS: 24 of 25 stages ok, `ibm` skipped (AMLSim CSVs are git-ignored, so absent in a clone; expected), 0 failures, 2303 s, exit 0 (run in a sandbox copy of the clone, `--keep-going`; log `logs/p7_reproduce_all_quick_clone.log`, not tracked) |
| 2. `git diff --stat c011086..revision-ijdsa -- results figures` | PASS: 62 files, all added (status A), all under `results/revision/` or `figures/revision/`; no frozen file modified or deleted |
| 3. No ORBIT rows or labels in `results/revision/`, `figures/revision/` | PASS: no "orbit" (any case) in any column name or string value of the 34 CSVs, in the txt/yml files, or as raw bytes in the PDFs/PNGs; the plotted series in `figures/revision/revision_figures_data.csv` contain no ORBIT entry; `revision_figures.py` drops `orbit` from `results/scaling_results.csv` (EXCLUDE) |
| 4. Recompute audited numbers from the CSVs (fresh numpy/pandas, no repo imports) | PASS: 258 of 258 comparisons agree (point estimates exactly; bootstrap bounds also agree exactly with an independent implementation using the same draw convention) |

Item 4 covered: corrected SA precision (grid, mixed) and the frozen-file
precision != recall row counts; recall per method; the sa - milp,
local_search - flowscope and sa - topk_degree seed-clustered CIs (grid,
mixed); long-cycle and mixing-pool recall with CIs for every method at
p = 0 and p = 2 (epsilon 0.05), plus the means for all typologies; the
frozen `results/topology_breakdown.csv` against the ablation p = 2 rows
(25/25 means exact); the random reference; Table 7 m and l (frozen, SA rerun,
p = 0); the lower convex hull; both crossovers and the p = 0 crossover with
seed-clustered CIs; the count of proved MILP optima (grid, mixed, ablation,
scaling, exact study).

Statements in `CLAUDE.md` that the audit found out of date (no stored CSV
value disagrees):

- epsilon 0 vs 0.05: CLAUDE.md (P3) says "max 0.065, milp". That was the HiGHS
  milp. With the committed CBC milp rows the maximum is 0.058 (milp,
  legitimate dense community, p = 0); 0 of 120 cells differ by more than the CI
  width, as before.
- F2 retained shares (cycle 5%, scatter-gather 31%, ...) come from a 10-seed
  probe. `rv/typology_survival.csv` reproduces them on seeds 100 to 109
  (0.048, 0.306, ...); the 20-seed values in C1 below are the ones to cite.
- Two numbers in CLAUDE.md F14 have no committed CSV and cannot be cited from
  a file: HiGHS 15 s incumbents at 0.53 of the local_search objective (the
  HiGHS milp rows were replaced by the CBC rerun), and CBC at p = 0 reaching
  0.807 of local_search (scratch check).

---

## C1. Objective vs preprocessing

### C1.1 Decision rule outcome

Rule (fixed before the ablation, user reading of 2026-11-09): a density method
recovers the long cycle only if the lower bound of its 95% CI exceeds the
random level k/N = 0.40.

File `rv/ablation_preprocessing_summary.csv`, filter `p == 0, epsilon == 0.05,
typology == "long_cycle"`, columns `recall_mean, recall_lo, recall_hi`:

| method | long cycle recall at p = 0 [95% CI] | CI lower bound > 0.40 |
|---|---|---|
| greedy | 0.395 [0.315, 0.470] | no |
| local_search | 0.420 [0.345, 0.490] | no |
| milp (CBC 15 s) | 0.460 [0.390, 0.530] | no |
| sa | 0.395 [0.325, 0.470] | no |

Density methods recovering the long cycle: 0 of 4. Oracle (C1.3): the true
long-cycle block wins 0/20 at p = 0. The rule's first branch holds: the
long-cycle blind spot is attributed to the objective.

Not covered by the rule but measured: the mixing pool is recovered at p = 0
(greedy 0.958, local_search 0.950, topk_degree 0.950; 0.458, 0.467, 0.283 at
p = 2), and the legitimate dense community is then flagged too (0.942 to
0.992 at p = 0 vs 0.292 to 0.542 at p = 2). Tables in C1.4.

### C1.2 Signal survival through the pipeline

File `rv/typology_survival.csv`, 20 seeds. Nonzero pairs: column
`n_pairs_nonzero`, filter `stage in {"S1","S2"}` (robust normalization,
epsilon 0 and 0.05). Mean pair weight: column `mean_pair_w`, filter
`stage == "S3", p in {0, 2}`. Retained share p = 2 / p = 0 is the ratio of the
seed means of `mean_pair_w`. Contrast: column `contrast` (group mean pair
weight / honest-background mean pair weight), `stage == "S3"`. Mean
directionality: column `mean_d`, `stage == "S3"`. All values are means over
the 20 seeds.

| group | nonzero pairs S1 (eps 0) | nonzero pairs S2 (eps 0.05) | mean pair w, p=0 | mean pair w, p=2 | retained p=2/p=0 | contrast p=0 | contrast p=2 | mean d_i |
|---|---|---|---|---|---|---|---|---|
| mixing pool | 15.00 | 15.00 | 0.9998 | 0.0355 | 0.0355 | 1.966 | 0.793 | 0.118 |
| scatter-gather chain | 77.75 | 77.75 | 0.7911 | 0.2232 | 0.2821 | 1.556 | 4.992 | 0.313 |
| smurf fan | 53.40 | 53.40 | 0.6912 | 0.0979 | 0.1417 | 1.358 | 2.182 | 0.229 |
| long cycle | 44.10 | 44.10 | 0.6896 | 0.0389 | 0.0564 | 1.355 | 0.860 | 0.154 |
| legitimate dense community | 15.00 | 15.00 | 1.0000 | 0.0317 | 0.0317 | 1.967 | 0.705 | 0.111 |
| honest background | 1310.05 | 1310.05 | 0.5097 | 0.0463 | 0.0909 | 1.000 | 1.000 | 0.192 |

Pruning at epsilon = 0.05 removes no pair inside any planted group (S1 = S2 on
every group).

### C1.3 Oracle block score

File `rv/oracle_block_score_summary.csv` (per seed: `rv/oracle_block_score.csv`).
Columns `ratio_mean, ratio_lo, ratio_hi` (obj_true / obj_found, obj_found =
best set of the same size from local search, 10 restarts), `true_wins_share`
(shown as count of 20), `overlap_mean`, `legit_in_found_mean`. Filter
`block, p`.

| true block | p | ratio obj_true/obj_found [95% CI] | true block wins | overlap | legit accounts in found set |
|---|---|---|---|---|---|
| mixing pool | 0 | 0.9998 [0.9995, 1.0000] | 18/20 | 0.550 | 2.70 |
| mixing pool | 2 | 0.0969 [0.0707, 0.1251] | 0/20 | 0.000 | 0.00 |
| scatter-gather chain | 0 | 0.9213 [0.9045, 0.9372] | 0/20 | 0.158 | 5.40 |
| scatter-gather chain | 2 | 0.8680 [0.8324, 0.9014] | 0/20 | 0.708 | 0.15 |
| smurf fan | 0 | 0.7825 [0.7660, 0.7988] | 0/20 | 0.077 | 5.05 |
| smurf fan | 2 | 0.3564 [0.3088, 0.4029] | 0/20 | 0.095 | 0.10 |
| long cycle | 0 | 0.7678 [0.7515, 0.7828] | 0/20 | 0.040 | 4.50 |
| long cycle | 2 | 0.1367 [0.1119, 0.1651] | 0/20 | 0.005 | 0.00 |
| legitimate dense community | 0 | 1.0000 [1.0000, 1.0000] | 20/20 | 0.450 | 2.70 |
| legitimate dense community | 2 | 0.0883 [0.0688, 0.1100] | 0/20 | 0.000 | 0.00 |

At p = 0 the mixing pool and the legitimate dense community tie (all 15 pairs
at the robust clip 1.0), hence overlap about 0.5 for each.

### C1.4 Preprocessing ablation (per-typology recall)

File `rv/ablation_preprocessing_summary.csv` (long: `rv/ablation_preprocessing.csv`).
Columns `recall_mean [recall_lo, recall_hi]`; filter `epsilon == 0.05`, `p`,
`method`, `typology`. N = 100, k = 40, 20 seeds. flowscope reads the raw
directed graph G (`input_graph == "G (raw)"`) and is identical at every p and
epsilon; every other method reads W~. `size_ok_share` = 1.0 on every row.

p = 0 (no directionality reweighting; ablation):

| method | mixing pool | scatter-gather chain | smurf fan | long cycle | legitimate dense community | all four illicit typologies |
|---|---|---|---|---|---|---|
| topk_degree | 0.950 [0.908, 0.983] | 0.746 [0.688, 0.800] | 0.441 [0.391, 0.491] | 0.475 [0.405, 0.535] | 0.942 [0.908, 0.975] | 0.625 [0.606, 0.644] |
| greedy | 0.958 [0.883, 1.000] | 0.692 [0.596, 0.785] | 0.464 [0.377, 0.550] | 0.395 [0.315, 0.470] | 0.967 [0.908, 1.000] | 0.595 [0.566, 0.624] |
| local_search | 0.950 [0.908, 0.983] | 0.742 [0.669, 0.812] | 0.400 [0.345, 0.455] | 0.420 [0.345, 0.490] | 0.992 [0.975, 1.000] | 0.599 [0.581, 0.616] |
| milp (CBC 15 s) | 0.442 [0.342, 0.542] | 0.396 [0.331, 0.454] | 0.395 [0.345, 0.445] | 0.460 [0.390, 0.530] | 0.425 [0.333, 0.508] | 0.419 [0.390, 0.448] |
| sa | 0.658 [0.583, 0.725] | 0.523 [0.462, 0.588] | 0.441 [0.386, 0.495] | 0.395 [0.325, 0.470] | 0.658 [0.567, 0.750] | 0.489 [0.459, 0.520] |
| flowscope | 0.950 [0.900, 0.992] | 0.788 [0.731, 0.842] | 0.441 [0.400, 0.482] | 0.650 [0.570, 0.725] | 0.950 [0.908, 0.983] | 0.682 [0.659, 0.706] |
| random | 0.399 [0.397, 0.401] | 0.400 [0.397, 0.402] | 0.400 [0.398, 0.402] | 0.402 [0.401, 0.404] | 0.400 [0.397, 0.402] | 0.400 [0.399, 0.401] |

p = 2 (frozen setting):

| method | mixing pool | scatter-gather chain | smurf fan | long cycle | legitimate dense community | all four illicit typologies |
|---|---|---|---|---|---|---|
| topk_degree | 0.283 [0.200, 0.375] | 0.654 [0.619, 0.688] | 0.500 [0.427, 0.573] | 0.315 [0.265, 0.370] | 0.292 [0.208, 0.383] | 0.471 [0.441, 0.501] |
| greedy | 0.458 [0.358, 0.558] | 0.877 [0.838, 0.912] | 0.518 [0.441, 0.595] | 0.280 [0.240, 0.320] | 0.508 [0.425, 0.600] | 0.566 [0.539, 0.594] |
| local_search | 0.467 [0.358, 0.575] | 0.862 [0.823, 0.896] | 0.500 [0.427, 0.577] | 0.290 [0.250, 0.330] | 0.542 [0.450, 0.633] | 0.560 [0.532, 0.589] |
| milp (CBC 15 s) | 0.442 [0.350, 0.533] | 0.738 [0.692, 0.781] | 0.445 [0.377, 0.514] | 0.320 [0.275, 0.365] | 0.350 [0.258, 0.433] | 0.509 [0.487, 0.531] |
| sa | 0.375 [0.292, 0.458] | 0.681 [0.646, 0.719] | 0.477 [0.405, 0.550] | 0.345 [0.270, 0.420] | 0.442 [0.367, 0.517] | 0.495 [0.464, 0.526] |
| flowscope | 0.950 [0.900, 0.992] | 0.788 [0.731, 0.842] | 0.441 [0.400, 0.482] | 0.650 [0.570, 0.725] | 0.950 [0.908, 0.983] | 0.682 [0.659, 0.706] |
| random | 0.399 [0.397, 0.401] | 0.400 [0.397, 0.402] | 0.400 [0.398, 0.402] | 0.402 [0.401, 0.404] | 0.400 [0.397, 0.402] | 0.400 [0.399, 0.401] |

The p = 2 means equal the frozen Table 2 file `results/topology_breakdown.csv`
(column `recall_mean`, 25/25 rows, all five methods incl. milp, exact). That
file reports `recall_std` as the population s.d. over seeds (ddof = 0).

Pruning: epsilon 0 vs 0.05, same file, 120 cells (p in {0, 0.5, 1, 2} x
topk_degree/greedy/local_search/milp/sa x the six typology rows): max
|difference| 0.058 (milp, legitimate dense community, p = 0); 0 cells differ
by more than the epsilon-0.05 CI width.

### C1.5 Small-N exact optimum by planted typology

Files `rv/exact_optimum_typology_summary.csv` (column `recall_mean`, filter
`typology, p, method, N`), `rv/exact_optimum_typology_pooled.csv`; per run
`rv/exact_optimum_recall_<typology>_p<p>.csv`. 10 test seeds per N. The
scatter-gather chain at p = 2 is the frozen `results/exact_optimum_recall.csv`
(also in the summary file). One planted block plus one decoy per instance;
the block uses the decoy's per-edge band (2, 20) at amount ratio 2.0.

Recall of the proved optimum (`exact`) and of the baselines:

| planted typology | p | method | N=16 | N=20 | N=24 | N=28 |
|---|---|---|---|---|---|---|
| long cycle | 0 | exact | 0.540 | 0.350 | 0.214 | 0.188 |
| long cycle | 0 | flowscope | 0.640 | 0.483 | 0.443 | 0.263 |
| long cycle | 0 | topk_degree | 0.560 | 0.517 | 0.314 | 0.250 |
| long cycle | 2 | exact | 0.240 | 0.250 | 0.229 | 0.225 |
| long cycle | 2 | flowscope | 0.640 | 0.483 | 0.443 | 0.263 |
| long cycle | 2 | topk_degree | 0.200 | 0.217 | 0.300 | 0.212 |
| mixing pool | 0 | exact | 1.000 | 1.000 | 1.000 | 1.000 |
| mixing pool | 0 | flowscope | 0.880 | 0.867 | 0.686 | 0.850 |
| mixing pool | 0 | topk_degree | 0.960 | 0.967 | 0.914 | 0.925 |
| mixing pool | 2 | exact | 0.360 | 0.350 | 0.400 | 0.400 |
| mixing pool | 2 | flowscope | 0.880 | 0.867 | 0.686 | 0.850 |
| mixing pool | 2 | topk_degree | 0.200 | 0.233 | 0.229 | 0.175 |
| scatter-gather chain | 0 | exact | 0.500 | 0.283 | 0.243 | 0.150 |
| scatter-gather chain | 0 | flowscope | 0.560 | 0.483 | 0.400 | 0.388 |
| scatter-gather chain | 0 | topk_degree | 0.500 | 0.517 | 0.371 | 0.312 |
| scatter-gather chain | 2 | exact | 0.480 | 0.433 | 0.457 | 0.613 |
| scatter-gather chain | 2 | flowscope | 0.560 | 0.483 | 0.400 | 0.388 |
| scatter-gather chain | 2 | topk_degree | 0.400 | 0.417 | 0.357 | 0.388 |
| (random k/N) |  |  | 0.312 | 0.300 | 0.292 | 0.286 |

Pooled paired difference over N (`rv/exact_optimum_typology_pooled.csv`,
columns `mean_diff, ci_lo, ci_hi, wilcoxon_p_seed`; 10 seeds, 40 pairs):

| planted typology | p | contrast | mean diff [95% CI] | exact Wilcoxon p (seed) |
|---|---|---|---|---|
| long cycle | 0 | exact - flowscope | -0.134 [-0.172, -0.096] | 0.0020 |
| long cycle | 0 | exact - topk_degree | -0.087 [-0.135, -0.040] | 0.0195 |
| long cycle | 2 | exact - flowscope | -0.221 [-0.260, -0.176] | 0.0020 |
| long cycle | 2 | exact - topk_degree | +0.004 [-0.070, +0.081] | 0.9219 |
| mixing pool | 0 | exact - flowscope | +0.179 [+0.126, +0.237] | 0.0020 |
| mixing pool | 0 | exact - topk_degree | +0.059 [+0.035, +0.084] | 0.0039 |
| mixing pool | 2 | exact - flowscope | -0.443 [-0.516, -0.363] | 0.0020 |
| mixing pool | 2 | exact - topk_degree | +0.168 [+0.141, +0.204] | 0.0020 |
| scatter-gather chain | 0 | exact - flowscope | -0.164 [-0.207, -0.112] | 0.0039 |
| scatter-gather chain | 0 | exact - topk_degree | -0.131 [-0.172, -0.093] | 0.0020 |
| scatter-gather chain | 2 | exact - flowscope | +0.038 [-0.038, +0.118] | 0.5566 |
| scatter-gather chain | 2 | exact - topk_degree | +0.105 [+0.066, +0.146] | 0.0039 |

(The `*_paired.csv` files next to each run keep the older instance-level
bootstrap; cite the seed-clustered values above.)

Certification and solver reach: see C2.3.

---

## C2. Feasibility, precision and optimality gaps

### C2.1 Corrected precision and F1

In every frozen grid and mixed row `feasible_rate == 1.0`, and k = |ring| by
construction, so every repeat returns |S| = k and per-repeat precision equals
per-repeat recall. The frozen SA precision/F1 came from the last repeat only
while recall was the mean over repeats (CLAUDE.md F4).

Files `rv/master_table_corrected.csv` (grid, 36 cells x 20 seeds = 720) and
`rv/master_table_mixed_corrected.csv` (mixed, 8 cells x 20 seeds = 160).
Columns as headed; filter `method`.

Grid:

| method | recall [95% CI] | precision (corrected) | F1 (corrected) | precision (frozen file) | rows prec != rec (frozen) | objective | gap to best known | share sets best known | median wall s | n |
|---|---|---|---|---|---|---|---|---|---|---|
| topk_degree | 0.4085 [0.3960, 0.4214] | 0.4085 | 0.4085 | 0.4085 | 0 | 56.709 | 0.0681 | 0.0000 | 3.8e-05 | 720 |
| greedy | 0.5291 [0.5167, 0.5422] | 0.5291 | 0.5291 | 0.5291 | 0 | 61.099 | 0.0024 | 0.4028 | 0.00011 | 720 |
| local_search | 0.5274 [0.5156, 0.5400] | 0.5274 | 0.5274 | 0.5274 | 0 | 61.246 | 0.0000 | 1.0000 | 0.002 | 720 |
| milp | 0.4222 [0.4111, 0.4332] | 0.4222 | 0.4222 | 0.4222 | 0 | 48.862 | 0.2095 | 0.0083 | 15 | 720 |
| sa | 0.4179 [0.4097, 0.4262] | 0.4179 | 0.4179 | 0.4194 | 645 | 51.871 | 0.1502 | 0.0000 | 1.5 | 720 |
| flowscope | 0.6274 [0.6161, 0.6371] | 0.6274 | 0.6274 | 0.6274 | 0 | 35.778 | 0.4421 | 0.0000 | 0.0004 | 720 |

Mixed family:

| method | recall [95% CI] | precision (corrected) | F1 (corrected) | precision (frozen file) | rows prec != rec (frozen) | objective | gap to best known | share sets best known | median wall s | n |
|---|---|---|---|---|---|---|---|---|---|---|
| topk_degree | 0.4306 [0.4169, 0.4451] | 0.4306 | 0.4306 | 0.4306 | 0 | 163.862 | 0.0385 | 0.0000 | 5.7e-05 | 160 |
| greedy | 0.5120 [0.4992, 0.5244] | 0.5120 | 0.5120 | 0.5120 | 0 | 170.484 | 0.0003 | 0.5437 | 0.00019 | 160 |
| local_search | 0.5110 [0.4986, 0.5232] | 0.5110 | 0.5110 | 0.5110 | 0 | 170.528 | 0.0000 | 1.0000 | 0.0045 | 160 |
| milp | 0.4534 [0.4431, 0.4631] | 0.4534 | 0.4534 | 0.4534 | 0 | 156.384 | 0.0898 | 0.0000 | 16 | 160 |
| sa | 0.4498 [0.4414, 0.4584] | 0.4498 | 0.4498 | 0.4487 | 145 | 153.666 | 0.1052 | 0.0000 | 2.1 | 160 |
| flowscope | 0.6022 [0.5906, 0.6132] | 0.6022 | 0.6022 | 0.6022 | 0 | 107.019 | 0.4131 | 0.0000 | 0.00082 | 160 |

"rows prec != rec" is column `n_prec_ne_rec_frozen_tol` (tolerance 1e-9;
with exact float comparison, `n_prec_ne_rec_frozen_exact`: 674 grid, 149
mixed). Fixed-code evidence: `rv/confirm_metric_fix.csv` (cell r = 2,
d = 0.10, decoys = 1, 20 seeds) and `rv/benchmark_mixed_sa_rerun.csv` (160
rows) have `precision == recall` and `size_ok_rate == 1` on every SA row; the
rerun's mean SA recall is 0.4498, equal to the frozen value.

### C2.2 Optimality gaps and proved optima

- `opt_gap` / `gap_to_best_known` is relative to the best objective any method
  found on that instance, not to a proved optimum. local_search sets that
  best-known value on every instance (`share_sets_best_known` = 1.0, grid
  720/720, mixed 160/160), so its gap is 0 by construction.
- Grid (`results/benchmark_results.csv`, column `target_proved`, one value per
  instance): proved on 1 of 720 instances (amount_ratio 8, background_density
  0.05, n_decoys 0, seed 112). Mixed (`results/benchmark_mixed.csv`): 0 of 160.
  Column `note` reads "Optimal" on all 720 grid and 160 mixed milp rows: that
  is the CBC status string, not a proof.
- Typology ablation (`rv/ablation_preprocessing.csv`, `method == "milp"`,
  column `milp_proved`, CBC 15 s): 0 of 160 instances (8 conditions x 20
  seeds); `milp_proved_share` = 0.0 in every condition of the summary.
- Scaling (`results/scaling_results.csv`, `method == "milp"`, column
  `milp_proved`, 5 seeds per N): 5/5 proved at N = 20, 30, 50; 0/5 at
  N = 80, 120, 200, 300.
- Sampler benchmark reference (`results/sampler_benchmark.csv`, column
  `target_proved`, one per N x seed, 20 seeds): proved 20/20 at N = 20, 30,
  50; 1/20 at N = 80. Fig. 5's opt_gap panel is therefore relative to a proved
  optimum only at N <= 50.

### C2.3 Certified small-N exact arm

`rv/exact_optimum_typology_summary.csv` (columns `n_proved`, `reach_share` x
`n_instances`, `max_n_optima`) and the frozen `results/exact_optimum_recall.csv`
(scatter-gather chain, p = 2). Exact optimum = HiGHS MILP with a proved gap,
cross-checked by brute-force enumeration (`agree`). Every optimum is unique
(`max_n_optima` = 1, `--ties` census; not run for the frozen p = 2 file).

| planted typology | p | proved (and agree with brute force) | local_search reaches optimum | sa reaches optimum | greedy reaches optimum |
|---|---|---|---|---|---|
| long cycle | 0 | 40/40 | 40/40 | 5/40 | 30/40 |
| long cycle | 2 | 40/40 | 40/40 | 14/40 | 23/40 |
| mixing pool | 0 | 40/40 | 40/40 | 4/40 | 40/40 |
| mixing pool | 2 | 40/40 | 39/40 | 10/40 | 22/40 |
| scatter-gather chain | 0 | 40/40 | 40/40 | 1/40 | 22/40 |
| scatter-gather chain | 2 (frozen) | 40/40 | 39/40 | 9/40 | 13/40 |

Revision runs: 200/200 instances proved and agreeing with brute force.

---

## C3. Statistics respecting the repeated structure

File `rv/paired_stats_clustered.csv` (Table 4; produced by
`stats_clustered.py`). Paired recall differences per instance; filter
`family, contrast`. Columns: `mean_diff [ci_lo, ci_hi]` (seed-clustered),
`median_diff`, `frac_pos`, `frac_neg`, `frac_zero`, `d_z` (instance level),
`wilcoxon_p_seed` (primary: exact signed-rank test on the 20 per-seed mean
differences), `wilcoxon_p_instance` (secondary: instance level, normal
approximation; treats dependent instances as independent).

| family | contrast | mean diff [95% CI] | median | frac > 0 | frac < 0 | frac = 0 | d_z | exact Wilcoxon p (20 seed means) | instance-level Wilcoxon p | instances | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grid | sa - topk_degree | +0.0094 [+0.0010, +0.0176] | +0.0111 | 0.540 | 0.390 | 0.069 | 0.143 | 0.071 | 1e-05 | 720 | 20 |
| grid | sa - milp | -0.0042 [-0.0123, +0.0040] | -0.0222 | 0.393 | 0.574 | 0.033 | -0.039 | 0.35 | 0.0021 | 720 | 20 |
| grid | sa - greedy | -0.1112 [-0.1192, -0.1033] | -0.1111 | 0.039 | 0.943 | 0.018 | -1.700 | 1.9e-06 | 5.4e-114 | 720 | 20 |
| grid | sa - local_search | -0.1094 [-0.1170, -0.1021] | -0.1111 | 0.037 | 0.950 | 0.013 | -1.714 | 1.9e-06 | 8.6e-114 | 720 | 20 |
| grid | sa - flowscope | -0.2094 [-0.2205, -0.1973] | -0.2111 | 0.014 | 0.981 | 0.006 | -2.318 | 1.9e-06 | 2.3e-118 | 720 | 20 |
| grid | local_search - flowscope | -0.1000 [-0.1137, -0.0857] | -0.1000 | 0.110 | 0.804 | 0.086 | -1.023 | 1.9e-06 | 4.4e-84 | 720 | 20 |
| grid | greedy - flowscope | -0.0982 [-0.1130, -0.0831] | -0.1000 | 0.122 | 0.799 | 0.079 | -1.005 | 1.9e-06 | 9.6e-84 | 720 | 20 |
| grid | milp - flowscope | -0.2052 [-0.2186, -0.1911] | -0.2000 | 0.040 | 0.921 | 0.039 | -1.496 | 1.9e-06 | 1.9e-111 | 720 | 20 |
| mixed | sa - topk_degree | +0.0192 [+0.0106, +0.0274] | +0.0182 | 0.675 | 0.300 | 0.025 | 0.454 | 0.00025 | 7.9e-08 | 160 | 20 |
| mixed | sa - milp | -0.0036 [-0.0127, +0.0059] | +0.0000 | 0.469 | 0.487 | 0.044 | -0.068 | 0.42 | 0.55 | 160 | 20 |
| mixed | sa - greedy | -0.0622 [-0.0698, -0.0549] | -0.0606 | 0.094 | 0.881 | 0.025 | -1.301 | 1.9e-06 | 5.2e-24 | 160 | 20 |
| mixed | sa - local_search | -0.0612 [-0.0685, -0.0542] | -0.0606 | 0.094 | 0.887 | 0.019 | -1.330 | 1.9e-06 | 1.4e-24 | 160 | 20 |
| mixed | sa - flowscope | -0.1523 [-0.1658, -0.1391] | -0.1576 | 0.019 | 0.981 | 0.000 | -2.137 | 1.9e-06 | 6.8e-28 | 160 | 20 |
| mixed | local_search - flowscope | -0.0911 [-0.1086, -0.0742] | -0.0909 | 0.106 | 0.844 | 0.050 | -1.134 | 1.9e-06 | 4e-22 | 160 | 20 |
| mixed | greedy - flowscope | -0.0901 [-0.1077, -0.0733] | -0.0909 | 0.113 | 0.838 | 0.050 | -1.119 | 1.9e-06 | 6.2e-22 | 160 | 20 |
| mixed | milp - flowscope | -0.1487 [-0.1630, -0.1356] | -0.1455 | 0.031 | 0.956 | 0.013 | -1.854 | 1.9e-06 | 4e-27 | 160 | 20 |

1.9e-06 = 2 / 2^20, the smallest attainable two-sided exact p with 20 seeds.
Sign, median and rank statistics use differences rounded to 12 decimals, so
float noise from SA repeat means counts as zero (count in column
`n_float_noise_zeros`; unrounded share negative in `frac_neg_unrounded`).

Within-instance Spearman correlation between objective and recall across
methods: `rv/rho_clustered.csv`, filter `objective_col == "objective",
corr == "spearman", aggregator == "mean_of_rho_nan_dropped"`, columns
`mean_rho [seed_ci_lo, seed_ci_hi]`, `frac_neg`.

| family | method set | methods | mean rho [95% CI] | frac rho < 0 | instances | NaN rho |
|---|---|---|---|---|---|---|
| grid | all6 | 6 | +0.0879 [+0.0537, +0.1236] | 0.396 | 720 | 0 |
| grid | density4 | 4 | +0.7389 [+0.7024, +0.7726] | 0.057 | 720 | 1 |
| grid | no_flowscope | 5 | +0.6959 [+0.6643, +0.7264] | 0.053 | 720 | 0 |
| mixed | all6 | 6 | -0.0358 [-0.0984, +0.0288] | 0.600 | 160 | 0 |
| mixed | density4 | 4 | +0.6741 [+0.5961, +0.7506] | 0.082 | 160 | 1 |
| mixed | no_flowscope | 5 | +0.5793 [+0.5015, +0.6539] | 0.081 | 160 | 0 |

density4 = greedy, local_search, milp, sa. The frozen
`results/objective_recall_corr_summary.csv` value +0.055 was computed from an
older grid (CLAUDE.md F13); +0.088 is the value from the current grid.

---

## C4. Cost model and sensitivity

Definition (`cost_model.py`). Per instance and method on the mixed family
(k = 55 = number of illicit accounts): hits = recall x k, m = k - hits
(missed illicit accounts), l = `decoy_caught` (selected accounts from
legitimate dense communities), b = k - hits - l (selected honest-background
accounts; b >= 0 asserted). Cost C = c_M m + c_B b + c_L l. The paper's model
is c_B = 0; r = c_M / c_L.

File `rv/cost_frontier.csv`, `row_type == "method"`, columns `m [m_lo, m_hi]`,
`l`, `b`, `recall`, `on_hull`, `hull_share` (share of the 10,000
seed-bootstrap draws in which the method is on the hull); `row_type == "crossover"`, columns
`r [r_lo, r_hi]` (seed-clustered, 10,000 draws) and `r_lo_instance,
r_hi_instance` (instance-level paired bootstrap that treats the 160 instances
as independent, kept for documentation; the submitted paper's intervals).
Filter `input`.

### Table 7, frozen file (`input == "frozen"`, `results/benchmark_mixed.csv`)

| method | recall | m (missed) | l (legit dense flagged) | b (background flagged) | on hull | hull share |
|---|---|---|---|---|---|---|
| flowscope | 0.602 [0.591, 0.613] | 21.88 [21.27, 22.52] | 12.60 [12.22, 12.93] | 9.28 [8.54, 9.98] | True | 1.0000 |
| greedy | 0.512 [0.499, 0.524] | 26.84 [26.16, 27.54] | 6.83 [6.22, 7.44] | 20.01 [19.18, 20.82] | True | 0.9675 |
| local_search | 0.511 [0.499, 0.523] | 26.89 [26.23, 27.57] | 6.89 [6.31, 7.49] | 20.01 [19.18, 20.81] | False | 0.0389 |
| milp | 0.453 [0.443, 0.463] | 30.06 [29.53, 30.63] | 5.24 [4.90, 5.57] | 24.82 [24.16, 25.54] | False | 0.2469 |
| sa | 0.450 [0.441, 0.458] | 30.26 [29.79, 30.72] | 5.09 [4.76, 5.42] | 25.17 [24.61, 25.68] | False | 0.1610 |
| topk_degree | 0.431 [0.417, 0.445] | 31.32 [30.52, 32.07] | 4.36 [3.87, 4.89] | 26.96 [26.06, 27.81] | True | 0.9987 |

| hull pair | crossover r = c_M/c_L | seed-clustered 95% CI | instance-level 95% CI | c_L/c_M at crossover |
|---|---|---|---|---|
| flowscope / greedy | 1.165 | [0.908, 1.531] | [0.977, 1.410] | 0.858 |
| greedy / topk_degree | 0.550 | [0.453, 0.668] | [0.458, 0.657] | 1.820 |

### SA rerun with per-repeat decoy counts (`input == "rerun"`)

SA rows replaced by `rv/benchmark_mixed_sa_rerun.csv` (reads 200, sweeps 1200,
repeats 3: the settings that reproduce the frozen SA recall 160/160). Only the
SA row changes: l 5.09 -> 5.00 [4.81, 5.20], b 25.17 -> 25.26; hull and
crossovers unchanged (1.165 [0.908, 1.531]; 0.550 [0.453, 0.668]). Hull
shares: greedy 0.9674, local_search 0.0387, milp 0.1871, sa 0.3083,
topk_degree 0.9976.

### p = 0 mixed family (`input == "p0"`, `rv/benchmark_mixed_p0.csv`; ablation)

| method | recall | m (missed) | l (legit dense flagged) | b (background flagged) | on hull | hull share |
|---|---|---|---|---|---|---|
| flowscope | 0.602 [0.591, 0.613] | 21.88 [21.27, 22.52] | 12.60 [12.22, 12.93] | 9.28 [8.54, 9.98] | True | 1.0000 |
| greedy | 0.533 [0.519, 0.548] | 25.68 [24.88, 26.44] | 12.74 [12.09, 13.33] | 12.94 [12.03, 13.81] | False | 0.0000 |
| local_search | 0.536 [0.523, 0.550] | 25.51 [24.74, 26.23] | 12.21 [11.51, 12.86] | 13.30 [12.46, 14.11] | False | 0.0000 |
| sa | 0.420 [0.414, 0.426] | 31.90 [31.55, 32.24] | 7.34 [7.14, 7.53] | 24.56 [24.22, 24.89] | True | 1.0000 |
| topk_degree | 0.547 [0.535, 0.561] | 24.90 [24.13, 25.58] | 11.77 [11.11, 12.40] | 13.13 [12.21, 14.04] | False | 0.0156 |

Crossover flowscope / sa: r = 0.525, seed-clustered CI [0.478, 0.578]
(instance-level [0.479, 0.576]); c_L/c_M = 1.903. milp is not run at p = 0
(CLAUDE.md F14).

### Sensitivity over false-positive cost definitions

File `rv/cost_sensitivity.csv`: grid c_B in [0, 3] x c_L in [0, 3], step 0.02
(22,801 cells), c_M = 1; columns `winner` (cost-minimizing method on the
means), `win_share` (share of 1,000 seed-bootstrap draws it wins),
`runner_up`, `rel_gap`. Filter `input`.

- Frozen (and rerun, identical map): flowscope wins 19,631 cells, greedy
  2,512, topk_degree 658. At c_B = 0: flowscope for c_L < 0.86, greedy from
  c_L = 0.86, topk_degree from c_L = 1.82 (the crossovers above). At
  c_B = 0.5: greedy from c_L = 1.80; at c_B = 1.0: greedy from c_L = 2.72; no
  method other than flowscope wins anywhere with c_B > 1.14.
- Uniform false-positive cost c_L = c_B: flowscope wins on all 151 diagonal
  cells (the ranking then follows recall).
- p = 0: flowscope wins 22,245 cells, sa 556 (only at c_B <= 0.36; at
  c_B = 0 from c_L = 1.92).

---

## C5. FlowScope proxy, deflation, seed-and-expand

Writing only; values as defined in the code (defaults unless noted).

- FlowScope proxy (`baselines.flowscope_topk(G, k, imbalance_penalty=1.0)`):
  reads the raw directed graph G with per-node in/out weight annotations
  (`to_network`); middle score m(v) = f(v) - 1.0 x imbalance(v), with
  f = min(in, out), imbalance = |in - out|; seeds with the best middles, adds
  each middle's strongest in-neighbour and out-neighbour, until k accounts.
  On the synthetic grid it reads G, not G' or W~ (CLAUDE.md F9).
- FlowScope deflation (AMLSim only; `ibm_experiment.flowscope_deflation`):
  repeated `flowscope_topk(H, k_block=8)` with the selected accounts removed
  from H, until the alert budget is reached, max_rounds = 80 or a 120 s time
  budget.
- Seed-and-expand (`candidates.seed_and_expand`, AMLSim only): expansion stops
  when the set's mean pairwise W~ weight falls below density_floor_frac = 0.35
  of its maximum, or at expand_size; min_seed_degree_frac = 0.05,
  jaccard_dedup = 0.6, peel = True. AMLSim run (REPRODUCE.md section 10):
  `--t-start 45 --t-window 10 --backend sa --max-candidates 40 --reads 120
  --sweeps 700 --seed 100`, expand_size 28 (default), k-core 2 (default).
- AMLSim matched-budget results (`ibm_results/ibm_results.csv`, budget 600
  accounts, frozen at 2f84067; the AMLSim CSVs are not redistributed):
  recall_all density pipeline (SA) 0.086, weighted-degree (control) 0.212,
  FlowScope deflation 0.086; precision 0.022, 0.053, 0.022. (CSV key of the
  first row: "density pipeline (QUBO)".)

---

## C6

No code output. The repository brief lists the comments that need code as
C1 to C5 and C7 to C10.

---

## C7. Figures 4 and 5

All in `figures/revision/` (PDF + PNG, 174 mm); plotted values in
`figures/revision/revision_figures_data.csv` (columns figure, panel, series,
x, y, y_lo, y_hi, n, note).

Fig. 4 (`fig4_scaling`). Panel (a) recall vs N, `results/scaling_results.csv`,
column `recall`, mean over 5 seeds, k = 13 at every N, ORBIT excluded; open
MILP markers where the time limit was hit on at least one seed:

| N | local_search | milp | sa | milp proved (of 5) |
|---|---|---|---|---|
| 20 | 1.000 | 1.000 | 1.000 | 5 |
| 30 | 0.985 | 0.985 | 0.969 | 5 |
| 50 | 0.985 | 0.985 | 0.862 | 5 |
| 80 | 0.985 | 0.892 | 0.646 | 0 |
| 120 | 0.892 | 0.446 | 0.477 | 0 |
| 200 | 0.908 | 0.108 | 0.369 | 0 |
| 300 | 0.862 | 0.000 | 0.277 | 0 |

Random reference k/N is drawn as a dotted line. Panel (b): wall clock by phase
(columns `t_aggregate`, `t_project`, `t_solve`), legend "aggregate
(build_network)", "project (G' + objective matrix)", "solve (sa)"; x label
"network size N", y labels "recall" (a) and "wall-clock (s)" (b).

Fig. 5 (`fig5_sampler_diagnostics`), from `results/sampler_benchmark_summary.csv`,
x label "subproblem size N" (N = 20, 30, 50, 80). Panels and y labels:
`opt_gap` "relative objective gap to reference"; `feasible_rate`
"feasible-sample rate (|S| = k)"; `wall_s` "median wall time (s)" (log axis);
`n_distinct_elite` "distinct elite feasible sets". Series: SA, SQA
(path-integral), rotor annealing, tabu search, steepest descent, random
sampler (keys `dwave_sa`, `dwave_sqa`, `dwave_rotor`, `dwave_tabu`,
`dwave_steepest`, `dwave_random`). The opt_gap reference is a proved optimum
on 20/20 seeds at N <= 50 and on 1/20 at N = 80 (C2.2).

Other revision figures: `fig2_typology` (Table 2 data, `results/topology_breakdown.csv`,
dashed random reference 0.40), `fig2_typology_p0_p2` (C1.4 tables),
`fig3_paired_stats` (C3 grid rows), `fig_cost_frontier{,_frozen,_p0}`,
`fig_cost_sensitivity{,_frozen,_p0}` (C4), `fig_amlsim_generalization` (C5).

---

## C8. One name per typology

`topology_breakdown.TYPOLOGY_LABELS`:

| CSV key | display name |
|---|---|
| `scatter_gather` | scatter-gather chain |
| `mixing_pool` | mixing pool |
| `smurf_fan` | smurf fan |
| `long_cycle` | long cycle |
| `legit_community` | legitimate dense community |

AMLSim display label "density pipeline (SA)" for the CSV key
"density pipeline (QUBO)" (`ibm_experiment.METHOD_LABELS`).

---

## C9. Hardware, versions, runtimes

Environment report (`rv/environment_report.txt`; exact package pins in
`rv/environment_aml-qubo_lock.yml`):

```
Environment report (environment_check.py --report)
generated: 2026-10-22T23:17:21

[hardware]
cpu_model:       AMD Ryzen 7 7800X3D 8-Core Processor
physical_cores:  8
logical_cores:   16
ram_total_gb:    63.2

[software]
os:              Windows 11 Core (build 10.0.26300)
python:          3.13.17 (CPython, C:\Users\Arturo Arvizu\.conda\envs\aml-qubo\python.exe)
user_site:       disabled

[packages]
numpy:           2.5.4
pandas:          3.1.0
networkx:        3.7
matplotlib:      3.11.2
dimod:           0.12.23
dwave-samplers:  1.8.0
pulp:            3.3.2
highspy:         1.15.1

[solvers]
cbc:             2.10.3 (bundled with pulp)
highs:           1.15.1
```

(Import paths in the file all point to the env's own `Lib\site-packages`.)
The frozen CSVs in `results/` were made in an older environment; the revision
reproduced their numbers where checked (P1 identity cell 15/15; ablation
p = 2 vs Table 2, 25/25; mixed SA recall 160/160; CBC milp Table 2 rows 5/5).

Revision runtimes (full runs, wall clock on this machine; REPRODUCE.md
section 12): stats_clustered 205 s, confirm_metric_fix 445 s,
typology_survival 1.2 s, oracle_block_score 0.8 s, ablate_preprocessing
4099 s + 2467 s (CBC milp rerun), exact study by typology 929 s, mixed SA
rerun 1286 s, mixed p = 0 rerun 1220 s, cost_model 9.1 s,
revision_figures 6.6 s. `reproduce_all.py --quick`: 2303 s for 24 stages in a fresh clone without
the AMLSim data (P7 audit, 2026-11-28; `grid` 418 s, `mixed` 1323 s).

---

## C10. Random reference

Expected recall of a uniformly random k-subset is k/N = 40/100 = 0.40 on the
typology instance. Estimated (`rv/ablation_preprocessing_summary.csv`,
`method == "random"`, 1,000 draws per seed, column `recall_mean`), identical
in all 8 p x epsilon conditions:

| typology | random recall [95% CI] |
|---|---|
| mixing pool | 0.399 [0.397, 0.401] |
| scatter-gather chain | 0.400 [0.397, 0.402] |
| smurf fan | 0.400 [0.398, 0.402] |
| long cycle | 0.402 [0.401, 0.404] |
| legitimate dense community | 0.400 [0.397, 0.402] |
| all four illicit typologies | 0.400 [0.399, 0.401] |

Range over all conditions and typologies: 0.3989 to 0.4021. Small-N exact
study: k/N = 0.312, 0.300, 0.292, 0.286 at N = 16, 20, 24, 28
(`rv/exact_optimum_typology_summary.csv`, column `random_kN`). Scaling:
k = 13, so k/N = 13/N.

---

## C11

No code output. The repository brief lists the comments that need code as
C1 to C5 and C7 to C10.
