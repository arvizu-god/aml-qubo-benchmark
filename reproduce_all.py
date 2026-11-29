"""One-command reproduction of every table and figure in the paper.

Referee response plan, Step 10. Runs the full experiment chain in dependency
order, using the exact frozen commands from the APS OS runbook:

    check      environment_check.py (imports, data, miniature solve)
    verify     verify_objective / verify_benchmark_grid / verify_exact
    grid       E1  36-cell x 20-seed classical benchmark grid
    mixed      E6  overlapping / multi-ring hard family + per-typology table
    alpha      alpha-sensitivity sweep (tuning-side calibration evidence)
    anomaly    E2.13 directionality exponent p + aggregator ablation (TUNING)
    epsilon    E2  preprocessing-leak epsilon sweep
    ksweep     E3  wrong-k robustness sweep
    scaling    E4  phase-separated scaling study
    sampler    E2.7 classical sampler-family benchmark (Ocean samplers)
    confidence SA inclusion-frequency confidence + diversity figures
    topology   per-typology recall breakdown
    exactopt   E2.10 certified exact-optimum recall (test + tuning pools)
    corr       E2.11 objective-recall correlation (frozen grid, no new solves)
    ibm        IBM / AMLSim generalization test (skipped if ibm/ data absent)
    pipeline   decomposition-validity + ranked-alert demo
    ablate     E2.12 decomposition ablation (flow/random/component/full arms)

Revision stages (IJDSA major revision; outputs in results/revision/ and
figures/revision/, never in the frozen results/ or figures/ files):

    envreport  C9  hardware + package versions (environment_check --report)
    stats      C2, C3  corrected master tables, seed-clustered paired statistics
               (Table 4), metric-fix confirmation
    survival   C1  per-typology weight survival through Eq. (3)
    oracle     C1  oracle score of each planted block vs the found set
    prepablate C1, C10  preprocessing ablation (p x epsilon) + random reference
    exacttypo  C1, C2  exact-optimum study by typology (+ summary tables)
    cost       C4  mixed-family reruns (sa at p = 2, five methods at p = 0),
               cost model, frontier, sensitivity
    revfigs    C7, C8, C3, C10  revision figures 2 to 5, AMLSim relabel, and the
               remaining figures with the labels.py names (preprocessing leak,
               mixed family, AMLSim windows, alpha, k sweep); CSVs only
    fig1       C7, C8  Fig. 1 pipeline illustration rerun in the current
               environment (SA deflation on the data/ toy): fig1_v2 on the
               legacy G' (global-max), fig1_v3 on the frozen W~ (paper Fig. 1)
    supp       C7, C8  Online Resource 1 Figs. S1-S2: SA elite ensemble on the
               grid instance (amount ratio 2, seed 100), revision style

Modes
-----
    python reproduce_all.py --quick    # smoke run, minutes: tiny seeds/reads.
                                       # Confirms every script executes end to
                                       # end. Numbers will NOT match the paper.
                                       # Runs in a scratch copy of the repo
                                       # (see Sandbox) so the frozen results/
                                       # and figures/ files are never touched.
    python reproduce_all.py --full     # paper-grade run, many hours (the E1
                                       # grid alone is ~30x the quick run; MILP
                                       # at N=100 dominates the wall clock).

Sandbox
-------
The quick variants of the original stages write to the frozen paths
(results/benchmark_results.csv, results/scaling_results.csv, ...). --quick
therefore copies the working tree (tracked and untracked-but-not-ignored files,
plus ibm/*.csv when present) to a scratch folder and runs there:

    python reproduce_all.py --quick                       # temp folder, kept
    python reproduce_all.py --quick --sandbox D:/scratch/rq
    python reproduce_all.py --quick --in-place            # old behaviour:
                                                          # overwrites frozen files
    python reproduce_all.py --full --sandbox D:/scratch/rf  # full run, copy

Stage selection
---------------
    python reproduce_all.py --full --only grid corr
    python reproduce_all.py --full --skip ibm sampler
    python reproduce_all.py --list

Requirements
------------
`pip install -r requirements.txt` (or `conda env create -f environment.yml`).
`highspy` is required for genuine MILP optimality certificates; without it
the CBC fallback runs but `proved_optimal` stays False everywhere.

The IBM stage needs the (non-redistributed) AMLSim CSVs in `ibm/`; see
`ibm/README.md`. The stage is skipped automatically when they are absent.

All outputs land in `results/` and `figures/` (plus `ibm_results/` for the
IBM stage, and results/revision/, figures/revision/ for the revision stages;
quick revision stages write to results/revision/smoke/). Scripts that
historically wrote to the repo root are relocated automatically after they
finish.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent
WORK = ROOT          # where stages run; a sandbox copy unless --in-place


# ---------------------------------------------------------------------------
# stage table: (name, description, full_cmds, quick_cmds, relocations)
# Each cmd is a list of argv tokens. Relocations move root-written artifacts
# into results/ or figures/ after the stage completes.
# ---------------------------------------------------------------------------
def _stages():
    grid_full = [[PY, "benchmark_run.py", "--full",
                  "--reads", "250", "--sweeps", "1500", "--repeats", "3"]]
    grid_quick = [[PY, "benchmark_run.py", "--nseeds", "2",
                   "--reads", "100", "--sweeps", "600", "--repeats", "1"]]

    mixed_full = [[PY, "benchmark_run.py", "--full",
                   "--instance-family", "mixed",
                   "--reads", "250", "--sweeps", "1500", "--repeats", "3"]]
    mixed_quick = [[PY, "benchmark_run.py", "--instance-family", "mixed",
                    "--nseeds", "2", "--reads", "100", "--sweeps", "600",
                    "--repeats", "1"]]

    alpha_full = [[PY, "sweep_alpha.py", "--nseeds", "20"]]
    alpha_quick = [[PY, "sweep_alpha.py", "--nseeds", "3",
                    "--reads", "100", "--sweeps", "500"]]

    anom_full = [[PY, "sweep_anomaly.py", "--cells", "3", "--nseeds", "8"]]
    anom_quick = [[PY, "sweep_anomaly.py", "--cells", "1", "--nseeds", "2",
                   "--p", "0", "2", "--modes", "dir_min",
                   "--reads", "100", "--sweeps", "500", "--repeats", "1"]]

    ablate_full = [[PY, "ablate_decomposition.py", "--nseeds", "20"]]
    ablate_quick = [[PY, "ablate_decomposition.py", "--nseeds", "2",
                     "--reads", "100", "--sweeps", "500"]]

    eps_full = [[PY, "sweep_epsilon.py", "--cells", "3", "--nseeds", "20",
                 "--eps", "0.0", "0.01", "0.02", "0.05", "0.1", "0.2"]]
    eps_quick = [[PY, "sweep_epsilon.py", "--cells", "1", "--nseeds", "2",
                  "--eps", "0.0", "0.05", "0.2",
                  "--reads", "100", "--sweeps", "500", "--repeats", "1"]]

    k_full = [[PY, "sweep_k.py", "--cells", "3", "--nseeds", "20",
               "--k-mult", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0"]]
    k_quick = [[PY, "sweep_k.py", "--cells", "1", "--nseeds", "2",
                "--k-mult", "0.5", "1.0", "2.0",
                "--reads", "100", "--sweeps", "500", "--repeats", "1"]]

    scal_full = [[PY, "scaling.py", "--phases",
                  "--Ns", "20", "30", "50", "80", "120", "200", "300",
                  "--nseeds", "5", "--repeats", "3", "--sweeps", "2500"]]
    scal_quick = [[PY, "scaling.py", "--phases", "--Ns", "20", "30",
                   "--nseeds", "2", "--repeats", "1", "--sweeps", "500"]]

    samp_full = [[PY, "sampler_benchmark.py", "--full",
                  "--Ns", "20", "30", "50", "80",
                  "--nseeds", "20", "--reads", "400", "--sweeps", "2500"]]
    samp_quick = [[PY, "sampler_benchmark.py", "--Ns", "20",
                   "--nseeds", "2", "--reads", "100", "--sweeps", "500"]]
    samp_move = {"sampler_benchmark.csv": "results/",
                 "sampler_benchmark_summary.csv": "results/",
                 "fig_sampler_scaling.png": "figures/",
                 "fig_sampler_quality.png": "figures/"}

    conf_full = [[PY, "regen_confidence_sa.py",
                  "--reads", "400", "--sweeps", "2500"]]
    conf_quick = [[PY, "regen_confidence_sa.py",
                   "--reads", "100", "--sweeps", "500"]]
    conf_move = {"fig_confidence_sa.png": "figures/",
                 "fig_diversity_sa.png": "figures/"}

    # the frozen results/topology_breakdown.csv has 20 test seeds
    topo_full = [[PY, "topology_breakdown.py", "--nseeds", "20",
                  "--milp-backend", "cbc"]]
    topo_quick = [[PY, "topology_breakdown.py", "--nseeds", "2"]]
    topo_move = {"topology_breakdown.csv": "results/",
                 "fig_topology_breakdown.png": "figures/"}

    exact_full = [
        [PY, "exact_optimum_recall.py"],
        [PY, "exact_optimum_recall.py", "--seed-pool", "tuning"],
    ]
    exact_quick = [[PY, "exact_optimum_recall.py", "--Ns", "16",
                    "--nseeds", "2", "--reads", "100", "--sweeps", "500",
                    "--boot", "500"]]

    corr_cmds = [[PY, "objective_recall_corr.py"]]

    ibm_full = [[PY, "ibm_experiment.py", "--data-dir", "ibm",
                 "--out-dir", "ibm_results",
                 "--t-start", "45", "--t-window", "10", "--backend", "sa",
                 "--max-candidates", "40", "--reads", "120",
                 "--sweeps", "700", "--seed", "100"]]
    ibm_quick = [[PY, "ibm_experiment.py", "--data-dir", "ibm",
                  "--out-dir", "ibm_results",
                  "--t-start", "45", "--t-window", "10", "--backend", "sa",
                  "--max-candidates", "10", "--reads", "50",
                  "--sweeps", "300", "--seed", "100"]]

    pipe_full = [
        [PY, "run_pipeline_demo.py", "validity", "--nseeds", "20"],
        [PY, "run_pipeline_demo.py", "alerts", "sa",
         "--seed", "100", "--reads", "400", "--sweeps", "2500"],
    ]
    pipe_quick = [[PY, "run_pipeline_demo.py", "validity", "--nseeds", "2"]]

    verify_full = [
        [PY, "verify_objective.py"],
        [PY, "verify_benchmark_grid.py"],
        [PY, "verify_exact.py", "--N", "18", "--n", "20"],
    ]
    verify_quick = [
        [PY, "verify_objective.py"],
        [PY, "verify_benchmark_grid.py"],
        [PY, "verify_exact.py", "--N", "14", "--n", "5", "--time-limit", "20"],
    ]

    # ---- revision stages (results/revision/, figures/revision/) -------------
    env_cmds = [[PY, "environment_check.py", "--report"]]

    stats_full = [[PY, "stats_clustered.py"],
                  [PY, "confirm_metric_fix.py"]]
    stats_quick = [[PY, "stats_clustered.py", "--smoke", "--nseeds", "2"],
                   [PY, "confirm_metric_fix.py", "--smoke"]]

    surv_full = [[PY, "typology_survival.py"]]
    surv_quick = [[PY, "typology_survival.py", "--smoke"]]

    oracle_full = [[PY, "oracle_block_score.py"]]
    oracle_quick = [[PY, "oracle_block_score.py", "--smoke"]]

    # milp rows use CBC (ablate_preprocessing default, F14)
    pabl_full = [[PY, "ablate_preprocessing.py"]]
    pabl_quick = [[PY, "ablate_preprocessing.py", "--smoke"]]

    exact_configs = [("long_cycle", "0"), ("long_cycle", "2"),
                     ("mixing_pool", "0"), ("mixing_pool", "2"),
                     ("scatter_gather", "0")]
    etypo_full = [[PY, "exact_optimum_recall.py", "--typology", t, "--p", p,
                   "--ties"] for t, p in exact_configs] \
        + [[PY, "exact_optimum_typology_summary.py"]]
    etypo_quick = [[PY, "exact_optimum_recall.py", "--typology", t, "--p", p,
                    "--ties", "--smoke"] for t, p in exact_configs] \
        + [[PY, "exact_optimum_typology_summary.py", "--smoke"]]

    cost_full = [
        [PY, "benchmark_mixed_rerun.py"],
        [PY, "benchmark_mixed_rerun.py", "--p", "0", "--methods", "greedy",
         "local_search", "sa", "topk_degree", "flowscope",
         "--out", "results/revision/benchmark_mixed_p0.csv"],
        [PY, "cost_model.py", "--sa-rerun", "--p0"],
    ]
    cost_quick = [[PY, "benchmark_mixed_rerun.py", "--smoke"],
                  # 2 seeds: the quick `mixed` stage leaves a 2-seed
                  # results/benchmark_mixed.csv in the sandbox
                  [PY, "cost_model.py", "--smoke", "--nseeds", "2"]]

    # revision_figures.py also draws fig_leak_rev, fig_mixed_rev,
    # fig_amlsim_windows_rev, fig_alpha_rev and fig_k_rev (paper Figs. 7, 8, 11,
    # 12, 13) from the frozen sweep CSVs; the cost stage draws Fig. 10.
    rfig_full = [[PY, "revision_figures.py"]]
    rfig_quick = [[PY, "revision_figures.py", "--smoke"]]
    # Fig. 1 v2: reruns the SA deflation on the data/ toy (not a CSV redraw)
    fig1_full = [[PY, "fig1_pipeline.py", "--nseeds", "5"],
                 [PY, "fig1_pipeline.py", "--pipeline", "frozen", "--nseeds", "5"]]
    fig1_quick = [[PY, "fig1_pipeline.py", "--smoke"],
                  [PY, "fig1_pipeline.py", "--pipeline", "frozen", "--smoke"]]
    # Online Resource 1 Figs. S1-S2: one SA solve per seed (not a CSV redraw)
    supp_full = [[PY, "supp_figures.py", "--nseeds", "20"]]
    supp_quick = [[PY, "supp_figures.py", "--smoke"]]

    return [
        ("check",      "environment smoke test",
         [[PY, "environment_check.py"]], [[PY, "environment_check.py"]], {}),
        ("verify",     "objective / grid / exact-certificate batteries",
         verify_full, verify_quick, {}),
        ("grid",       "E1 classical benchmark grid (the long one)",
         grid_full, grid_quick, {}),
        ("mixed",      "E6 mixed hard family + per-typology table",
         mixed_full, mixed_quick, {}),
        ("alpha",      "alpha-sensitivity sweep",
         alpha_full, alpha_quick, {}),
        ("anomaly",    "E2.13 directionality p + aggregator ablation (TUNING)",
         anom_full, anom_quick, {}),
        ("epsilon",    "E2 preprocessing-leak epsilon sweep",
         eps_full, eps_quick, {}),
        ("ksweep",     "E3 wrong-k robustness sweep",
         k_full, k_quick, {}),
        ("scaling",    "E4 phase-separated scaling",
         scal_full, scal_quick, {}),
        ("sampler",    "E2.7 classical sampler-family benchmark",
         samp_full, samp_quick, samp_move),
        ("confidence", "SA confidence / diversity figures",
         conf_full, conf_quick, conf_move),
        ("topology",   "per-typology recall breakdown",
         topo_full, topo_quick, topo_move),
        ("exactopt",   "E2.10 certified exact-optimum recall",
         exact_full, exact_quick, {}),
        ("corr",       "E2.11 objective-recall correlation (no new solves)",
         corr_cmds, corr_cmds, {}),
        ("ibm",        "IBM / AMLSim generalization (needs ibm/ data)",
         ibm_full, ibm_quick, {}),
        ("pipeline",   "decomposition validity + ranked-alert demo",
         pipe_full, pipe_quick, {}),
        ("ablate",     "E2.12 decomposition ablation (flow/random/component/full)",
         ablate_full, ablate_quick, {}),
        # ---- revision stages ----
        ("envreport",  "C9 environment report (hardware, versions)",
         env_cmds, env_cmds, {}),
        ("stats",      "C2/C3 corrected tables, seed-clustered stats (Table 4)",
         stats_full, stats_quick, {}),
        ("survival",   "C1 per-typology weight survival through Eq. (3)",
         surv_full, surv_quick, {}),
        ("oracle",     "C1 oracle block score",
         oracle_full, oracle_quick, {}),
        ("prepablate", "C1/C10 preprocessing ablation + random reference",
         pabl_full, pabl_quick, {}),
        ("exacttypo",  "C1/C2 exact-optimum study by typology",
         etypo_full, etypo_quick, {}),
        ("cost",       "C4 mixed reruns + cost model",
         cost_full, cost_quick, {}),
        ("revfigs",    "C7/C8 revision figures 2-5, 7, 8, 11-13 + AMLSim relabel",
         rfig_full, rfig_quick, {}),
        ("fig1",       "C7/C8 Fig. 1 pipeline illustration, current environment",
         fig1_full, fig1_quick, {}),
        ("supp",       "C7/C8 Online Resource 1 Figs. S1-S2 (SA elite ensemble)",
         supp_full, supp_quick, {}),
    ]


# ---------------------------------------------------------------------------
def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=WORK, check=True)


def _make_sandbox(dest: Path) -> Path:
    """Copy the working tree (git-tracked + untracked-but-not-ignored files, as
    they are on disk) and ibm/*.csv (git-ignored AMLSim data, if present) to
    `dest`. Results and figures come along, so stages that read frozen CSVs
    still find them; everything written lands in the copy."""
    ls = subprocess.run(["git", "ls-files", "--cached", "--others",
                         "--exclude-standard"], cwd=ROOT, check=True,
                        capture_output=True, text=True).stdout.splitlines()
    files = [f for f in ls if (ROOT / f).is_file()]
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT / "ibm").glob("*.csv")]
    dest.mkdir(parents=True, exist_ok=True)
    for f in dict.fromkeys(files):
        d = dest / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, d)
    print(f"sandbox: copied {len(files)} files to {dest}")
    return dest


def _relocate(moves: dict[str, str]) -> None:
    for src, dstdir in moves.items():
        s = WORK / src
        if s.exists():
            d = WORK / dstdir
            d.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d / s.name))
            print(f"  moved {src} -> {dstdir}{s.name}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Reproduce every table and figure in the paper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Modes")[0])
    mode = ap.add_mutually_exclusive_group(required=False)
    mode.add_argument("--quick", action="store_true",
                      help="smoke run: every stage at tiny parameters "
                           "(numbers will not match the paper)")
    mode.add_argument("--full", action="store_true",
                      help="paper-grade run with the frozen parameters "
                           "(many hours)")
    ap.add_argument("--only", nargs="+", metavar="STAGE",
                    help="run only these stages")
    ap.add_argument("--skip", nargs="+", metavar="STAGE", default=[],
                    help="skip these stages")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue past a failing stage")
    ap.add_argument("--list", action="store_true",
                    help="list stages and exit")
    ap.add_argument("--sandbox", metavar="DIR", default=None,
                    help="run in a copy of the working tree at DIR (default "
                         "for --quick: a new temp folder)")
    ap.add_argument("--in-place", dest="in_place", action="store_true",
                    help="--quick only: run in the repo itself (overwrites the "
                         "frozen results/ and figures/ files)")
    args = ap.parse_args()

    stages = _stages()
    names = [s[0] for s in stages]

    if args.list:
        for name, desc, *_ in stages:
            print(f"{name:<11} {desc}")
        sys.exit(0)

    if not (args.quick or args.full):
        ap.error("choose a mode: --quick (smoke test) or --full (paper-grade)")

    for sel in (args.only or []) + list(args.skip):
        if sel not in names:
            ap.error(f"unknown stage '{sel}'; valid: {', '.join(names)}")

    selected = [s for s in stages
                if (not args.only or s[0] in args.only)
                and s[0] not in args.skip]

    if args.in_place and args.sandbox:
        ap.error("--in-place and --sandbox exclude each other")
    if args.sandbox or (args.quick and not args.in_place):
        dest = Path(args.sandbox) if args.sandbox else \
            Path(tempfile.mkdtemp(prefix="reproduce_quick_"))
        if dest.resolve() == ROOT:
            ap.error("--sandbox must not be the repository itself")
        WORK = _make_sandbox(dest.resolve())

    print(f"mode: {'quick' if args.quick else 'full'}   workdir: {WORK}\n"
          f"stages: {', '.join(s[0] for s in selected)}")

    failures: list[str] = []
    timings: list[tuple[str, float, str]] = []
    t_all = time.perf_counter()
    for name, desc, full_cmds, quick_cmds, moves in selected:
        if name == "ibm" and not (WORK / "ibm" / "transactions.csv").exists():
            print(f"\n== {name}: SKIPPED (ibm/transactions.csv absent; the "
                  "AMLSim data are not redistributed -- see ibm/README.md)")
            timings.append((name, 0.0, "skipped"))
            continue
        print(f"\n{'=' * 74}\n== {name}: {desc}\n{'=' * 74}")
        t0 = time.perf_counter()
        try:
            for cmd in (quick_cmds if args.quick else full_cmds):
                _run(cmd)
            _relocate(moves)
            print(f"== {name}: done ({time.perf_counter() - t0:.0f}s)")
            timings.append((name, time.perf_counter() - t0, "ok"))
        except subprocess.CalledProcessError as e:
            print(f"== {name}: FAILED (exit {e.returncode})")
            failures.append(name)
            timings.append((name, time.perf_counter() - t0, "FAILED"))
            if not args.keep_going:
                sys.exit(f"\nstopped at failing stage '{name}'. "
                         "Re-run with --keep-going to continue past failures.")

    dt = time.perf_counter() - t_all
    print("\nstage timings:")
    for name, sec, status in timings:
        print(f"  {name:<11} {sec:8.0f} s  {status}")
    if failures:
        sys.exit(f"\ncompleted with failures: {', '.join(failures)}  "
                 f"({dt:.0f}s)")
    print(f"\nall selected stages completed ({dt:.0f}s). "
          f"Outputs under {WORK}: results/, figures/"
          + (", ibm_results/" if (WORK / 'ibm_results').exists() else ""))