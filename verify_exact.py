"""Step 1 gate: the optimality certificate must be sound before anything else.

On 20 instances at N=18 (k=5, C(18,5)=8568), `exact.certify` must return
agree=True and proved=True on every one.

  agree=False  -> brute force and the MILP disagree. The MILP formulation is
                  wrong and EVERY downstream optimality gap in the paper is void.
  proved=False -> the backend cannot certify. Usually this means highspy is not
                  installed and the run fell back to CBC, which reports no MIP
                  gap. Install it: pip install highspy

The gate also re-checks the defect this replaces: `baselines.milp_densest_k`'s
wall-clock heuristic. For each instance we record whether the old code would have
credited optimality and whether that credit was in fact correct.

Finally, `assert_dominance` is exercised both positively (nothing beats a true
optimum) and negatively (a fabricated better solution must raise).

Usage
-----
    python verify_exact.py                 # 20 instances, N=18
    python verify_exact.py --N 20 --n 10   # smaller, faster
    python verify_exact.py --backend cbc   # demonstrate the honest refusal

Exit code 0 only if the gate passes.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from exact import certify, assert_dominance, brute_force_densest_k, induced
from small_instances import small_instance, ring_size
from seeds import TEST_SEEDS


def _legacy_would_prove(W, k, time_limit=60.0):
    """Run the OLD baselines.milp_densest_k and report whether its wall-clock
    heuristic credits optimality. Purely diagnostic."""
    from baselines import milp_densest_k
    S, obj, info = milp_densest_k(W, k, time_limit)
    return bool(info["proved_optimal"]), induced(W, S)


def run_gate(N: int = 18, n_instances: int = 20, time_limit: float = 60.0,
             gap_tol: float = 0.0, backend: str = "auto",
             objective: str = "anomaly", check_legacy: bool = True) -> pd.DataFrame:
    seeds = list(TEST_SEEDS)[:n_instances]
    if len(seeds) < n_instances:            # TEST_SEEDS is 20 long; extend if asked
        seeds += list(range(120, 120 + n_instances - len(seeds)))
    rows = []
    for i, seed in enumerate(seeds):
        inst = small_instance(N, seed)
        W = inst.objective(objective)
        k = ring_size(N)
        c = certify(W, k, time_limit=time_limit, gap_tol=gap_tol, backend=backend)

        row = {"seed": seed, "N": c["n"], "k": c["k"], "n_combos": c["n_combos"],
               "bf_obj": c["bf_obj"], "milp_obj": c["milp_obj"],
               "abs_diff": abs(c["bf_obj"] - c["milp_obj"]),
               "same_set": c["bf_S"] == c["milp_S"],
               "backend": c["backend"], "mip_gap": c["mip_gap"],
               "agree": c["agree"], "proved": c["proved"],
               "bf_wall_s": c["bf_wall_s"], "milp_wall_s": c["milp_wall_s"]}

        if check_legacy:
            legacy_proved, legacy_obj = _legacy_would_prove(W, k, time_limit)
            row["legacy_claims_optimal"] = legacy_proved
            row["legacy_obj"] = legacy_obj
            row["legacy_credit_correct"] = bool(
                legacy_proved and abs(legacy_obj - c["bf_obj"]) <= 1e-6)

        # dominance: nothing may beat the certified optimum
        milp_like = {"objective": c["milp_obj"], "optimal": c["proved"]}
        others = {"bf": {"objective": c["bf_obj"], "feasible": True}}
        try:
            assert_dominance(milp_like, others)
            row["dominance_ok"] = True
        except AssertionError as e:
            row["dominance_ok"] = False
            row["dominance_err"] = str(e)

        rows.append(row)
        print(f"  [{i+1:>2}/{len(seeds)}] seed={seed} "
              f"bf={c['bf_obj']:.6f} milp={c['milp_obj']:.6f} "
              f"agree={c['agree']} proved={c['proved']} "
              f"gap={c['mip_gap']}", flush=True)
    return pd.DataFrame(rows)


def _negative_control():
    """assert_dominance MUST raise when a feasible solver beats a proved optimum."""
    rng = np.random.default_rng(0)
    A = rng.random((10, 10)); W = np.triu(A, 1); W = W + W.T
    S, obj = brute_force_densest_k(W, 4)
    milp_like = {"objective": obj, "optimal": True}
    fake = {"cheater": {"objective": obj + 1.0, "feasible": True}}
    try:
        assert_dominance(milp_like, fake)
    except AssertionError:
        return True
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=18)
    ap.add_argument("--n", type=int, default=20, dest="n_instances")
    ap.add_argument("--time-limit", type=float, default=60.0, dest="time_limit")
    ap.add_argument("--gap-tol", type=float, default=0.0, dest="gap_tol")
    ap.add_argument("--backend", default="auto", choices=("auto", "highs", "cbc"))
    ap.add_argument("--no-legacy", action="store_true",
                    help="skip the baselines.milp_densest_k diagnostic")
    ap.add_argument("--out", default="results/exact_certificate_gate.csv")
    args = ap.parse_args()

    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    print(f"Step 1 gate: {args.n_instances} instances at N={args.N}, "
          f"backend={args.backend}, gap_tol={args.gap_tol}")
    t0 = time.perf_counter()
    df = run_gate(N=args.N, n_instances=args.n_instances,
                  time_limit=args.time_limit, gap_tol=args.gap_tol,
                  backend=args.backend, check_legacy=not args.no_legacy)
    df.to_csv(args.out, index=False)

    neg = _negative_control()
    n_agree = int(df["agree"].sum())
    n_proved = int(df["proved"].sum())
    n_same = int(df["same_set"].sum())
    n_dom = int(df["dominance_ok"].sum())
    total = len(df)

    print("\n== summary ==")
    print(f"  agree (brute force == MILP)   {n_agree}/{total}")
    print(f"  proved (mip_gap <= gap_tol)   {n_proved}/{total}")
    print(f"  identical argmax set          {n_same}/{total}")
    print(f"  dominance holds               {n_dom}/{total}")
    print(f"  assert_dominance raises on a fabricated better solution: {neg}")
    print(f"  max |bf_obj - milp_obj|       {df['abs_diff'].max():.3e}")
    print(f"  backend                       {sorted(df['backend'].unique())}")

    if "legacy_claims_optimal" in df:
        lc = int(df["legacy_claims_optimal"].sum())
        lk = int(df["legacy_credit_correct"].sum())
        print(f"\n  legacy baselines.milp_densest_k claimed optimality "
              f"{lc}/{total} times")
        print(f"  of those, the claim was actually correct {lk}/{total} times")
        print("  (at N=18 the legacy heuristic happens to be right; it is not at "
              "N=100, which is the defect. It is right for the wrong reason.)")

    ok = (n_agree == total and n_proved == total and n_dom == total and neg)
    print(f"\nwrote {args.out}  ({time.perf_counter()-t0:.0f}s)")
    if ok:
        print("GATE PASSED. Proceed to Step 2.")
        sys.exit(0)
    print("GATE FAILED. Do NOT proceed to Step 2.")
    if n_proved < total:
        print("  -> if backend is 'cbc', no gap is reportable and nothing can be "
              "proved. Install highspy and rerun.")
    if n_agree < total:
        print("  -> brute force and MILP disagree: the formulation is wrong. "
              "Every optimality gap in the paper is void until this is fixed.")
    sys.exit(1)