"""Self-check battery for the decomposition + end-to-end pipeline.

Asserts decomposition validity (union recall == 1.0 for every illicit typology) and
that the pipeline produces well-formed ranked alerts; reports downstream solver recall
without asserting it.

Usage:
    python verify_pipeline.py            # classical only
    python verify_pipeline.py --orbit    # include ORBIT checks

Functions
---------
check(name, cond, detail) -> None : assert one named condition.
skip(name, detail) -> None : record a skipped check.
main(use_orbit) -> None : run the battery.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

def skip(name, detail=""):
    print(f"[SKIP] {name}" + (f"  -- {detail}" if detail else ""))

# ---- imports ---------------------------------------------------------------
from benchmark import Cell, make_instance
from data_generator import hard_benchmark, generate
import candidates as cand
from candidates import (weighted_degree, expand_from_seed, seed_and_expand,
                        coverage, decomposition_validity, candidate_recall,
                        validity_over_seeds, Candidate)
import pipeline as pl
from pipeline import (prepare, estimate_k, resolve_k, solve_candidate,
                      infer_roles, block_flows, suspicious_transactions,
                      top_suspicious_pairs, guess_typology, evidence_bundle,
                      run_pipeline, alerts_to_frame, pipeline_recall, Alert)


def main(use_orbit: bool):
    check("imports resolve", True)

    # ===================== CANDIDATE GENERATION ===========================

    cell = Cell(2.0, 0.10, 1)
    inst = make_instance(cell, seed=100)
    W = inst.objective("anomaly")
    N = W.shape[0]

    # 1. weighted_degree floors negatives, length N, nonnegative ----------------
    wd = weighted_degree(W)
    check("weighted_degree shape == N", wd.shape == (N,), f"{wd.shape}")
    check("weighted_degree nonnegative", bool((wd >= 0).all()), f"min={wd.min():.3g}")

    # 2. expand_from_seed: grows from seed, respects max_size, includes seed -----
    seed_node = int(np.argmax(wd))
    grown = expand_from_seed(W, seed_node, max_size=25)
    check("expand_from_seed includes its seed", seed_node in grown, f"seed={seed_node}")
    check("expand_from_seed respects max_size", len(grown) <= 25, f"|grown|={len(grown)}")
    check("expand_from_seed >= min_size", len(grown) >= 3, f"|grown|={len(grown)}")
    check("expand_from_seed returns unique nodes", len(set(grown)) == len(grown))

    # 3. density stop actually triggers below the cap (entangled W) --------------
    #    With a generous cap, the density floor should stop growth before max_size
    #    on at least one seed -- otherwise the floor is inert.
    big = expand_from_seed(W, seed_node, max_size=60, density_floor_frac=0.35)
    check("density floor bounds growth below a large cap", len(big) < 60,
          f"|grown|={len(big)} (<60 cap)")

    # 4. available mask removes nodes from consideration ------------------------
    mask = np.ones(N, bool); mask[seed_node] = False
    grown2 = expand_from_seed(W, int(np.argsort(wd)[-2]), max_size=25, available=mask)
    check("expand_from_seed honours `available` mask",
          seed_node not in grown2, f"excluded {seed_node}")

    # 5. seed_and_expand: peel produces multiple ORBIT-sized candidates ----------
    cands = seed_and_expand(W, expand_size=25, max_candidates=12, peel=True)
    check("seed_and_expand returns >= 2 candidates (peel carves blocks)",
          len(cands) >= 2, f"n={len(cands)}")
    check("every candidate is ORBIT-sized (<=25 here)",
          all(c.size <= 25 for c in cands),
          f"sizes={[c.size for c in cands]}")
    check("candidates carry original node ids",
          all(max(c.nodes) < N for c in cands))
    check("Candidate.submatrix is square and matches node count",
          all(c.submatrix(W)[1].shape == (c.size, c.size) for c in cands))

    # 6. peel reduces overlap vs no-peel -----------------------------------------
    cands_np = seed_and_expand(W, expand_size=25, max_candidates=6, peel=False)
    def mean_overlap(cs):
        sets = [set(c.nodes) for c in cs]
        if len(sets) < 2: return 0.0
        ov = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = sets[i] | sets[j]
                ov.append(len(sets[i] & sets[j]) / max(1, len(u)))
        return float(np.mean(ov))
    check("peel lowers inter-candidate overlap",
          mean_overlap(cands) <= mean_overlap(cands_np) + 1e-9,
          f"peel={mean_overlap(cands):.3f} vs no-peel={mean_overlap(cands_np):.3f}")

    # ===================== DECOMPOSITION VALIDITY =========================

    toy = generate(seed=100, params=hard_benchmark(amount_ratio=2.0,
                   background_density=0.10, n_decoys=1))
    # rebuild W from the SAME toy so pattern membership lines up with node ids
    prep = prepare(toy, objective="anomaly", p=2.0)
    cands_v = seed_and_expand(prep.W, expand_size=25, max_candidates=12, peel=True)

    illicit_patterns = {kind: accts for kind, accts in toy.accounts_by_pattern.items()
                        if kind != "legit_community"}

    cov = coverage(cands_v, illicit_patterns.get("scatter_gather", []))
    check("coverage returns best/union/best_idx keys",
          {"best_candidate", "union", "best_idx"} <= set(cov.keys()))
    check("coverage union >= best-single (union dominates)",
          cov["union"] >= cov["best_candidate"] - 1e-9,
          f"union={cov['union']:.2f} best={cov['best_candidate']:.2f}")

    valdf = decomposition_validity(cands_v, toy.accounts_by_pattern, illicit_only=True)
    check("decomposition_validity returns a per-typology DataFrame",
          isinstance(valdf, pd.DataFrame) and len(valdf) >= 1,
          f"rows={len(valdf)}")
    check("validity excludes the honest decoy when illicit_only",
          "legit_community" not in set(valdf["pattern"]))

    # THE headline assertion: union recall preserves every illicit typology -----
    union_col = valdf["union_recall"]
    check("DECOMPOSITION VALIDITY: union recall == 1.0 for every illicit typology",
          bool((union_col >= 0.999).all()),
          f"min union_recall={union_col.min():.3f} over {list(valdf['pattern'])}")

    # candidate_recall on the full ring returns coverage in [0,1] ----------------
    cr = candidate_recall(cands_v, inst.ring)
    check("candidate_recall returns best/union/best_idx keys",
          {"best_candidate", "union", "best_idx"} <= set(cr.keys()))
    check("candidate_recall union in [0,1]", 0.0 <= cr["union"] <= 1.0,
          f"union={cr['union']:.3f} best={cr['best_candidate']:.3f}")

    # ===================== K BUDGET ESTIMATION ============================

    c0 = max(cands_v, key=lambda c: c.size)
    _, Wsub = c0.submatrix(prep.W)
    kb = estimate_k(Wsub)
    check("estimate_k within [k_min, k_max]", 4 <= kb <= 15, f"k={kb}")
    check("resolve_k passes ints through", resolve_k(Wsub, 7) == 7)
    check("resolve_k 'auto' == estimate_k", resolve_k(Wsub, "auto") == kb)
    check("resolve_k fractional -> count", isinstance(resolve_k(Wsub, 0.3), int))

    # ===================== SOLVE + EVIDENCE (SA) ==========================

    sol = solve_candidate(prep.W, c0, k="auto", backend="sa",
                          reads=200, sweeps=1500, seed=0)
    check("solve_candidate maps S back to original ids",
          all(s in c0.nodes for s in sol["S"]), f"|S|={len(sol['S'])}")
    check("solve_candidate |S| == k", len(sol["S"]) == sol["k"],
          f"|S|={len(sol['S'])} k={sol['k']}")
    check("solve_candidate confidence keyed by original ids",
          all(node in c0.nodes for node in sol["confidence"]))
    check("confidence values are frequencies in [0,1]",
          all(0.0 <= v <= 1.0 for v in sol["confidence"].values()))
    check("alternative_ring distinct from primary when present",
          (sol["alternative"] is None) or
          (set(sol["alternative"]) != set(sol["S"])))

    # roles / flows --------------------------------------------------------------
    roles = infer_roles(prep.G, sol["S"])
    check("infer_roles labels every selected account",
          set(roles.keys()) == set(sol["S"]))
    check("infer_roles uses the documented role vocabulary",
          set(roles.values()) <= {"source", "destination", "middle", "peripheral"},
          f"{sorted(set(roles.values()))}")

    fl = block_flows(prep.G, sol["S"])
    check("block_flows reports in/out/internal/retention",
          {"external_in", "external_out", "internal_volume", "retention_ratio"} <= set(fl.keys()))
    check("block_flows volumes nonnegative",
          fl["external_in"] >= 0 and fl["external_out"] >= 0 and fl["internal_volume"] >= 0)

    stx = suspicious_transactions(prep.G, sol["S"], top=12)
    check("suspicious_transactions returns <= requested, all within block",
          len(stx) <= 12 and all(t["src"] in sol["S"] and t["dst"] in sol["S"]
                                 for t in stx))
    pairs = top_suspicious_pairs(prep.W, sol["S"], top=5)
    check("top_suspicious_pairs returns <= requested within block",
          len(pairs) <= 5 and all(u in sol["S"] and v in sol["S"] for u, v, _ in pairs))

    # evidence bundle ------------------------------------------------------------
    al = evidence_bundle(prep, c0, sol, rank=1)
    check("evidence_bundle yields an Alert", isinstance(al, Alert))
    for field in ("accounts", "score", "confidence_mean", "roles", "flows",
                  "suspicious_transactions", "why_selected", "typology_guess"):
        check(f"Alert populated: {field}", getattr(al, field) is not None)
    check("Alert.as_row is a flat dict", isinstance(al.as_row(), dict))

    # ===================== END-TO-END PIPELINE (SA) =======================

    res = run_pipeline(toy, backend="sa", k="auto", expand_size=25,
                       max_candidates=8, max_alerts=5,
                       reads=200, sweeps=1500, seed=0, prepared=prep)
    check("run_pipeline returns prepared/candidates/alerts",
          {"prepared", "candidates", "alerts"} <= set(res.keys()))
    check("run_pipeline produces >= 1 alert", len(res["alerts"]) >= 1,
          f"n_alerts={len(res['alerts'])}")
    check("alerts are rank-ordered by score (desc)",
          all(res["alerts"][i].score >= res["alerts"][i + 1].score - 1e-9
              for i in range(len(res["alerts"]) - 1)))
    adf = alerts_to_frame(res["alerts"])
    check("alerts_to_frame is a non-empty DataFrame",
          isinstance(adf, pd.DataFrame) and len(adf) == len(res["alerts"]))

    rec = pipeline_recall(res, inst.ring)
    check("pipeline_recall separates candidate vs pipeline stages",
          {"candidate_union_recall", "pipeline_recall", "pipeline_precision"} <= set(rec.keys()))
    check("candidate_union_recall >= pipeline_recall (no recall created post-solve)",
          rec["candidate_union_recall"] >= rec["pipeline_recall"] - 1e-9,
          f"cand={rec['candidate_union_recall']:.3f} pipe={rec['pipeline_recall']:.3f}")
    check("pipeline_recall, precision in [0,1]",
          0 <= rec["pipeline_recall"] <= 1 and 0 <= rec["pipeline_precision"] <= 1)

    # ===================== ORBIT BACKEND (optional) =======================

    if use_orbit:
        try:
            import orbit  # noqa
            have = True
        except Exception as e:
            have = False
            skip("ORBIT import", str(e))
        if have:
            sol_o = solve_candidate(prep.W, c0, k="auto", backend="orbit",
                                    reads=150, sweeps=1200, seed=0, n_replicas=8)
            check("ORBIT solve_candidate |S| == k (small candidate feasible)",
                  len(sol_o["S"]) == sol_o["k"], f"|S|={len(sol_o['S'])} k={sol_o['k']}")
            check("ORBIT confidence in [0,1], keyed by orig ids",
                  all(node in c0.nodes and 0 <= v <= 1
                      for node, v in sol_o["confidence"].items()))
            res_o = run_pipeline(toy, backend="orbit", k="auto", expand_size=25,
                                 max_candidates=6, max_alerts=4,
                                 reads=150, sweeps=1200, seed=0, n_replicas=8,
                                 prepared=prep)
            check("ORBIT run_pipeline produces >= 1 alert",
                  len(res_o["alerts"]) >= 1, f"n={len(res_o['alerts'])}")
            rec_o = pipeline_recall(res_o, inst.ring)
            # Reported, not asserted: ORBIT downstream recall is a solver property.
            print(f"       [note] ORBIT pipeline recall={rec_o['pipeline_recall']:.3f} "
                  f"precision={rec_o['pipeline_precision']:.3f} "
                  f"(reported; candidate union={rec_o['candidate_union_recall']:.3f})")
    else:
        skip("ORBIT backend checks", "run with --orbit to enable")

    # ===================== SUMMARY ========================================
    n = len(results); passed = sum(results)
    print(f"\n==== {passed}/{n} checks passed ====")
    if passed != n:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orbit", action="store_true", help="also exercise ORBIT")
    args = ap.parse_args()
    main(args.orbit)
