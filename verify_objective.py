"""Self-check battery for the preprocessing-leak fix and the anomaly objective.

Asserts that the robust normalization keeps honest accounts in G' and that the
anomaly objective recovers rings while rejecting legitimate decoys.

Usage: python verify_objective.py

Functions
---------
check(name, cond, detail) -> None : assert one named condition.
instance(seed) -> tuple : build a decoy instance for the checks.
solve_set(M, k, seed) -> set : solve one objective matrix to a selected set.
"""
import itertools
import numpy as np

results = []
def check(name, cond, detail=""):
    results.append(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

# 0. imports -----------------------------------------------------------------
import anomaly, qubo, baselines           # noqa
from anomaly import (build_anomaly_matrix, directionality_weights,
                     directionality, induced_suspiciousness)
from qubo import build_qubo, degree_alpha, signal_alpha, selected, run_unit_tests
from baselines import milp_densest_k
check("imports resolve", True)

# 1. QUBO unit tests still pass (signed-safe alpha is a no-op on W>=0) --------
check("qubo unit tests (regression)", run_unit_tests(verbose=False))

# 2. MILP signed-weight fix: reported objective == true induced value --------
W = np.zeros((4, 4))
W[0, 1] = W[1, 0] = 2.0; W[0, 2] = W[2, 0] = -1.0
W[1, 3] = W[3, 1] = -1.0; W[2, 3] = W[3, 2] = 0.1
S, obj, info = milp_densest_k(W, 3)
true = W[np.ix_(S, S)].sum() / 2
check("MILP values signed sets correctly", abs(obj - true) < 1e-6 and info["signed"],
      f"reported={obj:+.3f} true={true:+.3f} signed={info['signed']}")

# 3. MILP back-compat: nonnegative input -> signed flag off ------------------
Wp = np.abs(W); _, _, ip = milp_densest_k(Wp, 3)
check("MILP back-compat on nonnegative", ip["signed"] is False)

# 4. MILP == brute-force argmax on a small signed instance ------------------
rng = np.random.default_rng(0)
M = rng.normal(size=(6, 6)); M = np.triu(M, 1); M = M + M.T   # signed symmetric
Sm, om, _ = milp_densest_k(M, 3)
brute = max(M[np.ix_(list(c), list(c))].sum() / 2
            for c in itertools.combinations(range(6), 3))
check("MILP matches brute-force optimum (signed)", abs(om - brute) < 1e-6,
      f"milp={om:+.3f} brute={brute:+.3f}")

# 5. directionality objective is nonnegative --------------------------------
Wd = np.array([[0, 1.0, 2.0], [1.0, 0, 0.5], [2.0, 0.5, 0]])
Rd = directionality_weights(Wd, np.array([0.2, 0.9, 0.6]), p=2.0)
check("directionality weights nonnegative", (Rd >= 0).all())

# 6. signed-safe alpha uses positive incident weight ------------------------
Ws = np.array([[0, 3.0, -5.0], [3.0, 0, 1.0], [-5.0, 1.0, 0]])
expect = 1.2 * max((3.0), (3.0 + 1.0), (1.0))   # max positive row-sum
check("degree_alpha signed-safe", abs(degree_alpha(Ws) - expect) < 1e-9,
      f"got {degree_alpha(Ws):.3f} expect {expect:.3f}")

# 7. end-to-end: anomaly matrix -> QUBO -> SA, cardinality holds -------------
from data_generator import (GenParams, ScatterGather, SmurfFan, LongCycle,
                            LegitCommunity, generate)
from to_network import build_network
from graph import build_gprime, weight_matrix
from solve import solve_qubo

DEC = [ScatterGather(), SmurfFan(), LongCycle(),
       LegitCommunity(n_accounts=8, amount=(300., 600.))]

def instance(seed):
    toy = generate(seed=seed, params=GenParams(N=100, patterns=DEC))
    G = build_network(toy.transactions, toy.labels, toy.roles, toy.pattern_of)
    Gp = build_gprime(G, normalize=True, norm="robust", epsilon=0.05)
    return toy, G, Gp

toy, G, Gp = instance(0)
N = toy.params.N
Wr = build_anomaly_matrix(G, Gp, N, mode="directionality", p=2.0)
k = len(toy.illicit_accounts)
ss = solve_qubo(build_qubo(Wr, k, signal_alpha(Wr, k)), num_reads=200,
                num_sweeps=2000, seed=0)
S = selected(ss.first.sample)
check("end-to-end solve, |S| == k", len(S) == k, f"|S|={len(S)} k={k}")

# 8. objective separates: legit block below every ring block ----------------
ranks_ok = 0
for seed in range(4):
    toy, G, Gp = instance(seed)
    R = build_anomaly_matrix(G, Gp, toy.params.N, mode="directionality", p=2.0)
    blocks = {kk: induced_suspiciousness(R, a)
              for kk, a in toy.accounts_by_pattern.items() if kk != "honest"}
    rings = [v for kk, v in blocks.items() if kk != "legit_community"]
    if blocks["legit_community"] < min(rings):
        ranks_ok += 1
check("legit block scores below all rings (>=3/4 seeds)", ranks_ok >= 3,
      f"{ranks_ok}/4 seeds")

# 9. decoy capture drops vs raw density (per seed) --------------------------
def solve_set(M, kk, seed):
    a = signal_alpha(M, kk)
    return set(selected(solve_qubo(build_qubo(M, kk, a), num_reads=200,
                                   num_sweeps=2000, seed=seed).first.sample))
drops = []
for seed in range(3):
    toy, G, Gp = instance(seed)
    Nn = toy.params.N
    decoy = {a for a, p in toy.pattern_of.items() if p == "legit_community"}
    kk = len(toy.illicit_accounts)
    raw = solve_set(weight_matrix(Gp, Nn), kk, seed)
    anom = solve_set(build_anomaly_matrix(G, Gp, Nn, mode="directionality"), kk, seed)
    drops.append(len(anom & decoy) <= len(raw & decoy))
check("anomaly captures <= raw decoy (all 3 seeds)", all(drops), str(drops))

print("\n" + ("ALL CHECKS PASSED" if all(results)
              else f"{results.count(False)} CHECK(S) FAILED"))
raise SystemExit(0 if all(results) else 1)