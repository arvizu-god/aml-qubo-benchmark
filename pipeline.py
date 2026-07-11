"""End-to-end hybrid pipeline: graph -> candidates -> solve -> ranked alerts.

Single library entry point reused by the notebook and the demo. Each alert carries a
full analyst evidence bundle.

Functions / classes
-------------------
Prepared : built objective (toy, G, Gp, W~, ring) cached for reuse.
prepare(toy|transactions, ..., epsilon, objective, p) -> Prepared : build the objective.
estimate_k(Wsub, frac) -> int / resolve_k(Wsub, k) -> int : per-candidate budget.
solve_candidate(W, cand, k, backend, ...) -> dict : solve one candidate; out: {S,
    elite states, confidence, alternative ring, diversity}.
infer_roles(G, S, tol) -> dict : source/middle/destination/peripheral per account.
block_flows(G, S) -> dict : in/out/internal volume + retention ratio of a block.
suspicious_transactions(G, S, top) -> list : heaviest directed flows within a block.
top_suspicious_pairs(W, S, top) -> list : heaviest W~ pairs ('why selected').
guess_typology(roles, retention) -> str : human-readable typology guess.
Alert / evidence_bundle(prep, cand, sol, rank) -> Alert : assembled alert bundle.
run_pipeline(toy|transactions, ..., backend, ...) -> dict : {prepared, candidates,
    alerts}. in: data + backend; out: ranked alert queue.
alerts_to_frame(alerts) -> pd.DataFrame / format_alert(a, labels) -> str :
    presentation helpers.
pipeline_recall(result, ring) -> dict : stage-separated candidate-gen vs pipeline
    recall/precision.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from candidates import seed_and_expand, Candidate
from anomaly import induced_suspiciousness


# ---------------------------------------------------------------------------
# 0. PREPROCESSING -- transactions/graph -> the honest objective W~ ----------
# ---------------------------------------------------------------------------
@dataclass
class Prepared:
    G: object                       # directed flow graph (to_network)
    Gp: object                      # undirected flow-aware G'
    W: np.ndarray                   # anomaly-normalized objective W~ (N x N)
    N: int
    labels: dict = field(default_factory=dict)   # ground truth if available
    pattern_of: dict = field(default_factory=dict)


def prepare(toy=None, transactions=None, labels=None, roles=None,
            pattern_of=None, epsilon: float = 0.05, norm: str = "robust",
            objective: str = "anomaly", p: float = 2.0) -> Prepared:
    """Build (G, G', W~) from a Toy or a raw transactions frame. This is the same
    preprocessing the benchmark uses, exposed as one call so the demo and notebook
    share it. `objective="raw"` uses the the earlier magnitude weight (the leak
    contrast); the default "anomaly" is the directionality-modulated W~."""
    from to_network import build_network
    from graph import build_gprime, weight_matrix
    from anomaly import build_anomaly_matrix

    if toy is not None:
        transactions = toy.transactions
        labels = toy.labels
        roles = toy.roles
        pattern_of = toy.pattern_of
        N = toy.params.N
    else:
        if transactions is None:
            raise ValueError("pass either a Toy or a transactions DataFrame")
        ids = set(transactions["src"]).union(transactions["dst"])
        if labels:
            ids |= set(labels)
        N = (max(ids) + 1) if ids else 0

    G = build_network(transactions, labels, roles, pattern_of)
    Gp = build_gprime(G, epsilon=epsilon, normalize=True, norm=norm)
    if objective == "raw":
        W = weight_matrix(Gp, N)
    else:
        W = build_anomaly_matrix(G, Gp, N, mode="directionality", p=p)
    return Prepared(G=G, Gp=Gp, W=W, N=N, labels=labels or {},
                    pattern_of=pattern_of or {})


# ---------------------------------------------------------------------------
# 1. PER-CANDIDATE BUDGET k --------------------------------------------------
# ---------------------------------------------------------------------------
def estimate_k(Wsub: np.ndarray, frac: float = 0.30,
               k_min: int = 4, k_max: int = 15) -> int:
    """Heuristic ring-size budget for one candidate subgraph: the count of nodes
    whose within-candidate weighted degree clears `frac` of the candidate's max.
    Ring members are mutually heavy (high within-candidate degree); the honest
    padding the decomposition swept in is light, so this separates the core from
    the filler. k is a BUDGET (analyst granularity), not a claim of exact ring
    size -- clamped to [k_min, k_max] so a candidate never asks ORBIT for an
    infeasibly large or trivially small block."""
    d = np.maximum(np.asarray(Wsub, dtype=float), 0.0).sum(axis=1)
    if d.max() <= 0:
        return min(k_min, Wsub.shape[0])
    k = int((d >= frac * d.max()).sum())
    return int(np.clip(k, k_min, min(k_max, Wsub.shape[0])))


def resolve_k(Wsub: np.ndarray, k) -> int:
    """k may be an int (fixed budget), 'auto' (estimate_k), or a float in (0,1)
    (that fraction of the candidate size)."""
    n = Wsub.shape[0]
    if k == "auto" or k is None:
        return estimate_k(Wsub)
    if isinstance(k, float) and 0 < k < 1:
        return int(np.clip(round(k * n), 2, n))
    return int(np.clip(int(k), 2, n))


# ---------------------------------------------------------------------------
# 2. SOLVE ONE CANDIDATE -----------------------------------------------------
# ---------------------------------------------------------------------------
def solve_candidate(W: np.ndarray, cand: Candidate, k="auto",
                    backend: str = "sa", beta_scale: float = 1.0,
                    reads: int = 300, sweeps: int = 2000, seed: int = 0,
                    n_replicas: int = 8, elite_frac: float = 0.1):
    """Run the probabilistic solver on ONE candidate's QUBO and return everything
    the evidence bundle needs: the selected block S (original ids), the elite
    distribution (for confidence + the alternative ring), and timing.

    Returns a dict; all account ids are mapped back to ORIGINAL indices."""
    from qubo import signal_alpha
    from calibrate_solver import solve_backend
    from confidence import elite_states, inclusion_frequency, diversity_metrics

    idx, Wsub = cand.submatrix(W)
    kk = resolve_k(Wsub, k)
    alpha = signal_alpha(Wsub, kk)
    r = solve_backend(backend, Wsub, kk, alpha, beta_scale=beta_scale,
                      seed=seed, reads=reads, sweeps=sweeps, n_replicas=n_replicas)

    S = sorted(int(idx[i]) for i in r.S)             # selected -> original ids
    elite = None
    confidence = {}
    alternative = None
    diversity = {}
    if r.samples is not None and len(r.samples):
        elite = elite_states(r.samples, Wsub, kk, occurrences=r.occurrences,
                             elite_frac=elite_frac)
        p = inclusion_frequency(elite)               # over candidate sub-indices
        confidence = {int(idx[i]): float(p[i]) for i in range(len(idx))}
        diversity = diversity_metrics(elite, energy_band=2.0)
        if len(elite.states) > 1:                    # the alternative near-optimal ring
            alt_sub = np.where(elite.states[1] == 1)[0]
            alternative = sorted(int(idx[i]) for i in alt_sub)

    return {"idx": idx, "Wsub": Wsub, "k": kk, "alpha": alpha,
            "S": S, "objective": float(r.objective), "feasible": bool(r.feasible),
            "energy": r.energy, "wall_s": r.wall_time_s,
            "confidence": confidence, "alternative": alternative,
            "diversity": diversity, "elite": elite}


# ---------------------------------------------------------------------------
# 3. ROLE INFERENCE (block-internal flow) ------------------------------------
# ---------------------------------------------------------------------------
def infer_roles(G, S, tol: float = 0.15) -> dict:
    """Infer each selected account's role from its flow WITHIN the block:
        source : sends much more than it receives inside the block (net out)
        destination : receives much more than it sends (net in)
        middle/mule : passes money through (both legs, roughly balanced)
        peripheral : little internal flow
    `tol` is the |net|/volume band that counts as balanced (a mule). Uses the
    directed amounts among S only -- the laundering structure, not background."""
    Sset = set(S)
    roles = {}
    for v in S:
        out_in = sum(G[v][w]["amount"] for w in G.successors(v) if w in Sset)
        in_in = sum(G[u][v]["amount"] for u in G.predecessors(v) if u in Sset)
        vol = out_in + in_in
        if vol <= 0:
            roles[v] = "peripheral"
            continue
        net = (out_in - in_in) / vol
        if net > tol:
            roles[v] = "source"
        elif net < -tol:
            roles[v] = "destination"
        else:
            roles[v] = "middle"            # balanced pass-through (mule)
        roles[v] = roles[v]
    return roles


def block_flows(G, S) -> dict:
    """Block-level money flow: external inflow (into S from outside), external
    outflow (out of S to outside), internal volume, and the RETENTION RATIO --
    the fraction of inflow NOT passed back out. A laundering pass-through retains
    little (money flows through to destinations); a hoarding/legit block retains
    more. Reported as evidence, not used as a hard filter."""
    Sset = set(S)
    ext_in = ext_out = internal = 0.0
    per = {v: {"in": 0.0, "out": 0.0} for v in S}
    for v in S:
        for w in G.successors(v):
            amt = G[v][w]["amount"]
            per[v]["out"] += amt
            if w in Sset:
                internal += amt
            else:
                ext_out += amt
        for u in G.predecessors(v):
            amt = G[u][v]["amount"]
            per[v]["in"] += amt
            if u not in Sset:
                ext_in += amt
    retention = ((ext_in - ext_out) / ext_in) if ext_in > 0 else float("nan")
    return {"external_in": ext_in, "external_out": ext_out,
            "internal_volume": internal,
            "retention_ratio": float(np.clip(retention, -1.0, 1.0))
            if np.isfinite(retention) else float("nan"),
            "per_account": per}


# ---------------------------------------------------------------------------
# 4. EVIDENCE BUNDLE ---------------------------------------------------------
# ---------------------------------------------------------------------------
def suspicious_transactions(G, S, top: int = 12) -> list:
    """The directed transactions among the selected accounts, largest first --
    the actual movements an analyst would inspect."""
    Sset = set(S)
    rows = [{"src": int(u), "dst": int(v), "amount": float(G[u][v]["amount"])}
            for u in S for v in G.successors(u) if v in Sset]
    rows.sort(key=lambda r: r["amount"], reverse=True)
    return rows[:top]


def top_suspicious_pairs(W: np.ndarray, S, top: int = 5) -> list:
    """The heaviest anomaly-weighted pairs inside the block -- the 'why selected'
    backbone (these account pairs carry the directional pass-through signal)."""
    S = sorted(S)
    pairs = [(int(a), int(b), float(W[a, b]))
             for ai, a in enumerate(S) for b in S[ai + 1:] if W[a, b] > 0]
    pairs.sort(key=lambda t: t[2], reverse=True)
    return pairs[:top]


def guess_typology(roles: dict, retention: float) -> str:
    """A plain-language typology guess from the inferred role mix (for the alert
    header). Heuristic, not ground truth."""
    vals = list(roles.values())
    if not vals:
        return "unknown"
    n = len(vals)
    mids = vals.count("middle") / n
    srcs = vals.count("source") / n
    dsts = vals.count("destination") / n
    if mids > 0.6:
        return "mixing / pass-through pool"
    if srcs > 0.45 and dsts < 0.25:
        return "aggregation (smurf) fan"
    if srcs > 0.15 and dsts > 0.15 and mids > 0.15:
        return "scatter-gather layering"
    return "dense suspicious block"


@dataclass
class Alert:
    rank: int
    accounts: list
    score: float                 # induced suspiciousness (anomaly weight) -- priority
    confidence_mean: float       # mean inclusion frequency over selected accounts
    k: int
    candidate_size: int
    feasible: bool
    typology_guess: str
    roles: dict
    confidence: dict
    flows: dict
    suspicious_transactions: list
    why_selected: list
    alternative_ring: list | None
    diversity: dict
    wall_s: float
    info: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {"rank": self.rank, "n_accounts": len(self.accounts),
                "score": round(self.score, 3),
                "confidence": round(self.confidence_mean, 3),
                "typology_guess": self.typology_guess,
                "retention": round(self.flows.get("retention_ratio", float("nan")), 3),
                "k": self.k, "candidate_size": self.candidate_size,
                "feasible": self.feasible,
                "accounts": self.accounts}


def evidence_bundle(prep: Prepared, cand: Candidate, sol: dict, rank: int) -> Alert:
    """Assemble the analyst-facing evidence bundle for one solved candidate."""
    G, W = prep.G, prep.W
    S = sol["S"]
    roles = infer_roles(G, S)
    flows = block_flows(G, S)
    conf = {a: sol["confidence"].get(a, float("nan")) for a in S}
    conf_vals = [c for c in conf.values() if np.isfinite(c)]
    conf_mean = float(np.mean(conf_vals)) if conf_vals else float("nan")
    score = induced_suspiciousness(W, S)
    return Alert(
        rank=rank, accounts=S, score=score, confidence_mean=conf_mean,
        k=sol["k"], candidate_size=cand.size, feasible=sol["feasible"],
        typology_guess=guess_typology(roles, flows["retention_ratio"]),
        roles=roles, confidence=conf, flows=flows,
        suspicious_transactions=suspicious_transactions(G, S),
        why_selected=top_suspicious_pairs(W, S),
        alternative_ring=sol["alternative"], diversity=sol["diversity"],
        wall_s=sol["wall_s"],
        info={"objective": sol["objective"], "energy": sol["energy"]})


# ---------------------------------------------------------------------------
# 5. THE END-TO-END PIPELINE -------------------------------------------------
# ---------------------------------------------------------------------------
def run_pipeline(toy=None, transactions=None, labels=None, roles=None,
                 pattern_of=None, backend: str = "sa", k="auto",
                 expand_size: int = 25, max_candidates: int = 8,
                 max_alerts: int | None = None, reads: int = 300,
                 sweeps: int = 2000, beta_scale: float = 1.0, seed: int = 0,
                 n_replicas: int = 8, epsilon: float = 0.05,
                 objective: str = "anomaly", p: float = 2.0,
                 prepared: Prepared | None = None) -> dict:
    """graph -> candidates -> per-candidate solve -> ranked alert queue.

    Returns {'prepared', 'candidates', 'alerts'} where alerts is a list of `Alert`
    ranked by suspiciousness score (induced anomaly weight). Pass `prepared` to
    reuse an already-built objective (the demo caches it); otherwise it is built
    from the toy/transactions here. `max_alerts` caps the returned queue.

    This is the single library entry point the notebook and Streamlit demo call.
    """
    prep = prepared or prepare(toy=toy, transactions=transactions, labels=labels,
                               roles=roles, pattern_of=pattern_of, epsilon=epsilon,
                               objective=objective, p=p)
    cands = seed_and_expand(prep.W, expand_size=expand_size,
                            max_candidates=max_candidates)

    alerts = []
    for c in cands:
        sol = solve_candidate(prep.W, c, k=k, backend=backend,
                              beta_scale=beta_scale, reads=reads, sweeps=sweeps,
                              seed=seed, n_replicas=n_replicas)
        if not sol["S"]:
            continue
        alerts.append((c, sol))

    # rank by induced suspiciousness (most suspicious first)
    alerts.sort(key=lambda cs: induced_suspiciousness(prep.W, cs[1]["S"]),
                reverse=True)
    bundles = [evidence_bundle(prep, c, sol, rank=i + 1)
               for i, (c, sol) in enumerate(alerts)]
    if max_alerts is not None:
        bundles = bundles[:max_alerts]
    return {"prepared": prep, "candidates": cands, "alerts": bundles}


# ---------------------------------------------------------------------------
# 6. PRESENTATION HELPERS (notebook + demo) ----------------------------------
# ---------------------------------------------------------------------------
def alerts_to_frame(alerts: list) -> pd.DataFrame:
    """The ranked alert queue as a tidy table (the demo's main view)."""
    if not alerts:
        return pd.DataFrame(columns=["rank", "n_accounts", "score", "confidence",
                                     "typology_guess", "retention", "k",
                                     "candidate_size", "feasible"])
    rows = [a.as_row() for a in alerts]
    df = pd.DataFrame(rows)
    cols = ["rank", "n_accounts", "score", "confidence", "typology_guess",
            "retention", "k", "candidate_size", "feasible", "accounts"]
    return df[cols]


def format_alert(a: Alert, labels: dict | None = None) -> str:
    """Render one evidence bundle as plain text (the notebook 'drill-in' view).
    If ground-truth labels are supplied, annotate each account (illicit/honest)."""
    def tag(acct):
        if labels is None or acct not in labels:
            return ""
        return "  [illicit]" if labels[acct] == 1 else "  [honest]"

    L = []
    L.append(f"ALERT #{a.rank}  -- {a.typology_guess}")
    L.append(f"  suspiciousness score : {a.score:.2f}   "
             f"mean confidence: {a.confidence_mean:.2f}   "
             f"|S|={len(a.accounts)} (k={a.k}, feasible={a.feasible})")
    f = a.flows
    L.append(f"  block flow           : in={f['external_in']:.0f} "
             f"out={f['external_out']:.0f} internal={f['internal_volume']:.0f} "
             f"retention={f['retention_ratio']:.2f}")
    L.append("  accounts (role, confidence):")
    for acct in sorted(a.accounts, key=lambda x: -a.confidence.get(x, 0)):
        L.append(f"      {acct:>4}  {a.roles.get(acct,'?'):<11} "
                 f"conf={a.confidence.get(acct, float('nan')):.2f}{tag(acct)}")
    L.append("  why selected (heaviest anomaly-weighted pairs):")
    for ai, bi, w in a.why_selected:
        L.append(f"      {ai} <-> {bi}   W~={w:.2f}")
    L.append("  top suspicious transactions:")
    for t in a.suspicious_transactions[:6]:
        L.append(f"      {t['src']:>4} -> {t['dst']:<4}  {t['amount']:.1f}")
    if a.alternative_ring:
        L.append(f"  alternative near-optimal ring: {a.alternative_ring}")
    if a.diversity:
        L.append(f"  candidate-ring diversity: "
                 f"{a.diversity.get('n_distinct','?')} distinct elite rings, "
                 f"mean Jaccard {a.diversity.get('mean_jaccard', float('nan')):.2f}")
    return "\n".join(L)


def pipeline_recall(result: dict, ring: set) -> dict:
    """End-to-end detection of the FULL pipeline: union of all alert accounts vs
    the planted ring. Separates the two stages -- candidate-gen union recall (does
    the decomposition preserve the ring) and post-solve recall (what survives the
    per-candidate densest-k) -- so a drop is attributable to the right stage."""
    ring = set(ring)
    alert_accts = set()
    for a in result["alerts"]:
        alert_accts |= set(a.accounts)
    from candidates import candidate_recall
    cand_union = candidate_recall(result["candidates"], ring)["union"]
    hit = alert_accts & ring
    rec = len(hit) / len(ring) if ring else 0.0
    prec = len(hit) / len(alert_accts) if alert_accts else 0.0
    return {"candidate_union_recall": cand_union,
            "pipeline_recall": rec, "pipeline_precision": prec,
            "n_alerts": len(result["alerts"]),
            "n_flagged_accounts": len(alert_accts)}


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sa", choices=["sa", "orbit"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--reads", type=int, default=250)
    ap.add_argument("--sweeps", type=int, default=1500)
    ap.add_argument("--max-alerts", type=int, default=4)
    args = ap.parse_args()

    from data_generator import generate, hard_benchmark
    params = hard_benchmark(amount_ratio=4.0, background_density=0.10,
                            n_decoys=1, include_cycle=True, seed=args.seed)
    toy = generate(seed=args.seed, params=params)
    res = run_pipeline(toy=toy, backend=args.backend, reads=args.reads,
                       sweeps=args.sweeps, seed=args.seed,
                       max_alerts=args.max_alerts)
    ring = {a for a, l in toy.labels.items() if l == 1}

    print("== ranked alert queue ==")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(alerts_to_frame(res["alerts"]).drop(columns="accounts").to_string(index=False))
    print()
    print("== top alert evidence bundle ==")
    if res["alerts"]:
        print(format_alert(res["alerts"][0], labels=toy.labels))
    print()
    print("== end-to-end recall ==")
    print(pipeline_recall(res, ring))
