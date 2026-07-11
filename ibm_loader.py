"""Load the IBM/AMLSim AML dataset into the pipeline's transaction-graph schema.

Turns the raw AMLSim CSVs (transactions / accounts / alerts) into the exact inputs
the synthetic pipeline already consumes -- a (src, dst, amount) frame with contiguous
integer account ids, an account-level label dict, and a per-account typology map --
so the SAME hardened pipeline runs on real data with no special-casing.

Expected CSV schema (AMLSim export)
-----------------------------------
transactions.csv : TX_ID, SENDER_ACCOUNT_ID, RECEIVER_ACCOUNT_ID, TX_TYPE,
                   TX_AMOUNT, TIMESTAMP, IS_FRAUD, ALERT_ID
accounts.csv     : ACCOUNT_ID, ..., IS_FRAUD, ...
alerts.csv       : ALERT_ID, ALERT_TYPE, IS_FRAUD, TX_ID, SENDER_ACCOUNT_ID,
                   RECEIVER_ACCOUNT_ID, TX_TYPE, TX_AMOUNT, TIMESTAMP

Labels are used RETROSPECTIVELY only: they never gate windowing or denoising. An
account is illicit iff it participates (as sender or receiver) in at least one
IS_FRAUD transaction inside the window -- this is the bridge from the dataset's
TRANSACTION-level labels to the pipeline's ACCOUNT-level output.

Functions / classes
-------------------
load_amlsim(data_dir) -> (tx, accounts, alerts) : raw CSV load.
account_typology(alerts) -> dict : original account id -> 'cycle' / 'fan_in' / ...
two_core(edges) -> set : iterative removal of nodes with total degree < 2 (label-free).
IBMWindow : a windowed, denoised, remapped instance ready for prepare()/run_pipeline().
window_and_denoise(tx, alerts, t_start, t_window, ...) -> IBMWindow : build one window.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import os
import numpy as np
import pandas as pd
import networkx as nx


# ---------------------------------------------------------------------------
# 1. RAW LOAD ----------------------------------------------------------------
# ---------------------------------------------------------------------------
def load_amlsim(data_dir: str = "ibm") -> tuple:
    """Read the three AMLSim CSVs from `data_dir`. Returns (tx, accounts, alerts)
    DataFrames. `accounts` / `alerts` are returned as-is for the typology map and
    cross-checks; only `tx` is strictly required downstream."""
    tx = pd.read_csv(os.path.join(data_dir, "transactions.csv"))
    accounts = pd.read_csv(os.path.join(data_dir, "accounts.csv"))
    alerts = pd.read_csv(os.path.join(data_dir, "alerts.csv"))
    return tx, accounts, alerts


def account_typology(alerts: pd.DataFrame) -> dict:
    """Map each laundering account to a single typology string from the alert rows.
    An account that appears in several alert types keeps the first seen; in this
    dataset the typologies are disjoint per account."""
    typ: dict = {}
    for r in alerts.itertuples(index=False):
        for a in (int(r.SENDER_ACCOUNT_ID), int(r.RECEIVER_ACCOUNT_ID)):
            typ.setdefault(a, str(r.ALERT_TYPE))
    return typ


# ---------------------------------------------------------------------------
# 2. LABEL-FREE STRUCTURAL DENOISING ----------------------------------------
# ---------------------------------------------------------------------------
def two_core(edges) -> set:
    """Iteratively drop every node whose total degree (in + out distinct neighbours)
    is below 2. A pure leaf cannot be part of a cycle (needs both an in- and an
    out-edge) or a meaningful fan, so this removes structurally-irrelevant accounts
    WITHOUT looking at amounts or labels. Generalises to k by raising the floor."""
    return k_core(edges, k=2)


def k_core(edges, k: int = 2) -> set:
    G = nx.DiGraph()
    G.add_edges_from(edges)
    while True:
        rm = [n for n in G.nodes if (G.in_degree(n) + G.out_degree(n)) < k]
        if not rm:
            break
        G.remove_nodes_from(rm)
    return set(G.nodes)


# ---------------------------------------------------------------------------
# 3. THE WINDOWED INSTANCE ---------------------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class IBMWindow:
    transactions: pd.DataFrame          # columns src, dst, amount (ids 0..N-1)
    labels: dict                        # remapped account id -> 1 illicit / 0 honest
    pattern_of: dict                    # remapped account id -> typology / 'honest'
    remap: dict                         # original account id -> 0..N-1
    inv_remap: dict                     # 0..N-1 -> original account id
    fraud_edges: list                   # (src, dst) of fraud tx, remapped
    ring: set                           # remapped illicit account ids
    by_typology: dict                   # typology -> set of remapped illicit ids
    N: int
    meta: dict = field(default_factory=dict)   # window params + recall ceiling

    @property
    def recall_ceiling(self) -> float:
        return self.meta.get("recall_ceiling", float("nan"))

    def summary(self) -> str:
        m = self.meta
        L = [f"IBM window  t in [{m['t_start']}, {m['t_start']+m['t_window']})  "
             f"k-core={m['k_core']}",
             f"  accounts:     raw {m['n_raw']:>6d}  ->  denoised {self.N:>6d}",
             f"  transactions: {m['n_tx']:>6d} (window)  fraud {m['n_fraud_tx']:>4d}",
             f"  fraud accounts in window: {m['n_fraud_raw']:>4d}  "
             f"survived denoise: {len(self.ring):>4d}",
             f"  RECALL CEILING (survivors / in-window fraud accts): "
             f"{self.recall_ceiling:.3f}",
             "  by typology (survivors): " +
             "  ".join(f"{t}={len(s)}" for t, s in sorted(self.by_typology.items()))]
        return "\n".join(L)


def window_and_denoise(tx: pd.DataFrame, alerts: pd.DataFrame,
                       t_start: int = 45, t_window: int = 10,
                       k_core_k: int = 2, max_nodes: int | None = None,
                       clip_amount_q: float | None = None) -> IBMWindow:
    """Slice one contiguous time window, structurally denoise, and remap to the
    pipeline's contiguous-integer schema. Returns an IBMWindow.

    t_start, t_window : the review window [t_start, t_start + t_window) on TIMESTAMP.
    k_core_k          : structural prune floor (2 = drop pure leaves; label-free).
    max_nodes         : optional safety cap. If the denoised graph still exceeds this,
                        raise the k-core floor until it fits (the dense anomaly matrix
                        is N x N; ~10k needs ~2.3 GB). Each raise is reported in meta
                        and lowers the recall ceiling -- documented, never silent.
    clip_amount_q     : optional winsorisation of TX_AMOUNT at this quantile to tame
                        AMLSim's INT_MAX sentinel rows. None = leave amounts untouched
                        (robust normalisation downstream already tolerates outliers).

    Windowing/denoising NEVER consult labels; the label join happens only afterwards.
    """
    typ = account_typology(alerts)
    win = tx[(tx["TIMESTAMP"] >= t_start) &
             (tx["TIMESTAMP"] < t_start + t_window)].copy()
    if clip_amount_q is not None:
        cap = win["TX_AMOUNT"].quantile(clip_amount_q)
        win["TX_AMOUNT"] = win["TX_AMOUNT"].clip(upper=cap)

    raw_accts = set(win["SENDER_ACCOUNT_ID"]) | set(win["RECEIVER_ACCOUNT_ID"])
    fr = win[win["IS_FRAUD"] == True]                                  # noqa: E712
    fraud_raw = set(fr["SENDER_ACCOUNT_ID"]) | set(fr["RECEIVER_ACCOUNT_ID"])

    # --- label-free structural denoise (raise floor if a max_nodes cap is set) ---
    edges = list(zip(win["SENDER_ACCOUNT_ID"], win["RECEIVER_ACCOUNT_ID"]))
    k = k_core_k
    keep = k_core(edges, k=k)
    while max_nodes is not None and len(keep) > max_nodes:
        k += 1
        keep = k_core(edges, k=k)

    win = win[win["SENDER_ACCOUNT_ID"].isin(keep) &
              win["RECEIVER_ACCOUNT_ID"].isin(keep)]

    # --- remap surviving accounts to 0..N-1 (the dense matrix wants contiguity) ---
    ids = sorted(keep)
    remap = {int(a): i for i, a in enumerate(ids)}
    inv = {i: int(a) for a, i in remap.items()}
    N = len(ids)

    transactions = pd.DataFrame({
        "src": win["SENDER_ACCOUNT_ID"].map(remap).astype(int),
        "dst": win["RECEIVER_ACCOUNT_ID"].map(remap).astype(int),
        "amount": win["TX_AMOUNT"].astype(float),
    })

    # --- retrospective label join (account participates in a fraud tx) ---
    fr = win[win["IS_FRAUD"] == True]                                  # noqa: E712
    fraud_surv = set(fr["SENDER_ACCOUNT_ID"]) | set(fr["RECEIVER_ACCOUNT_ID"])
    labels = {i: 0 for i in range(N)}
    for a in fraud_surv:
        labels[remap[int(a)]] = 1
    ring = {i for i, l in labels.items() if l == 1}

    pattern_of = {i: "honest" for i in range(N)}
    by_typology: dict = {}
    for a in fraud_surv:
        ri = remap[int(a)]
        t = typ.get(int(a), "illicit")
        pattern_of[ri] = t
        by_typology.setdefault(t, set()).add(ri)

    fraud_edges = [(remap[int(s)], remap[int(d)])
                   for s, d in zip(fr["SENDER_ACCOUNT_ID"], fr["RECEIVER_ACCOUNT_ID"])]

    ceiling = (len(fraud_surv) / len(fraud_raw)) if fraud_raw else float("nan")
    meta = dict(t_start=t_start, t_window=t_window, k_core=k,
                n_raw=len(raw_accts), n_tx=len(win), n_fraud_tx=len(fr),
                n_fraud_raw=len(fraud_raw), recall_ceiling=ceiling)

    return IBMWindow(transactions=transactions, labels=labels, pattern_of=pattern_of,
                     remap=remap, inv_remap=inv, fraud_edges=fraud_edges, ring=ring,
                     by_typology=by_typology, N=N, meta=meta)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Inspect an IBM/AMLSim window.")
    ap.add_argument("--data-dir", default="ibm")
    ap.add_argument("--t-start", type=int, default=45)
    ap.add_argument("--t-window", type=int, default=10)
    ap.add_argument("--k-core", type=int, default=2)
    ap.add_argument("--max-nodes", type=int, default=None)
    args = ap.parse_args()

    tx, accounts, alerts = load_amlsim(args.data_dir)
    print(f"loaded: {len(tx):,} tx | {len(accounts):,} accounts | "
          f"{len(alerts):,} alert rows | typologies "
          f"{sorted(alerts['ALERT_TYPE'].unique())}")
    w = window_and_denoise(tx, alerts, t_start=args.t_start, t_window=args.t_window,
                           k_core_k=args.k_core, max_nodes=args.max_nodes)
    print()
    print(w.summary())