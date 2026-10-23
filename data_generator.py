"""Synthetic AML transaction-network generator with ground-truth labels.

Plants four laundering typologies (scatter-gather, mixing pool, smurf fan, long
cycle) plus optional legitimate dense decoy communities in Erdos-Renyi honest
background traffic, and writes / loads the dataset as CSVs.

Functions / classes
-------------------
ScatterGather, MixingPool, SmurfFan, LongCycle, LegitCommunity : typology specs;
    `.size()` -> int number of accounts the pattern needs.
GenParams : generation config (N, noise_rate, amount bands, pattern list, seed).
Toy : a generated dataset; exposes transactions, labels, roles, pattern_of and
    `.accounts_by_pattern` / `.illicit_accounts` / `.ring_accounts`.
scatter_only(N, ...) -> GenParams : single-ring config (one recoverable pattern).
amount_band(ratio, honest_amount) -> tuple : illicit amount band for a ratio.
make_hard_patterns(amount_ratio, n_decoys, ...) -> list : hard typology mix.
hard_benchmark(amount_ratio, background_density, n_decoys, ...) -> GenParams :
    a labelled hard-benchmark configuration. in: difficulty knobs; out: GenParams.
unit_test_params(N, seed) -> GenParams : tiny config for encoder unit tests.
generate(seed, params) -> Toy : build the dataset. in: seed + GenParams; out: Toy.
save_toy(toy, out_dir) -> None : write transactions.csv + labels.csv to out_dir.
load_toy(data_dir, seed) -> Toy : read those CSVs back into a Toy.
plot_toy(toy, path) -> None : draw the raw planted network.
quick_report(toy) -> None : print a per-typology account/edge summary.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. PATTERN SPECS -- one dataclass per typology. `size` = accounts consumed.
# ---------------------------------------------------------------------------
@dataclass
class ScatterGather:
    n_sources: int = 4
    n_mules: int = 6
    n_dests: int = 3
    source_out: tuple = (400., 700.)   # total each source pushes (large)
    skim: float = 0.05                 # fraction a mule keeps (the cut)
    kind: str = "scatter_gather"
    illicit: bool = True

    @property
    def size(self) -> int:
        return self.n_sources + self.n_mules + self.n_dests


@dataclass
class MixingPool:
    n_accounts: int = 5
    amount: tuple = (100., 300.)       # per directed transfer inside the pool
    density: float = 0.9               # fraction of ordered pairs that transact
    kind: str = "mixing_pool"
    illicit: bool = True

    @property
    def size(self) -> int:
        return self.n_accounts


@dataclass
class SmurfFan:
    n_smurfs: int = 8                  # many small depositors
    n_outlets: int = 2                 # collector forwards out to these
    amount: tuple = (50., 150.)        # per smurf -> collector deposit
    skim: float = 0.05                 # collector keeps a cut, forwards the rest
    kind: str = "smurf_fan"
    illicit: bool = True

    @property
    def size(self) -> int:
        return self.n_smurfs + 1 + self.n_outlets   # smurfs + collector + outlets


@dataclass
class LongCycle:
    n_accounts: int = 10               # LONG -> low-density ring in G'
    amount: tuple = (10., 30.)         # MODERATE -> weak G' edges, but NOT
                                       # removed by eps=0.05 pruning under
                                       # robust normalization
    kind: str = "long_cycle"
    illicit: bool = True

    @property
    def size(self) -> int:
        return self.n_accounts



@dataclass
class LegitCommunity:
    """A legitimate, DENSE, HIGH-VALUE community (e.g. related businesses settling
    invoices). Structurally a near-clique with large amounts -- but HONEST. It
    survives eps-pruning and out-scores the real rings on raw density, exposing
    that densest-k rewards magnitude, not suspiciousness."""
    n_accounts: int = 6
    amount: tuple = (150., 350.)
    density: float = 0.9
    kind: str = "legit_community"
    illicit: bool = False

    @property
    def size(self) -> int:
        return self.n_accounts

# ---------------------------------------------------------------------------
# 2. CONFIG -- one toy = honest noise model + a list of planted patterns.
# ---------------------------------------------------------------------------
@dataclass
class _LoadedPattern:
    """Lightweight pattern stub used when a Toy is rebuilt from CSV: it only needs
    to report its kind and account count (the structure already lives in the saved
    pattern labels, so no re-planting is required)."""
    kind: str
    _size: int

    @property
    def size(self) -> int:
        return self._size


def _default_patterns():
    return [ScatterGather(), MixingPool(), SmurfFan(), LongCycle()]


@dataclass
class GenParams:
    N: int = 100                                   # total accounts (= QUBO vars)
    noise_rate: float = 0.1                         # Erdos-Renyi edge probability
    honest_amount: tuple = (1.0, 10.0)             # background amounts (small)
    patterns: list = field(default_factory=_default_patterns)
    camouflage_frac: float = 0.0                    # : illicit->honest blend edges
    seed: int = 0

    def __post_init__(self):
        if not 0.0 <= self.noise_rate <= 1.0:
            raise ValueError("noise_rate must be in [0, 1]")
        if not self.camouflage_frac >= 0.0:
            raise ValueError("camouflage_frac must be >= 0")
        if self.total_planted > self.N:
            raise ValueError(
                f"planted patterns need {self.total_planted} accounts > N={self.N}")

    @property
    def total_planted(self) -> int:
        """Accounts consumed by ALL planted blocks (illicit rings + honest decoys).
        This is the quantity the N budget must cover."""
        return sum(p.size for p in self.patterns)

    # backwards-compatible alias: originally there were no honest decoys, so
    # "total_illicit" and "total_planted" coincided. Old call sites that used
    # total_illicit as the default k still get the right value when no decoy
    # (illicit=False) pattern is present.
    @property
    def total_illicit(self) -> int:
        return self.total_planted

    @property
    def n_illicit(self) -> int:
        """Accounts in ILLICIT blocks only (decoys excluded) -- the correct k for
        a benchmark that co-plants honest LegitCommunity decoys."""
        return sum(p.size for p in self.patterns if getattr(p, "illicit", True))


def scatter_only(N: int = 100, n_sources: int = 4, n_mules: int = 6,
                 n_dests: int = 3, source_out: tuple = (400., 700.),
                 skim: float = 0.05, noise_rate: float = 0.1,
                 seed: int = 0) -> "GenParams":
    """A toy with a SINGLE scatter-gather ring -- the clean single-extraction
    config used by the parameter sweeps and the N-scaling baseline comparison
    (one recoverable pattern, recall is unambiguous, MILP stays tractable)."""
    return GenParams(
        N=N, noise_rate=noise_rate, seed=seed,
        patterns=[ScatterGather(n_sources, n_mules, n_dests, source_out, skim)])


# ---------------------------------------------------------------------------
# 3b. HARD BENCHMARK () -- the headline instance generator.
# ---------------------------------------------------------------------------
# The the earlier toy leaked because honest amounts (1-10) and illicit amounts
# (50-700) were ~50x apart: global-max normalization + eps-pruning was an
# amount filter that deleted every honest competitor, so the solver scored a
# pre-labelled graph. The hard benchmark removes that crutch by tying illicit
# magnitudes to honest magnitudes through a single `amount_ratio` knob and by
# co-planting honest dense decoys that are MAGNITUDE-IDENTICAL to the rings, so
# only FLOW STRUCTURE (not size) can separate suspicious from legitimate.

def amount_band(ratio: float, honest_amount: tuple = (1.0, 10.0)) -> tuple:
    """Per-edge illicit amount band for a given illicit/honest amount ratio.
    ratio=1 -> band == honest band (full magnitude overlap, hardest); ratio=8 ->
    8x the honest band (the amount signal returns and the problem eases)."""
    lo, hi = honest_amount
    return (ratio * lo, ratio * hi)


def make_hard_patterns(amount_ratio: float = 2.0, n_decoys: int = 1,
                       honest_amount: tuple = (1.0, 10.0),
                       include_cycle: bool = False,
                       decoy_size: int = 6) -> list:
    """Co-plant dense recoverable rings of VARIABLE size (scatter-gather=13,
    smurf-fan=11, mixing-pool=6) plus `n_decoys` honest LegitCommunity blocks,
    all sharing the same amount band so magnitude is uninformative.

    include_cycle adds the long-cycle blind spot (labelled illicit but
    structurally unrecoverable by densest-k); it is OFF by default in the grid so
    k counts only recoverable illicit accounts and the difficulty axes are not
    confounded by the documented cycle limitation."""
    lo, hi = amount_band(amount_ratio, honest_amount)
    n_mules = 6
    patterns = [
        # scatter-gather: per source->mule edge ~ band  => source_out = band*n_mules
        ScatterGather(n_sources=4, n_mules=n_mules, n_dests=3,
                      source_out=(lo * n_mules, hi * n_mules), skim=0.05),
        SmurfFan(n_smurfs=8, n_outlets=2, amount=(lo, hi), skim=0.05),
        MixingPool(n_accounts=6, amount=(lo, hi), density=0.9),
    ]
    if include_cycle:
        patterns.append(LongCycle(n_accounts=10, amount=(lo, hi)))
    for _ in range(n_decoys):
        patterns.append(LegitCommunity(n_accounts=decoy_size, amount=(lo, hi),
                                       density=0.9))
    return patterns


def hard_benchmark(amount_ratio: float = 2.0, background_density: float = 0.1,
                   n_decoys: int = 1, N: int = 100, camouflage_frac: float = 0.3,
                   honest_amount: tuple = (1.0, 10.0), include_cycle: bool = False,
                   seed: int = 0) -> "GenParams":
    """One labelled hard-benchmark instance config. The three GRID axes are
    `amount_ratio` {1,2,4,8}, `background_density` {0.05,0.1,0.2}, and `n_decoys`
    {0,1,3}; camouflage_frac is a fixed generator feature (not a grid axis)."""
    return GenParams(
        N=N, noise_rate=background_density, honest_amount=honest_amount,
        camouflage_frac=camouflage_frac,
        patterns=make_hard_patterns(amount_ratio, n_decoys, honest_amount,
                                    include_cycle=include_cycle),
        seed=seed)


# The original 4-typology toy, DEMOTED to a unit-test instance: it is kept for
# the cycle-blind-spot demonstration and for regression tests, but it is no
# longer the benchmark (its 50x amount gap leaks the answer through preprocessing).
def unit_test_params(N: int = 100, seed: int = 0) -> "GenParams":
    """The the earlier four-pattern toy -- now a UNIT-TEST instance, not a benchmark."""
    return GenParams(N=N, seed=seed, patterns=_default_patterns())


# ---------------------------------------------------------------------------
# 3. OUTPUT BUNDLE ----------------------------------------------------------
# ---------------------------------------------------------------------------
@dataclass
class Toy:
    transactions: pd.DataFrame          # columns: src, dst, amount
    labels: dict                        # account_id -> 1 (illicit) / 0 (honest)
    roles: dict                         # account_id -> sub-role string
    pattern_of: dict                    # account_id -> typology / 'honest'
    params: GenParams

    @property
    def illicit_accounts(self) -> list:
        return sorted(a for a, lab in self.labels.items() if lab == 1)

    # backwards-compatible alias (older code/tests referred to ring_accounts)
    @property
    def ring_accounts(self) -> list:
        return self.illicit_accounts

    @property
    def accounts_by_pattern(self) -> dict:
        out: dict = {}
        for a, kind in self.pattern_of.items():
            out.setdefault(kind, []).append(a)
        return {k: sorted(v) for k, v in out.items()}

    def pattern_accounts(self, kind: str) -> list:
        return sorted(a for a, k in self.pattern_of.items() if k == kind)


# ---------------------------------------------------------------------------
# 4. ACCOUNT ASSIGNMENT -- disjoint ID blocks per pattern, rest honest.
# ---------------------------------------------------------------------------
def _assign_accounts(params: GenParams, rng):
    """Return (roles, pattern_of, assignments): disjoint account IDs per pattern."""
    ids = rng.permutation(params.N)
    roles = {int(a): "honest" for a in range(params.N)}
    pattern_of = {int(a): "honest" for a in range(params.N)}
    cursor = 0

    def take(n):
        nonlocal cursor
        block = [int(ids[cursor + i]) for i in range(n)]
        cursor += n
        return block

    assignments = {}
    for spec in params.patterns:
        block = take(spec.size)
        assignments[spec.kind] = (spec, block)
        for a in block:
            pattern_of[a] = spec.kind
    return roles, pattern_of, assignments


# ---------------------------------------------------------------------------
# 5. HONEST BACKGROUND -- Erdos-Renyi G(N, p) with small amounts.
# ---------------------------------------------------------------------------
def _honest_background(params: GenParams, rng) -> list:
    """Each ordered pair (a, b), a != b, transacts with prob `noise_rate`.

    Illicit accounts also participate in honest noise -- a mule looks ordinary
    from the outside, which keeps the recovery problem non-trivial.
    """
    lo, hi = params.honest_amount
    n = params.N
    rows = []
    for a in range(n):
        draws = rng.random(n) < params.noise_rate
        for b in range(n):
            if b != a and draws[b]:
                rows.append((a, b, float(rng.uniform(lo, hi))))
    return rows


def _plant_camouflage(params: GenParams, illicit: list, honest: list,
                      rng) -> list:
    """camouflage: illicit accounts emit/receive extra SMALL honest-band
    transfers to/from honest accounts so they blend into the background.

    Two distinct attacks on the detector, controlled by `camouflage_frac` c:
      * magnitude camouflage -- the extra edges sit in the honest amount band,
        so an amount filter cannot separate the illicit account from noise;
      * directionality camouflage -- each illicit account gets balanced in AND
        out legs, pulling its |net|/vol down toward a legitimate account's, which
        is the exact signal the anomaly objective leans on. Higher c makes
        the rings harder for BOTH the leaky magnitude path and the honest fix.

    Camouflage never wires two illicit accounts together (that would add ring
    structure, not hide it) and never relabels anyone -- ground truth is intact.
    """
    if params.camouflage_frac <= 0 or not illicit or not honest:
        return []
    lo, hi = params.honest_amount
    honest = np.asarray(honest)
    rows = []
    for a in illicit:
        # number of camouflage legs scales with c (each leg ~ one balanced pair)
        n_legs = rng.poisson(params.camouflage_frac * 4.0)
        for _ in range(int(n_legs)):
            h_out = int(rng.choice(honest))
            h_in = int(rng.choice(honest))
            rows.append((a, h_out, float(rng.uniform(lo, hi))))   # out leg
            rows.append((h_in, a, float(rng.uniform(lo, hi))))    # in leg
    return rows


# ---------------------------------------------------------------------------
# 6. PATTERN PLANTERS (pure functions) --------------------------------------
# ---------------------------------------------------------------------------
def _plant_scatter_gather(spec: ScatterGather, block: list, roles: dict,
                          rng) -> list:
    """sources --(large)--> mules --((1-skim) of inflow)--> dests. Matched in/out
    at each mule keeps min(in, out) large, so the two-step W' lights up."""
    i = 0
    sources = block[i:i + spec.n_sources]; i += spec.n_sources
    mules = block[i:i + spec.n_mules]; i += spec.n_mules
    dests = block[i:i + spec.n_dests]
    for a in sources:
        roles[a] = "source"
    for a in mules:
        roles[a] = "mule"
    for a in dests:
        roles[a] = "dest"

    rows = []
    mule_inflow = {m: 0.0 for m in mules}
    lo, hi = spec.source_out
    for s in sources:
        split = rng.dirichlet(np.ones(len(mules))) * float(rng.uniform(lo, hi))
        for m, amt in zip(mules, split):
            rows.append((s, m, float(amt)))
            mule_inflow[m] += float(amt)
    for m in mules:
        forward = mule_inflow[m] * (1.0 - spec.skim)
        split = rng.dirichlet(np.ones(len(dests))) * forward
        for d, amt in zip(dests, split):
            rows.append((m, d, float(amt)))
    return rows


def _plant_mixing_pool(spec: MixingPool, block: list, roles: dict,
                       rng) -> list:
    """Near-clique: every ordered pair transacts with prob `density`. The densest
    possible block -- a positive control the QUBO should always recover first."""
    for a in block:
        roles[a] = "pool"
    lo, hi = spec.amount
    rows = []
    for a in block:
        for b in block:
            if a != b and rng.random() < spec.density:
                rows.append((a, b, float(rng.uniform(lo, hi))))
    return rows


def _plant_smurf_fan(spec: SmurfFan, block: list, roles: dict, rng) -> list:
    """many smurfs --(small)--> ONE collector --((1-skim) of inflow)--> outlets.

    Routing the collector's inflow back out is deliberate: it makes the two-step
    term smurf -> collector -> outlet create smurf<->outlet pairs, so the block is
    dense in G' (a pure fan-in would be a sparse star and slip past densest-k)."""
    smurfs = block[:spec.n_smurfs]
    collector = block[spec.n_smurfs]
    outlets = block[spec.n_smurfs + 1:]
    for a in smurfs:
        roles[a] = "smurf"
    roles[collector] = "collector"
    for a in outlets:
        roles[a] = "outlet"

    lo, hi = spec.amount
    rows = []
    inflow = 0.0
    for s in smurfs:
        amt = float(rng.uniform(lo, hi))
        rows.append((s, collector, amt))
        inflow += amt
    forward = inflow * (1.0 - spec.skim)
    split = rng.dirichlet(np.ones(len(outlets))) * forward
    for o, amt in zip(outlets, split):
        rows.append((collector, o, float(amt)))
    return rows


def _plant_long_cycle(spec: LongCycle, block: list, roles: dict, rng) -> list:
    """Round-tripping A -> B -> ... -> A. Each node has in-degree=out-degree=1, so
    in G' the block is a ring (plus a few two-step chords) -- LOW density. Its
    amounts are moderate, so its G' edges are weak, but under robust
    normalization eps=0.05 pruning does NOT remove them (10-seed probe: the
    in-block G' pairs are identical at eps=0 and eps=0.05).
    This is the intended blind spot, not a bug."""
    for a in block:
        roles[a] = "cycle"
    lo, hi = spec.amount
    rows = []
    n = len(block)
    for i in range(n):
        a, b = block[i], block[(i + 1) % n]
        rows.append((a, b, float(rng.uniform(lo, hi))))
    return rows



def _plant_legit_community(spec, block, roles, rng):
    """Dense honest near-clique with LARGE amounts (survives pruning, honest)."""
    for a in block:
        roles[a] = "legit"
    lo, hi = spec.amount
    rows = []
    for a in block:
        for b in block:
            if a != b and rng.random() < spec.density:
                rows.append((a, b, float(rng.uniform(lo, hi))))
    return rows


_PLANTERS = {
    "scatter_gather": _plant_scatter_gather,
    "mixing_pool": _plant_mixing_pool,
    "smurf_fan": _plant_smurf_fan,
    "long_cycle": _plant_long_cycle,
    "legit_community": _plant_legit_community,
}


def _assemble(honest_rows: list, illicit_rows: list, rng) -> pd.DataFrame:
    """Concatenate and shuffle so no pattern is trivially first in the list."""
    rows = honest_rows + illicit_rows
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    return pd.DataFrame(rows, columns=["src", "dst", "amount"])


# ---------------------------------------------------------------------------
# 7. ORCHESTRATOR -- the only function the notebook needs to call.
# ---------------------------------------------------------------------------
def generate(seed: int = 0, params: GenParams | None = None) -> Toy:
    params = params or GenParams()
    params.seed = seed
    rng = np.random.default_rng(seed)

    roles, pattern_of, assignments = _assign_accounts(params, rng)
    illicit_rows = []
    for spec, block in assignments.values():
        illicit_rows += _PLANTERS[spec.kind](spec, block, roles, rng)
    honest_rows = _honest_background(params, rng)

    illicit_kinds = {p.kind for p in params.patterns if getattr(p, "illicit", True)}
    labels = {a: (1 if pattern_of[a] in illicit_kinds else 0) for a in pattern_of}

    # camouflage: blend illicit accounts into honest traffic (uses the
    # labels just computed so decoys are treated as honest endpoints).
    illicit_accts = [a for a, v in labels.items() if v == 1]
    honest_accts = [a for a, v in labels.items() if v == 0]
    camo_rows = _plant_camouflage(params, illicit_accts, honest_accts, rng)

    txns = _assemble(honest_rows + camo_rows, illicit_rows, rng)

    return Toy(transactions=txns, labels=labels, roles=roles,
               pattern_of=pattern_of, params=params)


# ---------------------------------------------------------------------------
# 8. PERSISTENCE ------------------------------------------------------------
# ---------------------------------------------------------------------------
def save_toy(toy: Toy, out_dir: str = "data") -> None:
    import os
    os.makedirs(out_dir, exist_ok=True)
    toy.transactions.to_csv(os.path.join(out_dir, "transactions.csv"),
                            index=False)
    labels = pd.DataFrame({
        "account": list(toy.labels),
        "label": list(toy.labels.values()),
        "role": [toy.roles[a] for a in toy.labels],
        "pattern": [toy.pattern_of[a] for a in toy.labels],
    })
    labels.to_csv(os.path.join(out_dir, "labels.csv"), index=False)


def load_toy(data_dir: str = "data", seed: int = 0) -> Toy:
    """Rebuild a Toy from the CSVs written by save_toy -- the notebook's data
    entry point. transactions.csv carries (src, dst, amount); labels.csv carries
    the ground truth (account, label, role, pattern). The per-pattern structure is
    reconstructed from the labels, so the loaded Toy scores identically to the
    in-memory one. This is the same call you would point at a real transaction
    export, with labels.csv standing in for an analyst's confirmed cases."""
    import os
    txns = pd.read_csv(os.path.join(data_dir, "transactions.csv"))
    txns["src"] = txns["src"].astype(int)
    txns["dst"] = txns["dst"].astype(int)
    txns["amount"] = txns["amount"].astype(float)

    lab = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    labels, roles, pattern_of = {}, {}, {}
    for r in lab.itertuples(index=False):
        a = int(r.account)
        labels[a] = int(r.label)
        roles[a] = str(r.role)
        pattern_of[a] = str(r.pattern)

    sizes: dict = {}
    for a, kind in pattern_of.items():
        if kind != "honest":
            sizes[kind] = sizes.get(kind, 0) + 1
    patterns = [_LoadedPattern(kind=k, _size=s) for k, s in sizes.items()]
    params = GenParams(N=len(labels), patterns=patterns, seed=seed)

    return Toy(transactions=txns, labels=labels, roles=roles,
               pattern_of=pattern_of, params=params)


# ---------------------------------------------------------------------------
# 9. VISUALISATION ----------------------------------------------------------
# ---------------------------------------------------------------------------
_PALETTE = {
    "honest": "#b0b0b0",
    "source": "#d62728", "mule": "#ff7f0e", "dest": "#9467bd",
    "pool": "#1f9e89",
    "smurf": "#3b7dd8", "collector": "#08306b", "outlet": "#6baed6",
    "cycle": "#8c564b",
}


def plot_toy(toy: Toy, path: str | None = None):
    import matplotlib.pyplot as plt
    import networkx as nx

    G = nx.DiGraph()
    for r in toy.transactions.itertuples(index=False):
        G.add_edge(int(r.src), int(r.dst), weight=float(r.amount))

    node_colors = [_PALETTE.get(toy.roles[n], "#b0b0b0") for n in G.nodes]
    widths = [0.3 + 0.006 * G[u][v]["weight"] for u, v in G.edges]

    pos = nx.spring_layout(G, seed=toy.params.seed)
    plt.figure(figsize=(8, 7))
    nx.draw(G, pos, node_color=node_colors, width=widths,
            node_size=120, arrowsize=7, with_labels=False)
    plt.title(f"Toy (N={toy.params.N}, illicit={toy.params.total_illicit}, "
              f"patterns={len(toy.params.patterns)})")
    if path:
        plt.savefig(path, dpi=200, bbox_inches="tight")
    return plt


# ---------------------------------------------------------------------------
# 10. SANITY CHECK ----------------------------------------------------------
# ---------------------------------------------------------------------------
def quick_report(toy: Toy) -> None:
    df = toy.transactions
    illicit = set(toy.illicit_accounts)
    mask = df.src.isin(illicit) & df.dst.isin(illicit)
    honest_mean = df.loc[~mask, "amount"].mean()
    illicit_mean = df.loc[mask, "amount"].mean() if mask.any() else 0.0
    print(f"accounts:            {toy.params.N}")
    print(f"transactions:        {len(df)}  (illicit-internal: {int(mask.sum())})")
    print(f"illicit accounts:    {len(illicit)}  "
          f"(planted blocks: {toy.params.total_planted})")
    for kind, accts in toy.accounts_by_pattern.items():
        if kind == "honest":
            continue
        tag = "  [DECOY/honest]" if kind == "legit_community" else ""
        print(f"  {kind:<15}: {len(accts):>2} accounts  {accts}{tag}")
    print(f"mean honest amount:  {honest_mean:.2f}")
    print(f"mean illicit amount: {illicit_mean:.2f}")
    if honest_mean:
        print(f"illicit/honest:      {illicit_mean / honest_mean:.1f}x")


if __name__ == "__main__":
    toy = generate(seed=0)
    quick_report(toy)