# IBM / AMLSim real-data generalization test — reproduce

This adds a **real-data generalization test** to the Stage 3 submission. The *same*
hardened pipeline used on synthetic data (flow-aware decomposition → anomaly objective
$\tilde W$ → per-candidate densest-$k$) is pointed, unchanged, at a windowed slice of the
**IBM / AMLSim** transaction set. No core module changes; the work is one loader plus an
experiment harness.

## 0. Data placement

Put the three AMLSim CSVs in an `ibm/` folder at the repo root:

```
ibm/
  transactions.csv   # TX_ID, SENDER_ACCOUNT_ID, RECEIVER_ACCOUNT_ID, TX_TYPE,
                     # TX_AMOUNT, TIMESTAMP, IS_FRAUD, ALERT_ID
  accounts.csv       # ACCOUNT_ID, ..., IS_FRAUD, ...
  alerts.csv         # ALERT_ID, ALERT_TYPE, IS_FRAUD, TX_ID, SENDER_ACCOUNT_ID,
                     # RECEIVER_ACCOUNT_ID, ...
```

The scripts (`ibm_loader.py`, `ibm_experiment.py`) live at the repo root alongside the
other modules (imports are flat, e.g. `from to_network import build_network`).

## 1. Inspect a window (fast, label-free)

```bash
python ibm_loader.py --data-dir ibm --t-start 45 --t-window 10
```

Prints the window summary and the **recall ceiling** — the fraction of in-window fraud
accounts that survived label-free structural denoising. Labels are *never* used to
window or denoise; the ceiling is computed retrospectively.

## 2. Run the full experiment (canonical artifacts)

```bash
python ibm_experiment.py --data-dir ibm --out-dir ibm_results \
    --t-start 45 --t-window 10 --backend sa \
    --max-candidates 40 --reads 120 --sweeps 700 --seed 100
```

Writes to `ibm_results/`:

| file | contents |
|---|---|
| `ibm_results.csv` | matched-budget metrics: density pipeline vs degree control vs FlowScope |
| `ibm_candidate_recall.csv` | candidate-union recall vs alert depth |
| `ibm_alerts.csv` | the ranked alert queue (density pipeline) |
| `fig_ibm_generalization.png` | the two-panel result figure |

For the notebook, copy `fig_ibm_generalization.png` into `figures/` and the three CSVs
into `results/` (the notebook's `show_fig` / `load_results` read from there).

`--backend orbit` is accepted but only works in an ORBIT-enabled environment; the
classical `sa` backend is the default and is all the experiment (and the public demo)
needs.

## 3. Method — the label-mismatch bridge

AMLSim labels **transactions** (`IS_FRAUD`); the pipeline returns **account groups**.
The bridge is explicit:

- **Account label**: illicit iff the account participates in ≥1 fraud transaction in the
  window.
- **Primary metric — laundering-transaction coverage**: fraction of fraud transactions
  with *both* / *≥1* endpoint in a flagged account. This matches the dataset's native
  (transaction-level) label.
- **Secondary metric — account recall** (overall + per typology) and precision.

All scored against the window's **recall ceiling**. Controls run at the *same* flagged-
account budget as the density pipeline, so the comparison is apples-to-apples.

## 4. Window / denoise parameters

| flag | meaning |
|---|---|
| `--t-start`, `--t-window` | contiguous review window `[t_start, t_start+t_window)` on `TIMESTAMP` |
| `--k-core` | structural prune floor (2 = drop pure leaves; label-free) |
| `--max-nodes` | optional safety cap; raises the k-core floor until the graph fits (lowers the ceiling, reported in `meta`) |

The dense anomaly matrix is $N \times N$. At the default window ($N\approx9.5\text{k}$)
the build peaks ≈2.3 GB and takes ~5–25 s; a machine with ≥8 GB is comfortable. Use
`--max-nodes` on tighter memory.

## 5. Findings (default window, t∈[45,55))

- Typologies present in this dataset: **`cycle` and `fan_in` only** — exactly the two
  the synthetic topology breakdown flagged as the density objective's blind spots.
- **Recall ceiling = 1.00**: denoising discarded no fraud account, so any recall gap is
  attributable to the objective/solver on this signal regime, not to preprocessing.
- **No magnitude-based detector clears the smurfing floor.** At a matched 600-account
  budget: density pipeline recall ≈ **0.09**, FlowScope deflation ≈ **0.09**,
  weighted-degree control ≈ **0.21** — all far below the ceiling. Laundering-transaction
  coverage (both endpoints) ≈ **0.01**.
- The launderers move **sub-threshold amounts** (single-digit dollars) inside median-
  ~$150 normal traffic, so every flow-magnitude detector is swamped. The QUBO does not
  beat trivial degree because this window contains **none** of the dense typologies it
  specializes in.

This is the robustness arc completed on real, out-of-distribution data: the experiment
surfaces a genuine limitation **predicted in advance**, motivating the portfolio-plus-
amount-aware-features conclusion rather than a flattering number.

## 6. Demo / ORBIT compliance

The organizers prohibit uploading the ORBIT simulator to a public repo. Nothing here
depends on it: the ORBIT import in `solvers.py` is **lazy** (fires only inside the
`backend="orbit"` branch), so the entire experiment and the public demo run on the
classical Ocean stack (`dimod`, `dwave-samplers`) with ORBIT absent. ORBIT results are
shown only as **pre-computed static artifacts** (the benchmark figures), which is
compliant.
