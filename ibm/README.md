# IBM / AMLSim data (not redistributed)

The IBM AMLSim transaction data used by the real-data generalization test are
**not redistributed** in this package. They can be regenerated from the public
IBM AMLSim benchmark generator (https://github.com/IBM/AMLSim) and placed here
as three CSVs:

```
ibm/
  transactions.csv   # TX_ID, SENDER_ACCOUNT_ID, RECEIVER_ACCOUNT_ID, TX_TYPE,
                     # TX_AMOUNT, TIMESTAMP, IS_FRAUD, ALERT_ID
  accounts.csv       # ACCOUNT_ID, ..., IS_FRAUD, ...
  alerts.csv         # ALERT_ID, ALERT_TYPE, IS_FRAUD, TX_ID,
                     # SENDER_ACCOUNT_ID, RECEIVER_ACCOUNT_ID, ...
```

The windowing parameters used in the paper (t_start=45, t_window=10, k_core=2)
are documented in IBM_REPRODUCE.md and hard-wired as defaults of
`ibm_experiment.py`. Once the CSVs are in place:

```
python ibm_experiment.py --data-dir ibm --out-dir ibm_results \
    --t-start 45 --t-window 10 --backend sa \
    --max-candidates 40 --reads 120 --sweeps 700 --seed 100
```

or simply `python reproduce_all.py --full --only ibm`. The derived aggregate
tables and the figure the paper cites are shipped in `ibm_results/`.
