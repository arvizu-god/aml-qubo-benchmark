# Hybrid pipeline: decomposition + ranked analyst alerts

The end-to-end library path reused by the notebook and any demo:

```
transactions -> G (to_network) -> G' (graph) -> anomaly objective W~ (anomaly)
            -> flow-aware candidates (candidates.seed_and_expand)
            -> per-candidate QUBO -> solver (solvers / calibrate_solver)
            -> inclusion-frequency confidence + alternative ring (confidence)
            -> ranked alerts with evidence bundles (pipeline.run_pipeline)
```

`pipeline.run_pipeline(...)` is the single entry point. It returns
`{prepared, candidates, alerts}`, where each alert carries an evidence bundle: accounts,
inferred source/middle/destination roles, block in/out/internal volume and retention
ratio, per-account confidence, the heaviest "why selected" anomaly pairs, an alternative
near-optimal ring, and a typology guess.

Seed-and-expand (not community detection) is used for candidate generation: a modularity
optimiser splits the bipartite / star / chain structures we hunt, whereas growing each
candidate around a high weighted-degree seed keeps a laundering block intact and inside
the solver's feasible size regime.

## Reproduce
```
python run_pipeline_demo.py validity --nseeds 20
python run_pipeline_demo.py alerts sa     --seed 100 --reads 400 --sweeps 2500
```

The `alerts orbit` and `--orbit` variants below require the proprietary ORBIT
backend, which is not part of this public package; all imports are lazy, so
everything else runs without it.

```
python run_pipeline_demo.py alerts orbit  --seed 100 --reads 300 --sweeps 2000 --n-replicas 8
```

## Verify
```
python verify_pipeline.py            # classical
python verify_pipeline.py --orbit    # include ORBIT (requires the private backend)
```

The asserted property is decomposition validity (union recall == 1.0 for every illicit
typology); downstream per-candidate solver recall is reported, not asserted.
