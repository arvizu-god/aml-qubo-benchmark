"""Display names and colours for every figure of the paper (reviewer C8).

Purpose
-------
One name per concept. Figure scripts take method and typology display names
(and the per-method colours) from this module only. CSV keys and column names
stay machine keys; these dictionaries map keys to the strings printed in
labels, legends and ticks.

Contents
--------
METHOD_LABELS      synthetic-benchmark method key -> display name
METHOD_COLORS      method key -> colour (a method has one colour in every figure)
TYPOLOGY_LABELS    typology key -> display name. Reuses
                   topology_breakdown.TYPOLOGY_LABELS (not duplicated) and adds
                   the "honest" key used by data_generator.pattern_of.
AMLSIM_METHOD_LABELS    `method` key in ibm_results*.csv -> display name
AMLSIM_TYPOLOGY_LABELS  AMLSim typology key (recall_<key> columns) -> display name

No inputs or outputs; import only.  Smoke check: python labels.py
"""
from __future__ import annotations

from topology_breakdown import TYPOLOGY_LABELS as _TB_TYPOLOGY_LABELS

METHOD_LABELS = {"flowscope": "FlowScope", "topk_degree": "Top-$k$ degree",
                 "greedy": "Greedy", "local_search": "Local search",
                 "milp": "MILP", "sa": "SA"}
METHOD_COLORS = {"flowscope": "#2a78d6", "greedy": "#eb6834",
                 "local_search": "#1baf7a", "milp": "#eda100", "sa": "#e87ba4",
                 "topk_degree": "#6250d6"}

TYPOLOGY_LABELS = {**_TB_TYPOLOGY_LABELS, "honest": "honest background"}

AMLSIM_METHOD_LABELS = {"density pipeline (QUBO)": "density pipeline (SA)",
                        "weighted-degree (control)": "Top-$k$ degree",
                        "FlowScope deflation": "FlowScope deflation"}
AMLSIM_TYPOLOGY_LABELS = {"cycle": "AMLSim cycle", "fan_in": "AMLSim fan-in"}

if __name__ == "__main__":
    for name in ("METHOD_LABELS", "TYPOLOGY_LABELS", "AMLSIM_METHOD_LABELS",
                 "AMLSIM_TYPOLOGY_LABELS"):
        print(name)
        for k, v in globals()[name].items():
            print(f"  {k:<28} {v}")
