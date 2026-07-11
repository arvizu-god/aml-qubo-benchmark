"""Disjoint seed pools so tuning never leaks into evaluation.

TUNING_SEEDS : seeds for sweeps / calibration only.
TEST_SEEDS   : seeds for evaluation / benchmarking only (>=20 seeds).
The two ranges are asserted disjoint at import.
"""
TUNING_SEEDS = range(0, 8)        # sweeps / calibration only
TEST_SEEDS   = range(100, 120)    # evaluation / benchmark only (20 seeds)
assert set(TUNING_SEEDS).isdisjoint(TEST_SEEDS), "tuning/test seeds overlap"