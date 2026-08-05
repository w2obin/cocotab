"""cocotab_harness — unified experiment harness for the CoCoTab paper.

Two backbones (tabicl_v2, tabpfn_v3) × four methods (Zero-Shot, Naive FT,
PEFT, CoCoTab) under a single protocol: ctx=10000 balanced sampling, inference
n_estimators=4, OOM-aware uniform ctx downscale for fairness.
"""
