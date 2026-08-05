"""Table 4 (robustness) and Table 6 (efficiency) job definitions for the CoCoTab harness.

These tables are NOT in the main `build_job_list` (they have a different shape:
varying ctx + strategy for Tab4, and timing/param-counting for Tab6). This module
generates their job lists and a dedicated runner.

Table 4 — tab:robustness ("context choice"):
  rows      : LongTerm(changqi) × {2K,5K,10K}  +  Hospi(chongwu) × {2K,5K,10K}
  columns   : {Random, Balanced} × {Zero-Shot, Naive FT, CoCoTab}   (no PEFT)
  backbones : tabicl_v2, tabpfn_v3   (both, per mandate)
  Note: Random × CoCoTab cells are expected to OOM on 632-feat struct → recorded OOM.

Table 6 — tab:efficiency (Long-Term ctx2k):
  rows      : {Zero-Shot, Naive FT, PEFT, CoCoTab}
  columns   : TrainTime, TestTime, #TrainableParams, GPUOccupation, AUC
  backbones : tabicl_v2, tabpfn_v3
  Recorded via a timing wrapper reusing efficiency_timing_bx primitives +
  param count (sum p.numel() for p.requires_grad).
"""
from __future__ import annotations

import os

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"

# Robustness: dataset × ctx × strategy × method × backbone
TAB4_DATASETS = {  # family, dataset, biz label
    "Long-Term": ("insurance", "bx_changqi"),
    "Hospi": ("insurance", "bx_chongwu"),
}
TAB4_CTX = [2000, 5000, 10000]
TAB4_STRATEGIES = ["random", "balanced"]
TAB4_METHODS = ["Zero-Shot", "Naive FT", "CoCoTab"]  # no PEFT in robustness table
TAB4_BACKBONES = ["tabicl_v2", "tabpfn_v3"]

# Efficiency: dataset(bx_changqi) ctx2k × method × backbone
TAB6_DATASET = ("insurance", "bx_changqi")
TAB6_CTX = 2000
TAB6_METHODS = ["Zero-Shot", "Naive FT", "PEFT", "CoCoTab"]
TAB6_BACKBONES = ["tabicl_v2", "tabpfn_v3"]


def build_tab4_jobs():
    """Each job: {table:'tab4', backbone, dataset, ctx, strategy, method}."""
    jobs = []
    for biz, (fam, ds) in TAB4_DATASETS.items():
        for bb in TAB4_BACKBONES:
            # tabpfn_v3 × insurance is skipped per spec → only tabicl_v2 for robustness
            if bb == "tabpfn_v3" and fam == "insurance":
                continue
            for ctx in TAB4_CTX:
                for strat in TAB4_STRATEGIES:
                    for m in TAB4_METHODS:
                        jobs.append(dict(table="tab4", backbone=bb, family=fam,
                                         dataset=ds, biz=biz, ctx=ctx,
                                         strategy=strat, method=m))
    return jobs


def build_tab6_jobs():
    """Each job: {table:'tab6', backbone, dataset, ctx, method}."""
    jobs = []
    fam, ds = TAB6_DATASET
    for bb in TAB6_BACKBONES:
        if bb == "tabpfn_v3" and fam == "insurance":
            continue
        for m in TAB6_METHODS:
            jobs.append(dict(table="tab6", backbone=bb, family=fam,
                             dataset=ds, ctx=TAB6_CTX, method=m))
    return jobs


if __name__ == "__main__":
    t4 = build_tab4_jobs()
    t6 = build_tab6_jobs()
    print(f"Tab4 jobs: {len(t4)} (tabicl_v2 only, since tabpfn_v3×insurance skipped)")
    # breakdown
    import collections
    c4 = collections.Counter((j["backbone"], j["biz"]) for j in t4)
    for k, v in sorted(c4.items()):
        print(f"  {k}: {v}")
    print(f"Tab6 jobs: {len(t6)}")
    for j in t6:
        print(f"  {j['backbone']}/{j['dataset']}/{j['method']}")