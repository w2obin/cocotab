#!/usr/bin/env python3
"""Progress monitor for the CoCoTab harness.

Scans `cocotab_harness/_results/` and prints a coverage table by
(backbone, family, method) plus a count of OK / FAILED / SKIPPED / pending.
Run anytime; cheap.
"""
from __future__ import annotations

import collections
import json
import os
import sys

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
RESULTS = os.path.join(REPO, "cocotab_harness", "_results")
sys.path.insert(0, REPO)
from cocotab_harness import datasets
from cocotab_harness.orchestrator import build_job_list, TABLE_FAMILIES

METHODS = ["Zero-Shot", "Naive FT", "PEFT", "CoCoTab"]


def main():
    # build the full expected job set
    expected = {}
    talent = datasets.talent_binary_roster() + datasets.talent_multiclass_roster()
    tabarena = datasets.tabarena_roster()
    insurance = datasets.INSURANCE_DATASETS
    for fam, dslist in [("talent", talent), ("tabarena", tabarena), ("insurance", insurance)]:
        for bb in TABLE_FAMILIES[fam]:
            for ds in dslist:
                for m in METHODS:
                    expected[(bb, fam, ds, m)] = None

    # read actual results
    by_key = collections.Counter()
    sample_aucs = {}
    if os.path.isdir(RESULTS):
        for bb in os.listdir(RESULTS):
            bdir = os.path.join(RESULTS, bb)
            if not os.path.isdir(bdir):
                continue
            for fam in os.listdir(bdir):
                fdir = os.path.join(bdir, fam)
                if not os.path.isdir(fdir):
                    continue
                for fn in os.listdir(fdir):
                    if not fn.endswith(".json"):
                        continue
                    # <dataset>__<method>.json   (method spaces->_)
                    stem = fn[:-5]
                    # split on last __
                    idx = stem.rfind("__")
                    if idx < 0:
                        continue
                    ds = stem[:idx]
                    method_token = stem[idx + 2:]
                    method = method_token.replace("_", " ")
                    with open(os.path.join(fdir, fn)) as f:
                        try:
                            d = json.load(f)
                        except Exception:
                            continue
                    status = d.get("status", "?")
                    key = (bb, fam, ds, method)
                    if key in expected:
                        by_key[(key, status)] += 1
                        if status == "OK" and "auc" in d:
                            sample_aucs[key] = d["auc"]

    # print coverage by (backbone, family, method)
    print(f"{'backbone':<11}{'family':<10}{'method':<10}{'OK':>5}{'FAIL':>6}{'SKIP':>6}{'pend':>6}{'total':>6}{'meanAUC':>9}")
    print("-" * 75)
    grand_ok = grand_fail = grand_skip = grand_total = 0
    for fam in ["talent", "tabarena", "insurance"]:
        for bb in TABLE_FAMILIES[fam]:
            for m in METHODS:
                total = sum(1 for (b, f, ds, mm) in expected if b == bb and f == fam and mm == m)
                if total == 0:
                    continue
                ok = by_key.get(((bb, fam, None, m) if False else (bb, fam, "__all__", m)), 0)
                # count properly
                ok = fail = skip = 0
                aucs = []
                for (b, f, ds, mm), st in by_key:
                    if b == bb and f == fam and mm == m:
                        if st == "OK":
                            ok += 1
                            aucs.append(sample_aucs.get((b, f, ds, mm)))
                        elif st == "FAILED":
                            fail += 1
                        elif st == "SKIPPED":
                            skip += 1
                pend = total - ok - fail - skip
                valid_aucs = [a for a in aucs if a is not None]
                mean_auc = sum(valid_aucs) / len(valid_aucs) if valid_aucs else float("nan")
                print(f"{bb:<11}{fam:<10}{m:<10}{ok:>5}{fail:>6}{skip:>6}{pend:>6}{total:>6}{mean_auc:>9.4f}")
                grand_ok += ok; grand_fail += fail; grand_skip += skip; grand_total += total
    print("-" * 75)
    print(f"TOTAL OK={grand_ok} FAIL={grand_fail} SKIP={grand_skip} "
          f"PENDING={grand_total - grand_ok - grand_fail - grand_skip} / {grand_total}")


if __name__ == "__main__":
    main()
