"""Aggregate raw per-cell results into paper-table-ready structures.

Reads `cocotab_harness/_results/` (tables 2/3) + `_results_tables/` (tables 4/6)
and emits one JSON per paper table with cells laid out exactly as the LaTeX tabular,
so a later fill step can drop numbers straight in. This is the "prepare table
results" deliverable (no LaTeX writing, per mandate).

Output: `cocotab_harness/_paper/{tab2,tab3,tab4,tab6}.json`
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
RES = os.path.join(REPO, "cocotab_harness", "_results")
RES46 = os.path.join(REPO, "cocotab_harness", "_results_tables")
OUT = os.path.join(REPO, "cocotab_harness", "_paper")


def _load_main():
    """Return dict[(backbone,family,dataset,method)] = result dict."""
    d = {}
    for f in glob.glob(os.path.join(RES, "**", "*.json"), recursive=True):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("status") not in ("OK", "SKIPPED"):
            continue
        d[(r.get("backbone"), r.get("family"), r.get("dataset"), r.get("method"))] = r
    return d


def _row_bin(n_rows):
    if n_rows is None:
        return None
    n = int(n_rows)
    if n < 1000: return "<1K"
    if n < 10000: return "1K-10K"
    if n < 100000: return "10K-100K"
    if n < 1000000: return "100K-1000K"
    return ">1000K"


def build_tab2(main):
    """Binary table: talent(5 bins) + tabarena(5 bins) + insurance(3 rows)
    × {TabICLv2,TabPNv3} × {ZS,Naive,PEFT,CoCoTab}. TabPNv3×insurance = spec-skip."""
    out = _binned_table(main, binary_only=True)
    # ---- Insurance block: 3 rows (Long-Term=bx_changqi, Hospitalization=bx_yiliao,
    # Pet-Health=bx_chongwu) × 8 cols. The _binned_table helper skips insurance
    # (only talent/tabarena), so emit it here as per-dataset rows keyed by the
    # business label. TabPNv3×insurance is SKIPPED per paper spec (run_one marks
    # those SKIPPED) → the tabpfn_v3 columns simply have no OK result, which shows
    # as a missing column in the cell (the LaTeX fill step renders '--').
    BIZ = {"bx_changqi": "Long-Term", "bx_yiliao": "Hospitalization",
           "bx_chongwu": "Pet-Health"}
    METHODS = ("Zero-Shot", "Naive FT", "PEFT", "CoCoTab")
    BACKBONES = ("tabicl_v2", "tabpfn_v3")
    rows = {}
    for ds, biz in BIZ.items():
        cells = {}
        for bb in BACKBONES:
            for m in METHODS:
                r = main.get((bb, "insurance", ds, m))
                if r and r.get("status") == "OK":
                    cells[f"{bb}|{m}"] = r.get("auc")
                else:
                    cells[f"{bb}|{m}"] = None  # None = missing (TabPNv3×insurance = spec-skip)
        rows[biz] = cells
    out["insurance"] = rows
    return out


def build_tab3(main):
    """Multiclass table: talent(5 bins) + tabarena(4 bins, no 100K-1000K)
    × {TabICLv2,TabPNv3} × {ZS,Naive,PEFT,CoCoTab}."""
    return _binned_table(main, binary_only=False)


def _binned_table(main, binary_only):
    """Aggregate AUC by (group, bin) × (backbone, method), mean over datasets in bin."""
    import statistics
    from cocotab_harness import datasets
    rosters = {}
    rosters["talent"] = datasets.talent_binary_roster() + (
        [] if binary_only else datasets.talent_multiclass_roster())
    rosters["tabarena"] = datasets.tabarena_roster()
    # n_rows per dataset (from result files or roster info)
    cells = defaultdict(lambda: defaultdict(list))  # (group,bin)[(bb,method)] = [auc,...]
    for (bb, fam, ds, m), r in main.items():
        if m not in ("Zero-Shot", "Naive FT", "PEFT", "CoCoTab"):
            continue
        if fam not in ("talent", "tabarena"):
            continue
        if r.get("status") != "OK":
            continue
        n_rows = r.get("_n_rows") or r.get("n_rows")
        # try info fallback
        if n_rows is None:
            try:
                from cocotab_harness import datasets as D
                _, _, _, _, meta = D.load(fam, ds)
                n_rows = meta["n_rows"]
            except Exception:
                n_rows = None
        b = _row_bin(n_rows)
        cells[(fam, b)][(bb, m)].append(r.get("auc"))
    out = {}
    for (fam, b), by_bm in sorted(cells.items(), key=lambda x: (x[0][0], x[0][1] or "")):
        if b is None:
            continue
        out.setdefault(fam, {})[b] = {
            f"{bb}|{m}": round(sum(vv for vv in v if vv is not None and vv == vv) / max(1, sum(1 for vv in v if vv is not None and vv == vv)), 4)
            if any(vv is not None and vv == vv for vv in v) else None
            for (bb, m), v in by_bm.items()
        }
    return out


def build_tab4():
    """Tab4 robustness: read _results_tables/tab4_*.json."""
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(RES46, "tab4_*.json")):
        r = json.load(open(f))
        key = f"{r['biz']}|ctx{r['ctx']}|{r['strategy']}|{r['method']}"
        out[key] = {"status": r.get("status"), "auc": r.get("auc"),
                    "ctx": r.get("ctx"), "strategy": r.get("strategy")}
    return dict(out)


def build_tab6():
    """Tab6 efficiency: read _results_tables/tab6_*.json."""
    out = {}
    for f in glob.glob(os.path.join(RES46, "tab6_*.json")):
        r = json.load(open(f))
        out[f"{r['backbone']}|{r['method']}"] = {
            "status": r.get("status"), "auc": r.get("auc"),
            "total_time_s": r.get("total_time_s"),
            "train_time_s": r.get("train_time_s"),
            "test_time_s": r.get("test_time_s"),
            "peak_gpu_gb": r.get("peak_gpu_gb"),
            "n_trainable_params": r.get("n_trainable_params"),
        }
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    m = _load_main()
    tables = {
        "tab2": build_tab2(m),
        "tab3": build_tab3(m),
        "tab4": build_tab4(),
        "tab6": build_tab6(),
    }
    for name, data in tables.items():
        p = os.path.join(OUT, f"{name}.json")
        json.dump(data, open(p, "w"), indent=2, ensure_ascii=False)
        print(f"wrote {p} ({len(data) if isinstance(data, dict) else len(data)} entries)")


if __name__ == "__main__":
    main()