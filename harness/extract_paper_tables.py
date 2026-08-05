"""Authoritative paper-table extraction for cocotab Tables 2/3/4/6.

Re-aggregates from the raw per-cell results under `cocotab_harness/_results/`
(tables 2/3) and `cocotab_harness/_results_tables/` (tables 4/6), fixing two
bugs in the prior `aggregate.py`:

  1. Table 3 (multiclass) MUST select only the multiclass roster members, not
     union(binary, multiclass). The old `_binned_table(binary_only=False)`
     appended BOTH rosters → binary datasets bled into the multiclass table,
     making tab2.json and tab3.json nearly identical.
  2. Both tables 2/3 need AUC AND ACC per cell; the old aggregator dropped ACC.

Split policy:
  - talent: dataset membership in talent_binclass_120.txt (binary) vs
    multiclass_80.txt (multiclass). Both rosters verified disjoint &
    fully covered (120 + 80 = 200 exactly, which is `len(_results/talent)`).
  - tabarena: split by loading each dataset's meta n_classes via
    `datasets.load` (task_type = multiclass iff n_classes > 2). Cached.
  - Row bin from n_rows: <1K / 1K-10K / 10K-100K / 100K-1000K / (>=1000K).
    TabArena has no 100K-1000K bin in practice; Overall = mean over ALL rows.

Cell value = mean over datasets-in-bin of the AUC (resp. ACC), datasets that
have status==OK only. Missing method cells render as `null` (→ '--' in LaTeX).
Insurance TabPNv3 columns: spec-skip → null (paper decision).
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
os.makedirs(OUT, exist_ok=True)

# `cocotab_harness` is a package dir directly under REPO; to
# `import cocotab_harness...` REPO itself must be on sys.path.
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TR = os.path.join(REPO, "training_result")
BIN_ROSTER = os.path.join(TR, "tabiclv2_ft_talent/talent_binclass_120.txt")
MC_ROSTER = os.path.join(TR, "tabpfnv3_structmask_talent_multiclass/multiclass_80.txt")

BIZ = {"bx_changqi": "Long-Term", "bx_yiliao": "Hospitalization", "bx_chongwu": "Pet-Health"}
METHODS = ("Zero-Shot", "Naive FT", "PEFT", "CoCoTab")
BACKBONES = ("tabicl_v2", "tabpfn_v3")

QUANTILE = 4  # 0.XXXX 4-dp


def _read_roster(path):
    out = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def row_bin(n_rows):
    n = int(n_rows)
    if n < 1000:
        return "<1K"
    if n < 10000:
        return "1K-10K"
    if n < 100000:
        return "10K-100K"
    if n < 1000000:
        return "100K-1000K"
    return ">=1000K"


def load_main():
    """dict[(backbone,family,dataset,method)] = result."""
    d = {}
    for f in glob.glob(os.path.join(RES, "**", "*.json"), recursive=True):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("status") not in ("OK", "SKIPPED"):
            continue
        key = (r.get("backbone"), r.get("family"), r.get("dataset"), r.get("method"))
        d[key] = r
    return d


# ---- n_classes / n_rows cache for family/dataset (from datasets.load meta) ----
_meta_cache = {}


def get_meta(family, ds):
    if (family, ds) not in _meta_cache:
        from cocotab_harness import datasets as D
        try:
            _, _, _, _, m = D.load(family, ds)
            _meta_cache[(family, ds)] = m
        except Exception as e:
            _meta_cache[(family, ds)] = {"n_rows": None, "n_classes": None,
                                         "task_type": None, "_err": str(e)}
    return _meta_cache[(family, ds)]


def mean(vals):
    vals = [v for v in vals if v is not None and v == v]  # drop NaN/None
    if not vals:
        return None
    return round(sum(vals) / len(vals), QUANTILE)


def binned_cells(main, which):
    """which: 'binary' or 'multiclass'. Returns {family:{bin:{bb|method:{auc,acc,n}}}}."""
    bin_set = set(_read_roster(BIN_ROSTER))
    mc_set = set(_read_roster(MC_ROSTER))

    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # fam][bin][bm] = [(auc,acc),...]

    for (bb, fam, ds, m), r in main.items():
        if m not in METHODS or fam not in ("talent", "tabarena"):
            continue
        if r.get("status") != "OK":
            continue

        # classify binary vs multiclass
        if fam == "talent":
            if which == "binary":
                keep = ds in bin_set
            else:
                keep = ds in mc_set
        else:  # tabarena: use n_classes from meta
            meta = get_meta(fam, ds)
            nc = meta.get("n_classes")
            keep = (nc is not None and nc > 2) if which == "multiclass" else (nc is not None and nc <= 2)
        if not keep:
            continue

        n_rows = get_meta(fam, ds).get("n_rows") or r.get("_n_rows") or r.get("n_rows")
        b = row_bin(n_rows) if n_rows else "<unknown>"
        cells[fam][b][f"{bb}|{m}"].append({
            "auc": r.get("auc"), "acc": r.get("acc"), "ds": ds})

    out = {}
    for fam, by_bin in cells.items():
        out[fam] = {}
        # Overall = mean over all datasets in family (within which) regardless of bin
        all_per = defaultdict(list)
        for b, by_bm in by_bin.items():
            cell = {}
            for bm, lst in by_bm.items():
                cell[bm] = {"auc": mean([x["auc"] for x in lst]),
                            "acc": mean([x["acc"] for x in lst]),
                            "n": len(lst)}
                all_per[bm].extend(lst)
            out[fam][b] = cell
        overall = {}
        for bm, lst in all_per.items():
            overall[bm] = {"auc": mean([x["auc"] for x in lst]),
                           "acc": mean([x["acc"] for x in lst]),
                           "n": len(lst)}
        out[fam]["Overall"] = overall
    return out


def build_tab2(main):
    out = binned_cells(main, "binary")
    # insurance block (3 rows x 8 cols, TabPNv3 spec-skip → null)
    rows = {}
    for ds, biz in BIZ.items():
        cells = {}
        for bb in BACKBONES:
            for m in METHODS:
                r = main.get((bb, "insurance", ds, m))
                if bb == "tabpfn_v3":
                    cells[f"{bb}|{m}"] = None  # spec-skip
                elif r and r.get("status") == "OK":
                    cells[f"{bb}|{m}"] = {"auc": round(r.get("auc"), QUANTILE),
                                          "acc": round(r.get("acc"), QUANTILE)}
                else:
                    cells[f"{bb}|{m}"] = None
        rows[biz] = cells
    out["insurance"] = rows
    return out


def build_tab3(main):
    return binned_cells(main, "multiclass")


def build_tab4():
    out = {}
    for f in sorted(glob.glob(os.path.join(RES46, "tab4_*.json"))):
        r = json.load(open(f))
        key = f"{r['biz']}|ctx{r['ctx']}|{r['strategy']}|{r['method']}"
        out[key] = {"status": r.get("status"),
                    "auc": round(r.get("auc"), QUANTILE) if r.get("auc") == r.get("auc") else None,
                    "acc": round(r.get("acc"), QUANTILE) if r.get("acc") == r.get("acc") else None,
                    "ctx": r.get("ctx"), "strategy": r.get("strategy")}
    return out


def build_tab6():
    out = {}
    for f in sorted(glob.glob(os.path.join(RES46, "tab6_*.json"))):
        r = json.load(open(f))
        out[f"{r['backbone']}|{r['method']}"] = {
            "status": r.get("status"),
            "auc": round(r.get("auc"), QUANTILE) if r.get("auc") == r.get("auc") else None,
            "total_time_s": r.get("total_time_s"),
            "train_time_s": r.get("train_time_s"),
            "test_time_s": r.get("test_time_s"),
            "peak_gpu_gb": r.get("peak_gpu_gb"),
            "n_trainable_params": r.get("n_trainable_params"),
        }
    return out


def main():
    m = load_main()
    # warm meta cache for ALL talent+tabarena (single pass) before splitting
    tables = {
        "tab2": build_tab2(m),
        "tab3": build_tab3(m),
        "tab4": build_tab4(),
        "tab6": build_tab6(),
    }
    for name, data in tables.items():
        p = os.path.join(OUT, f"{name}_authoritative.json")
        json.dump(data, open(p, "w"), indent=2, ensure_ascii=False)
        print(f"wrote {p}")

    # quick coverage print
    print("\n=== coverage (n datasets per cell, tab2 binary) ===")
    t2 = tables["tab2"]
    for fam in ("talent", "tabarena"):
        bins = list(t2.get(fam, {}).keys())
        for b in bins:
            d = t2[fam][b]
            line = f"{fam} {b:12s}: " + " ".join(f"{bm}={v['n']}" if v else f"{bm}=∅"
                                                  for bm, v in d.items())
            print(line)
    print("\n=== coverage (tab3 multiclass) ===")
    t3 = tables["tab3"]
    for fam in ("talent", "tabarena"):
        for b, d in t3.get(fam, {}).items():
            print(f"{fam} {b:12s}: " + " ".join(f"{bm}={v['n']}" if v else f"{bm}=∅"
                                                  for bm, v in d.items()))


if __name__ == "__main__":
    main()
