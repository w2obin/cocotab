"""Unified 3-family dataset loader for the CoCoTab harness.

Returns ONE consistent shape for talent / tabarena / insurance(bx):

    load(family, name) -> (X_train, y_train, X_test, y_test, meta)

where ``meta`` always has keys:
    family, name, n_rows, n_features, n_classes, task_type, source, tags

Implementation reuses the existing per-family loaders rather than re-parsing
raw files, so behaviour stays identical to the prior experiments:
  - talent  : via `tabicl_unified_eval/load.py` (skips the built-in val split)
  - tabarena : via `eval_tabpfnv3_tabarena_ft.load_tabarena_dataset` (80/20 strat)
  - bx      : via `biz_benchmark.datasets.load` (pre-split insurance CSVs)

All paths are resolved lazily inside the loaders so this module imports cleanly
without the sibling trees on sys.path.
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np

# --- canonical roster paths -------------------------------------------------
REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
TR = os.path.join(REPO, "training_result")
TAL = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval"

ROSTER_TALENT_BIN = os.path.join(TR, "tabiclv2_ft_talent/talent_binclass_120.txt")
ROSTER_TALENT_MC = os.path.join(TR, "tabpfnv3_structmask_talent_multiclass/multiclass_80.txt")
ROSTER_TABARENA = os.path.join(TR, "tabpfnv3_structmask_tabarena/tabarena34.txt")

# insurance business-name mapping (experiment_plan.json authoritative):
# changqi=Long-Term, chongwu=Hospitalization, yiliao=Pet-Health, yiwai=accident
INSURANCE_DATASETS = ["bx_changqi", "bx_chongwu", "bx_yiliao"]
INSURANCE_BIZ = {"bx_changqi": "Long-Term", "bx_chongwu": "Pet-Health",
                 "bx_yiliao": "Hospitalization", "bx_yiwai": "accident"}


# --- roster helpers ---------------------------------------------------------
def read_roster(path: str) -> list:
    names = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                names.append(s)
    return names


def talent_binary_roster() -> list:
    return read_roster(ROSTER_TALENT_BIN)


def talent_multiclass_roster() -> list:
    return read_roster(ROSTER_TALENT_MC)


def tabarena_roster() -> list:
    return read_roster(ROSTER_TABARENA)


# --- the unified entry point -----------------------------------------------
def load(family: str, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load a dataset and return a uniform 5-tuple + meta dict."""
    if family == "talent":
        X_tr, y_tr, X_te, y_te, m = _load_talent(name)
    elif family == "tabarena":
        X_tr, y_tr, X_te, y_te, m = _load_tabarena(name)
    elif family == "insurance":
        X_tr, y_tr, X_te, y_te, m = _load_insurance(name)
    else:
        raise ValueError(f"unknown family: {family}")
    # Uniform NaN/inf imputation (median fit on train). talent/bx loaders already
    # impute, but tabarena's does NOT — and TabICLv2 rejects NaN inputs. Applying
    # here is idempotent and guarantees all families are NaN-free.
    X_tr, X_te = _impute(X_tr, X_te)
    return X_tr, y_tr, X_te, y_te, m


def _impute(X_tr, X_te):
    has_bad = (np.isnan(X_tr).any() or np.isinf(X_tr).any()
               or np.isnan(X_te).any() or np.isinf(X_te).any())
    if not has_bad:
        return X_tr, X_te
    from sklearn.impute import SimpleImputer
    X_tr = np.where(np.isinf(X_tr), np.nan, X_tr).astype(np.float32)
    X_te = np.where(np.isinf(X_te), np.nan, X_te).astype(np.float32)
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(X_tr).astype(np.float32)
    X_te = imp.transform(X_te).astype(np.float32)
    return np.nan_to_num(X_tr, nan=0.0).astype(np.float32), \
           np.nan_to_num(X_te, nan=0.0).astype(np.float32)


def _meta(family, name, X_tr, y_tr, X_te, y_te, n_classes, task_type=None, source="", tags=None):
    n_classes = int(n_classes)
    if task_type is None:
        task_type = "multiclass" if n_classes > 2 else "binclass"
    return {
        "family": family,
        "name": name,
        "n_rows": int(len(y_tr) + len(y_te)),
        "n_features": int(X_tr.shape[1]),
        "n_classes": n_classes,
        "task_type": task_type,
        "source": source,
        "tags": tags or [],
    }


def _load_talent(name: str):
    if TAL not in sys.path:
        sys.path.insert(0, TAL)
    import load as _L  # tabicl_unified_eval/load.py
    X_tr, y_tr, X_te, y_te, meta = _L.load(name)
    return X_tr, y_tr, X_te, y_te, _meta(
        "talent", name, X_tr, y_tr, X_te, y_te, meta["n_classes"], source=meta.get("source", "talent")
    )


def _load_tabarena(name: str):
    td = os.path.join(REPO, "tabtune/TabTune-main")
    if td not in sys.path:
        sys.path.insert(0, td)
    import eval_tabpfnv3_tabarena_ft as _K  # provides load_tabarena_dataset
    # returns a 7-tuple (X_tr, y_tr, X_tr_full, y_tr_full, X_te, y_te, info)
    res = _K.load_tabarena_dataset(name)
    X_tr, y_tr = res[0], res[1]
    X_te, y_te = res[4], res[5]
    info = res[6]
    return X_tr, y_tr, X_te, y_te, _meta(
        "tabarena", name, X_tr, y_tr, X_te, y_te, info["n_classes"], source="tabarena"
    )


def _load_insurance(name: str):
    # Use the tabicl_unified_eval loader for bx (it has _load_bx). We deliberately
    # do NOT use biz_benchmark/datasets.load here, because biz_benchmark vendors an
    # OLD `tabicl` package (TALENT/model/lib/tabicl) that pollutes sys.modules and
    # makes the pip `tabicl` TabICLClassifier fail with `num_quantiles` errors.
    if TAL not in sys.path:
        sys.path.insert(0, TAL)
    import load as _L
    X_tr, y_tr, X_te, y_te, meta = _L.load(name)
    return X_tr, y_tr, X_te, y_te, _meta(
        "insurance", name, X_tr, y_tr, X_te, y_te, meta["n_classes"], source="bx",
        tags=[INSURANCE_BIZ.get(name, "")],
    )
