"""TabPNv3 method wrappers for the unified CoCoTab harness.

Thin wrappers around the existing `tabtune/TabTune-main` kernels. The wrappers
enforce the unified protocol:
  - balanced_sample to ``ctx`` rows BEFORE handing data to the kernel
  - inference n_estimators = 4 (kernel default is 1)
  - V3 model pinning (avoid silent V2.5 fallback)
  - OOM-aware ctx handled at the harness layer (see oom_probe), so the kernels'
    internal per-method halving is left as a safety net, not the fairness driver

Every wrapper returns a dict:
    {auc, acc, proba, elapsed_s, n_estimators, ctx, method}

The kernels live in `tabtune/TabTune-main`; we import them by absolute path and
mutate their module-level config constants (N_ESTIMATORS, DEVICE) before calling,
which is exactly how the existing launchers drive them.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

from .. import sampling

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
TABTUNE = os.path.join(REPO, "tabtune/TabTune-main")
if TABTUNE not in sys.path:
    sys.path.insert(0, TABTUNE)

# Prior resolution for TabPNv3 CoCoTab (structmask). The priors are pre-built
# block-S .pt files keyed by dataset name. Talent-binary names live under
# priors/talent/, multiclass names under priors/talent_multiclass/; the two
# name sets are disjoint, so we just probe both.
PRIOR_DIRS = [
    os.path.join(REPO, "priors", "talent"),
    os.path.join(REPO, "priors", "talent_multiclass"),
    os.path.join(REPO, "grouping", "tabarena"),  # tabarena priors live here (34 .pt)
    os.path.join(REPO, "priors", "tabarena"),
]


def resolve_prior(dataset_name: str) -> Optional[str]:
    for d in PRIOR_DIRS:
        p = os.path.join(d, f"{dataset_name}.pt")
        if os.path.exists(p):
            return p
    return None

# lazy imports — the kernels pull torch/heavy deps at import time
_FT = None      # eval_tabpfnv3_talent_ft
_STRUCT = None  # eval_tabpfnv3_talent_structmask_ft
_BX = None      # eval_tabpfnv3_bx_structmask_ft


def _ft():
    global _FT
    if _FT is None:
        import eval_tabpfnv3_talent_ft as m
        _FT = m
    return _FT


def _struct():
    global _STRUCT
    if _STRUCT is None:
        import eval_tabpfnv3_talent_structmask_ft as m
        _STRUCT = m
    return _STRUCT


def _bx():
    global _BX
    if _BX is None:
        import eval_tabpfnv3_bx_structmask_ft as m
        _BX = m
    return _BX


# --- metrics ----------------------------------------------------------------
def _metrics(y_test, proba, n_classes):
    if n_classes > 2:
        try:
            auc = float(roc_auc_score(y_test, proba, multi_class="ovr",
                                      average="macro", labels=list(range(n_classes))))
        except ValueError:
            auc = float("nan")
        pred = proba.argmax(axis=1)
    else:
        try:
            auc = float(roc_auc_score(y_test, proba[:, 1]))
        except ValueError:
            auc = float("nan")
        pred = (proba[:, 1] >= 0.5).astype(int)
    acc = float(accuracy_score(y_test, pred))
    return auc, acc


# --- shared config applier --------------------------------------------------
def _apply_kernel_config(seed: int, device: str, n_estimators: int):
    """Set module globals the kernels read at call time."""
    m = _ft()
    m.N_ESTIMATORS = n_estimators
    m.SEED_NUM = seed
    m.DEVICE = device
    # structmask module reads CKPT/CKPT_MULTICLASS/MAX from itself; mirror seed
    s = _struct()
    # structmask reuses _ft constants via `import eval_tabpfnv3_talent_ft as host`
    # so setting _ft.N_ESTIMATORS propagates where it does `host.N_ESTIMATORS`.


def _result(method, auc, acc, proba, elapsed, ctx, n_estimators, **extra):
    return dict(method=method, auc=auc, acc=acc, proba=None,  # drop proba to keep json small
                elapsed_s=elapsed, ctx=ctx, n_estimators=n_estimators, **extra)


# --- the four methods -------------------------------------------------------
def zeroshot(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
             seed=0, device="cuda:0", balanced=True):
    _apply_kernel_config(seed, device, n_estimators)
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    m = _ft()
    t0 = time.time()
    proba = m.run_zeroshot(X_train, y_train, X_test, y_test, seed)
    elapsed = time.time() - t0
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    return _result("Zero-Shot", auc, acc, proba, elapsed, ctx, n_estimators)


def naive_ft(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
             seed=0, device="cuda:0", balanced=True, epochs=None):
    _apply_kernel_config(seed, device, n_estimators)
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    m = _ft()
    if epochs is not None:
        m.NATIVE_EPOCHS = epochs
    t0 = time.time()
    proba = m.run_finetune_native(X_train, y_train, X_test, y_test, seed)
    elapsed = time.time() - t0
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    return _result("Naive FT", auc, acc, proba, elapsed, ctx, n_estimators)


def peft(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
         seed=0, device="cuda:0", balanced=True, epochs=None):
    _apply_kernel_config(seed, device, n_estimators)
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    m = _ft()
    if epochs is not None:
        m.PEFT_EPOCHS = epochs
    # the kernel also re-truncates internally with rng.choice to fit_max_size;
    # since we already capped to ctx<=10000, the internal truncation is a no-op
    # for ctx<=10000 and only matters as the OOM-halving safety net.
    t0 = time.time()
    proba = m.run_finetune_peft(X_train, y_train, X_test, y_test, seed)
    elapsed = time.time() - t0
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    return _result("PEFT", auc, acc, proba, elapsed, ctx, n_estimators)


def cocotab(X_train, y_train, X_test, y_test, meta, *, ctx=10000, n_estimators=4,
             seed=0, device="cuda:0", balanced=True, prior_path=None,
             dataset_name=None,
             cocotab_hparams: Optional[dict] = None, epochs=None):
    """CoCoTab = structmask_peft_tm. CoCoTab hyperparams come from per-dataset tuning;
    defaults mirror the prior best (add_raw, edim=32, topk=3, λ_schedule warmup,
    λ_max=0.01, tau=0.5, warmup_frac=0.5)."""
    if prior_path is None and dataset_name is not None:
        prior_path = resolve_prior(dataset_name)
    if prior_path is None:
        raise FileNotFoundError(
            f"No prior .pt for dataset={dataset_name!r}; searched {PRIOR_DIRS}. "
            "Build it first with `python -m tabtune.models.tabpfnv3.finetuning.build_prior`.")
    _apply_kernel_config(seed, device, n_estimators)
    if balanced and len(y_train) > ctx:
        X_train, y_train = sampling.balanced_sample(X_train, y_train, ctx, seed=seed)
    s = _struct()
    hp = dict(
        mask_type="add_raw", lambda_max=0.01, lambda_schedule="warmup",
        warmup_frac=0.5, tau=0.5, mask_embed_dim=32, mask_topk=3,
        epochs=epochs or 30, trainable_mask=True, struct_anchor="stage1",
        mask_warmup_epochs=0,
    )
    if cocotab_hparams:
        hp.update(cocotab_hparams)
    if epochs is not None:
        hp["epochs"] = epochs
    info = {"n_classes": meta["n_classes"], "n_features": meta["n_features"],
            "n_rows": meta["n_rows"]}
    t0 = time.time()
    proba = s.run_structmask_peft(
        X_train, y_train, X_test, y_test, info, seed,
        prior_path=prior_path, prior_dir=False, **hp,
    )
    elapsed = time.time() - t0
    auc, acc = _metrics(y_test, proba, meta["n_classes"])
    return _result("CoCoTab", auc, acc, proba, elapsed, ctx, n_estimators, hparams=hp)


def run(method, X_train, y_train, X_test, y_test, meta, **kw):
    dispatch = {
        "Zero-Shot": zeroshot, "Naive FT": naive_ft, "PEFT": peft,
        "CoCoTab": cocotab,
    }
    if method not in dispatch:
        raise ValueError(f"unknown method: {method}")
    return dispatch[method](X_train, y_train, X_test, y_test, meta, **kw)
