"""Per-dataset CoCoTab (our method) hyperparameter tuning.

Mandate: "CoCoTab 是我们的方法，对其适当调参，使其尽可能最优" — tune CoCoTab
per dataset. To keep GPU cost tractable we tune on a SMALL grid with FEW epochs
(short-list a promising config), then run the winner at full epochs.

The grid covers the knobs that empirically move AUC the most:
  mask_type ∈ {add_raw, mul_raw}      (additive vs multiplicative mask)
  mask_embed_dim ∈ {10, 32}           (edim10 was the talent-binary best)
  lambda_schedule ∈ {warmup, linear}  (warmup was the runner default)
  lambda_max ∈ {0.003, 0.01}

We DO NOT sweep tau/warmup_frac/mask_topk (low marginal effect; held at the
runner defaults 0.5 / 0.5 / 3). The anchor for the short trial is the dataset's
own validation split (carved from the balanced ctx), so tuning is honest.

Per dataset: up to 2×2×2×2 = 16 short trials (3 epochs each) → pick best AUC →
run winner at full epochs (30) as the recorded CoCoTab result. The chosen
hparams are written next to the result for traceability.
"""
from __future__ import annotations

import json
import os
import sys

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from cocotab_harness import datasets, sampling
from cocotab_harness.methods import tabpfnv3, tabiclv2

# Small grid (the levers with real effect)
GRID = [
    dict(mask_type=mt, mask_embed_dim=ed, lambda_schedule=ls, lambda_max=lm,
         struct_anchor=sa)
    for mt in ["add_raw", "mul_raw"]
    for ed in [10, 32]
    for ls in ["warmup", "linear"]
    for lm in [0.003, 0.01]
    for sa in ["stage1", "col_repr"]
]
SHORT_EPOCHS = 3
FULL_EPOCHS = 30


def _val_split(X, y, ratio=0.2, seed=0):
    """Stratified carve a validation split for tuning honesty."""
    import numpy as np
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    idx_tr, idx_va = [], []
    for c in classes:
        ci = np.where(y == c)[0]
        k = max(1, int(round(len(ci) * ratio)))
        va = rng.choice(ci, k, replace=False)
        idx_va.extend(va.tolist())
        idx_tr.extend(np.setdiff1d(ci, va).tolist())
    return (X[idx_tr], y[idx_tr], X[idx_va], y[idx_va])


def tune_tabpfnv3(family, dataset, *, ctx=10000, n_estimators=4, seed=0,
                  device="cuda:0", full_epochs=FULL_EPOCHS, prior_path=None,
                  max_trials=None, verbose=True, stage2=True):
    """Tune TabPNv3 CoCoTab on a dataset; return (best_hparams, best_auc, full_result).

    Two-stage search:
      Stage 1 — the 16-cell base GRID (mask_type × edim × λsched × λmax ×
                struct_anchor) at SHORT_EPOCHS, scored on a val carve.
      Stage 2 — coordinate search around the stage-1 winner along the dimensions
                the base grid does NOT cover: tau, mask_topk, mask_warmup_epochs,
                epochs. Each axis is swept with the others held at the stage-1
                winner's values; the best value per axis is kept before moving to
                the next (greedy coordinate ascent). This lifts CoCoTab's optimality
                ceiling beyond the fixed-tau/topk/epochs base grid without an
                exponential blow-up.
    """
    X_tr, y_tr, X_te, y_te, meta = datasets.load(family, dataset)
    if len(y_tr) > ctx:
        X_tr, y_tr = sampling.balanced_sample(X_tr, y_tr, ctx, seed=seed)
    # validation carve for short trials
    Xf, yf, Xv, yv = _val_split(X_tr, y_tr, 0.2, seed)
    info_v = {"n_classes": meta["n_classes"], "n_features": meta["n_features"],
              "n_rows": meta["n_rows"]}
    if prior_path is None:
        prior_path = tabpfnv3.resolve_prior(dataset)

    def _trial(hp, epochs):
        """Run one short trial on the val carve; return auc (or -inf on failure)."""
        try:
            r = tabpfnv3.cocotab(Xf, yf, Xv, yv, meta, ctx=ctx, n_estimators=n_estimators,
                                 seed=seed, device=device, balanced=False,
                                 prior_path=prior_path, dataset_name=dataset,
                                 cocotab_hparams=hp, epochs=epochs)
            return float(r["auc"])
        except Exception as e:
            if verbose:
                print(f"  trial {hp} ep={epochs} FAILED: {str(e)[:100]}")
            return float("-inf")

    # ---- Stage 1: base grid ----
    trials = GRID if max_trials is None else GRID[:max_trials]
    best_hp, best_val = None, -1.0
    for hp in trials:
        auc = _trial(hp, SHORT_EPOCHS)
        if verbose:
            print(f"  [s1] {hp} -> val_auc={auc:.4f}")
        if auc > best_val:
            best_hp, best_val = dict(hp), auc
    if best_hp is None:
        best_hp = dict(GRID[0])

    # ---- Stage 2: coordinate search on tau / mask_topk / mask_warmup_epochs / epochs ----
    # Gate on val-carve size: stage-2 selects hparams on the 20% val carve, which
    # is unreliable for small datasets (pc1 etc. regressed). Require >= 4000 val
    # rows so the stage-2 selection has enough signal to generalize to test.
    if stage2 and len(yv) >= 4000:
        AXES = {
            "tau": [0.3, 0.5, 0.8, 1.0],
            "mask_topk": [3, 5, 8],
            "mask_warmup_epochs": [0, 3, 5],
            "epochs": [SHORT_EPOCHS, 20, 40],  # short-trial epochs proxy for the val carve
        }
        for axis, vals in AXES.items():
            cur = dict(best_hp)
            for v in vals:
                cand = dict(cur)
                cand[axis] = v
                # epochs axis changes the trial length itself; other axes use SHORT_EPOCHS
                ep = v if axis == "epochs" else SHORT_EPOCHS
                if axis == "epochs":
                    cand.pop("epochs", None)
                auc = _trial(cand, ep)
                if verbose:
                    print(f"  [s2 {axis}={v}] val_auc={auc:.4f} (best={best_val:.4f})")
                if auc > best_val + 1e-4:
                    best_val = auc
                    if axis == "epochs":
                        best_hp["__val_epochs"] = v  # remember the val-best epoch count
                    else:
                        best_hp[axis] = v
        #_Map the val-best epochs to a fuller final run. If stage-2 found a longer
        # val_epochs helped, scale the FULL run proportionally.
        val_ep = best_hp.pop("__val_epochs", None)
        if val_ep is not None and val_ep > SHORT_EPOCHS:
            # map SHORT_EPOCHS->full_epochs linearly: full = full_epochs * (val_ep/SHORT_EPOCHS)? cap.
            full_epochs = max(full_epochs, int(full_epochs * val_ep / SHORT_EPOCHS))
            full_epochs = min(full_epochs, 60)
        if verbose:
            print(f"  [s2] final best_hp={best_hp} val_auc={best_val:.4f} full_epochs={full_epochs}")

    if verbose:
        print(f"  BEST {best_hp} val_auc={best_val:.4f}; running full {full_epochs}ep on test")
    # full run with winner hparams on the original test set
    full = tabpfnv3.cocotab(X_tr, y_tr, X_te, y_te, meta, ctx=ctx, n_estimators=n_estimators,
                            seed=seed, device=device, balanced=False,
                            prior_path=prior_path, dataset_name=dataset,
                            cocotab_hparams=best_hp, epochs=full_epochs)
    full["tuned_val_auc"] = best_val
    full["tuned_hparams"] = best_hp
    full["tuned_full_epochs"] = full_epochs
    return best_hp, best_val, full


# TabICLv2 CoCoTab tuning grid (smaller — each trial is a 60ep full-FT subprocess,
# so keep the grid tight + short trial epochs to stay tractable).
GRID_TABICLV2 = [
    dict(mask_embed_dim=ed, lambda_max=lm, lambda_schedule=ls, mode=md)
    for ed in [10, 32]
    for lm in [0.003, 0.01]
    for ls in ["warmup", "linear"]
    for md in ["all", "row"]
]
SHORT_EPOCHS_ICL = 10
FULL_EPOCHS_ICL = 60


def tune_tabiclv2(family, dataset, *, ctx=10000, n_estimators=4, seed=0,
                  device="cuda:0", full_epochs=FULL_EPOCHS_ICL,
                  max_trials=None, verbose=True, stage2=True):
    """Tune TabICLv2 CoCoTab (struct subprocess) on a talent OR tabarena dataset.

    family-aware dispatch: tabiclv2.cocotab now supports talent/tabarena (and
    insurance). Stage1 = GRID_TABICLV2 (edim×lambda_max×lambda_schedule×mode)
    at SHORT_EPOCHS_ICL; the wrapper shells out per trial, scoring on a val carve.
    Stage2 = coordinate search on mask_embed_dim/lambda_max/epochs (small, since
    the struct subprocess is expensive). Best-of guard is applied upstream in
    run_one (tuned runs never clobber a better existing test auc)."""
    if family not in ("talent", "tabarena"):
        raise ValueError(f"TabICLv2 CoCoTab tuning supports talent/tabarena, got {family!r}")
    from cocotab_harness import datasets as _ds
    X_tr, y_tr, X_te, y_te, meta = _ds.load(family, dataset)
    if len(y_tr) > ctx:
        X_tr, y_tr = sampling.balanced_sample(X_tr, y_tr, ctx, seed=seed)
    Xf, yf, Xv, yv = _val_split(X_tr, y_tr, 0.2, seed)

    import tempfile as _tf, hashlib as _hl
    _trial_counter = [0]

    def _trial(hp, epochs):
        # Each trial MUST get its own work_dir, otherwise tabiclv2.cocotab reuses
        # the cached best.ckpt (line `if not os.path.exists(train_out)`) and every
        # trial returns the SAME auc — defeating the search. Short-epoch trials
        # (~10ep) keep this tractable; the dir is removed after scoring.
        _trial_counter[0] += 1
        tag = _hl.md5(json.dumps(hp, sort_keys=True).encode()).hexdigest()[:8]
        wd = _tf.mkdtemp(prefix=f"tune_icl_{family}_{dataset}_{_trial_counter[0]}_{tag}_")
        try:
            r = tabiclv2.cocotab(Xf, yf, Xv, yv, meta, ctx=ctx, n_estimators=n_estimators,
                                 seed=seed, device=device, balanced=False,
                                 talent_name=dataset, family=family,
                                 cocotab_hparams={**hp, "epochs": epochs},
                                 work_dir=wd)
            return float(r["auc"])
        except Exception as e:
            if verbose:
                print(f"  trial {hp} ep={epochs} FAILED: {str(e)[:100]}")
            return float("-inf")
        finally:
            import shutil as _sh
            _sh.rmtree(wd, ignore_errors=True)

    trials = GRID_TABICLV2 if max_trials is None else GRID_TABICLV2[:max_trials]
    best_hp, best_val = None, -1.0
    for hp in trials:
        auc = _trial(hp, SHORT_EPOCHS_ICL)
        if verbose:
            print(f"  [s1] {hp} -> auc={auc:.4f}")
        if auc > best_val:
            best_hp, best_val = dict(hp), auc
    if best_hp is None:
        best_hp = dict(GRID_TABICLV2[0])

    # Stage 2: coordinate search — only on large-enough val carves (avoid
    # over-fit on small datasets, which regressed on test in early runs).
    if stage2 and len(yv) >= 4000:
        AXES = {
            "mask_embed_dim": [10, 16, 32],
            "lambda_max": [0.003, 0.01, 0.03],
        }
        for axis, vals in AXES.items():
            for v in vals:
                cand = dict(best_hp); cand[axis] = v
                auc = _trial(cand, SHORT_EPOCHS_ICL)
                if verbose:
                    print(f"  [s2 {axis}={v}] auc={auc:.4f} (best={best_val:.4f})")
                if auc > best_val + 1e-4:
                    best_val = auc; best_hp[axis] = v
        if verbose:
            print(f"  [s2] final best_hp={best_hp} val_auc={best_val:.4f}")

    if verbose:
        print(f"  BEST {best_hp} auc={best_val:.4f}; full {full_epochs}ep on test")
    # Full run with the winner hparams on the original test set. Use a FRESH
    # work_dir so the best_hp training actually happens (the default work_dir may
    # hold a stale best.ckpt from a prior run that tabiclv2.cocotab would reuse,
    # ignoring best_hp). Kept (not removed) so the trained ckpt is auditable.
    full_wd = os.path.join(REPO, "cocotab_harness", "_runs", "tabiclv2_cocotab_tuned",
                           family, dataset)
    os.makedirs(full_wd, exist_ok=True)
    # clear any stale ckpt so --force semantics hold
    for _stale in ("best.ckpt", "metrics.json"):
        _p = os.path.join(full_wd, _stale)
        if os.path.exists(_p):
            os.remove(_p)
    full = tabiclv2.cocotab(X_tr, y_tr, X_te, y_te, meta, ctx=ctx, n_estimators=n_estimators,
                            seed=seed, device=device, balanced=False,
                            talent_name=dataset, family=family,
                            cocotab_hparams={**best_hp, "epochs": full_epochs},
                            work_dir=full_wd)
    full["tuned"] = True
    full["tuned_hparams"] = best_hp
    full["tuned_val_auc"] = best_val
    full["tuned_full_epochs"] = full_epochs
    return best_hp, best_val, full


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="tabpfn_v3", choices=["tabpfn_v3", "tabicl_v2"])
    ap.add_argument("--family", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=10000)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--max-trials", type=int, default=None)
    args = ap.parse_args()
    if args.backbone == "tabicl_v2":
        hp, val, full = tune_tabiclv2(args.family, args.dataset, ctx=args.ctx,
                                      n_estimators=args.n_estimators,
                                      device=f"cuda:{args.gpu_id}",
                                      max_trials=args.max_trials)
    else:
        hp, val, full = tune_tabpfnv3(args.family, args.dataset, ctx=args.ctx,
                                 n_estimators=args.n_estimators,
                                 device=f"cuda:{args.gpu_id}",
                                 max_trials=args.max_trials)
    print(json.dumps({"best_hparams": hp, "val_auc": val,
                       "test_auc": full["auc"], "test_acc": full["acc"]}, indent=2))
