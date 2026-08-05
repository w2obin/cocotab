"""Runner for Table 4 (robustness) and Table 6 (efficiency) jobs.

T4 jobs vary ctx ∈ {2K,5K,10K} and strategy ∈ {random,balanced} on the two
insurance datasets, recording AUC per cell.

T6 jobs run one method on Long-Term(bx_changqi) at ctx=2K and record:
  train_time_s, test_time_s, n_trainable_params, peak_gpu_gb, auc

Both write to `cocotab_harness/_results_tables/` with a clear filename so they
stay separate from the main table-2/3 results.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from cocotab_harness import datasets, sampling
from cocotab_harness.methods import tabiclv2, tabpfnv3

OUT = os.path.join(REPO, "cocotab_harness", "_results_tables")


def _path(job):
    os.makedirs(OUT, exist_ok=True)
    if job["table"] == "tab4":
        fn = f"tab4_{job['backbone']}_{job['biz']}_{job['ctx']}_{job['strategy']}_{job['method'].replace(' ','_')}.json"
    else:
        fn = f"tab6_{job['backbone']}_{job['method'].replace(' ','_')}.json"
    return os.path.join(OUT, fn)


def _metrics(y, proba, n_classes):
    from sklearn.metrics import roc_auc_score, accuracy_score
    if n_classes > 2:
        try:
            auc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
        except ValueError:
            auc = float("nan")
    else:
        try:
            auc = float(roc_auc_score(y, proba[:, 1]))
        except ValueError:
            auc = float("nan")
    return auc


def _count_trainable(model_like):
    import torch
    # try common attribute names for the underlying nn.Module
    mod = getattr(model_like, "model_", None) or getattr(model_like, "model", None)
    if mod is None:
        return None
    return int(sum(p.numel() for p in mod.parameters() if p.requires_grad))


def run_tab4(job, gpu_id):
    """Run one robustness cell."""
    bb = job["backbone"]
    fam = job["family"]  # "insurance"
    ds = job["dataset"]
    ctx = job["ctx"]
    strat = job["strategy"]  # random | balanced
    method = job["method"]
    device = f"cuda:{gpu_id}"
    seed = 0

    X_tr, y_tr, X_te, y_te, meta = datasets.load(fam, ds)
    sampler = sampling.random_sample if job["strategy"] == "random" else sampling.balanced_sample
    if len(y_tr) > ctx:
        X_tr, y_tr = sampler(X_tr, y_tr, ctx, seed=seed)
    # insurance test sets are huge (changqi 1.8M rows) → subsample to keep the
    # efficiency/robustness measurement tractable (mirrors efficiency_timing_bx
    # which uses X_te[:50000]). Stratified by class.
    if len(y_te) > 50000:
        rng = np.random.default_rng(seed)
        classes = np.unique(y_te)
        per = max(1, 50000 // len(classes))
        idx = np.concatenate([rng.choice(np.where(y_te == c)[0], min(per, (y_te == c).sum()),
                                         replace=False) for c in classes])
        rng.shuffle(idx)
        X_te, y_te = X_te[idx], y_te[idx]

    mod = tabiclv2 if bb == "tabicl_v2" else tabpfnv3
    kw = dict(ctx=ctx, n_estimators=4, seed=seed, device=device, balanced=False)
    if method == "CoCoTab":
        if bb == "tabicl_v2":
            # struct-raw subprocess path: family-aware. strategy is forwarded so
            # the insurance CoCoTab infer maps it to ctx_sample (balanced→gini),
            # and work_dir becomes (dataset,ctx,strategy)-specific so each cell
            # trains its own ckpt instead of all sharing one cache.
            kw["talent_name"] = ds
            kw["family"] = fam
            kw["strategy"] = strat
            kw.pop("balanced", None)  # CoCoTab does its own ctx sampling in-subprocess
        else:
            # TabPNv3 insurance is skipped per paper spec (not reported)
            return dict(**job, status="SKIPPED",
                        note="TabPNv3 insurance column not reported (paper spec)")
    try:
        res = mod.run(method, X_tr, y_tr, X_te, y_te, meta, **kw)
        return dict(**job, status="OK", auc=res["auc"], acc=res.get("acc"),
                   elapsed_s=res.get("elapsed_s"),
                   peak_gpu_gb=res.get("peak_gpu_gb"))
    except Exception as e:
        if "out of memory" in str(e).lower():
            return dict(**job, status="OOM", error=str(e)[:300])
        return dict(**job, status="FAILED", error=str(e)[:300],
                    traceback=traceback.format_exc()[-2000:])


def run_tab6(job, gpu_id):
    """Run one efficiency cell — timing + trainable params + peak GPU + auc."""
    import torch
    bb = job["backbone"]
    fam, ds = job["family"], job["dataset"]
    ctx = job["ctx"]
    method = job["method"]
    device = f"cuda:{gpu_id}"
    seed = 0

    X_tr, y_tr, X_te, y_te, meta = datasets.load(fam, ds)
    if len(y_tr) > ctx:
        X_tr, y_tr = sampling.balanced_sample(X_tr, y_tr, ctx, seed=seed)
    # subsample huge insurance test set (mirrors efficiency_timing_bx X_te[:50000])
    if len(y_te) > 50000:
        rng = np.random.default_rng(seed)
        classes = np.unique(y_te)
        per = max(1, 50000 // len(classes))
        idx = np.concatenate([rng.choice(np.where(y_te == c)[0], min(per, (y_te == c).sum()),
                                         replace=False) for c in classes])
        rng.shuffle(idx)
        X_te, y_te = X_te[idx], y_te[idx]

    mod = tabiclv2 if bb == "tabicl_v2" else tabpfnv3
    kw = dict(ctx=ctx, n_estimators=4, seed=seed, device=device, balanced=False)
    if method == "CoCoTab":
        if bb == "tabicl_v2":
            # family-aware dispatch: Long-Term is insurance bx_changqi, needs
            # family="insurance" so tabiclv2.cocotab routes to the bx preset
            # loader (default family="talent" would try talent:bx_changqi and fail).
            # strategy=random keeps the tab6 CoCoTab recipe aligned with the
            # tab4 'random' column AND the tab2 insurance CoCoTab cell (so the
            # same AUC appears in both tables — no more 0.5624-vs-0.5497 drift).
            kw["talent_name"] = ds
            kw["family"] = fam
            kw["strategy"] = "random"
            kw.pop("balanced", None)
        elif fam == "insurance":
            # TabPNv3 insurance not reported per paper spec
            return dict(**job, status="SKIPPED",
                        note="TabPNv3 insurance not reported (paper spec)")
        else:
            kw["dataset_name"] = ds

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        # Paper tab6 requires 5 columns: TrainTime, TestTime, #Params, GPU(peak), AUC.
        # FAIR protocol: all 4 methods now return explicit train_time_s (real loop wall)
        # and predict_time_s (predict_proba wall) — NO residual "total-test" derivation.
        # ZS train_time=0 (no training) + model_load_time_s reported separately.
        # CoCoTab runs in subprocesses; peak_gpu_gb parsed from child's [peak_gpu_gb]
        # marker; ZS/Naive/PEFT peak_gpu from parent torch.cuda.max_memory_allocated.
        res = mod.run(method, X_tr, y_tr, X_te, y_te, meta, **kw)
        parent_peak = torch.cuda.max_memory_allocated() / 1e9
        if method == "CoCoTab":
            train_time = float(res.get("train_time_s") or 0.0)
            test_time = float(res.get("test_time_s") or 0.0)
            fit_time = float(res.get("fit_time_s") or 0.0)
            n_params = res.get("n_trainable_params")
            child_peak = res.get("peak_gpu_gb")
            peak_gb = child_peak if child_peak is not None else None
        else:
            train_time = float(res.get("train_time_s") or 0.0)  # ZS=0; Naive/PEFT=real loop wall
            test_time = float(res.get("predict_time_s") or res.get("elapsed_s") or 0.0)
            fit_time = float(res.get("fit_time_s") or res.get("model_load_time_s") or 0.0)
            peak_gb = parent_peak
        # n_trainable_params: best-effort. ZS = 0 (no training). Naive FT = full
        # backbone. PEFT = LoRA adapter subset. CoCoTab = structmask params (set above).
        if method != "CoCoTab":
            n_params = None
            try:
                if method == "Zero-Shot":
                    n_params = 0
                else:
                    n_params = getattr(mod, "_last_n_trainable", None)
                    if n_params is None:
                        modmod = getattr(mod, "_last_model", None)
                        if modmod is not None:
                            n_params = _count_trainable(modmod)
            except Exception:
                n_params = None
        return dict(**job, status="OK", auc=res["auc"], acc=res.get("acc"),
                   total_time_s=time.time() - t0, train_time_s=train_time,
                   test_time_s=test_time, peak_gpu_gb=peak_gb,
                   n_trainable_params=n_params,
                   fit_time_s=fit_time,
                   note=f"fair 50k test, 60ep; train=real loop wall, test=predict_proba wall")
    except Exception as e:
        if "out of memory" in str(e).lower():
            return dict(**job, status="OOM", error=str(e)[:300])
        return dict(**job, status="FAILED", error=str(e)[:300],
                    traceback=traceback.format_exc()[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="JSON job spec")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    job = json.loads(args.job)
    out = _path(job)
    if not args.force and os.path.exists(out):
        d = json.load(open(out))
        if d.get("status") in ("OK", "OOM", "NOT_RUN"):
            print(json.dumps(d, ensure_ascii=False)); return
    fn = run_tab4 if job["table"] == "tab4" else run_tab6
    res = fn(job, args.gpu_id)
    json.dump(res, open(out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()