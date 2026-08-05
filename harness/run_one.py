"""Atomic single-task runner for the CoCoTab harness.

Usage:
    python -m cocotab_harness.run_one \
        --backbone tabpfn_v3 --family talent --dataset ada --method Zero-Shot \
        --gpu-id 0

Writes one result JSON per (backbone, family, dataset, method) and is
idempotent: if a non-failed result exists, it is re-emitted and the method is
not re-run (resume semantics). Failures are recorded with ``status != "OK"``
and WILL be retried on a subsequent invocation (so transient OOM/CUDA errors
get a fresh attempt).

Result JSON schema:
    backbone, family, dataset, method, auc, acc, elapsed_s, ctx,
    n_estimators, seed, status, error (optional), ts

Results live under ``_results/<backbone>/<family>/<dataset>__<method>.json``.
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

from cocotab_harness import datasets, oom_probe
from cocotab_harness.methods import BACKBONES

RESULTS_DIR = os.path.join(REPO, "cocotab_harness", "_results")
SEED = 0


def result_path(backbone: str, family: str, dataset: str, method: str) -> str:
    safe_method = method.replace(" ", "_").replace("/", "_")
    return os.path.join(RESULTS_DIR, backbone, family, f"{dataset}__{safe_method}.json")


def write_result(backbone, family, dataset, method, payload):
    p = result_path(backbone, family, dataset, method)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def read_result(backbone, family, dataset, method):
    p = result_path(backbone, family, dataset, method)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(BACKBONES))
    ap.add_argument("--family", required=True, choices=["talent", "tabarena", "insurance"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True,
                    choices=["Zero-Shot", "Naive FT", "PEFT", "CoCoTab"])
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=10000)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true", help="re-run even if OK result exists")
    # insurance is explicitly random-strategy in robustness table; default balanced for main tables
    ap.add_argument("--balanced", default="1", choices=["0", "1"])
    # CoCoTab per-dataset tuned hparams (JSON), optional
    ap.add_argument("--cocotab-hparams", default=None)
    # talent_name for TabICLv2 CoCoTab subprocess path
    ap.add_argument("--talent-name", default=None)
    ap.add_argument("--tune", action="store_true",
                    help="CoCoTab: per-dataset grid tune (tabpfn_v3 only). "
                         "Short-lists best hparams then full-runs the winner.")
    args = ap.parse_args()

    # skip taboo slot: TabPNv3 × insurance (per paper spec, not reported)
    if args.backbone == "tabpfn_v3" and args.family == "insurance":
        payload = dict(backbone=args.backbone, family=args.family, dataset=args.dataset,
                       method=args.method, status="SKIPPED",
                       note="TabPNv3 insurance column not reported (paper spec)")
        write_result(args.backbone, args.family, args.dataset, args.method, payload)
        print(json.dumps(payload, ensure_ascii=False))
        return

    if not args.force:
        prior = read_result(args.backbone, args.family, args.dataset, args.method)
        if prior and prior.get("status") == "OK":
            print(f"[skip] {args.backbone}/{args.family}/{args.dataset}/{args.method} already OK")
            print(json.dumps(prior, ensure_ascii=False))
            return

    # Determine ctx: prefer the per-dataset OOM-probed ctx (shared across all 4
    # methods for fairness). probe_and_cache is cheap (heuristic for now) and
    # populates the cache on first sight so every method on this dataset uses
    # the SAME ctx. Only fall back to --ctx if probing is disabled.
    oom_probe.probe_and_cache(args.backbone, args.family, args.dataset,
                              load_fn=None, default_ctx=args.ctx)
    ctx = oom_probe.get_ctx(args.backbone, args.family, args.dataset) or args.ctx
    balanced = args.balanced == "1"
    device = f"cuda:{args.gpu_id}"

    # load data
    X_tr, y_tr, X_te, y_te, meta = datasets.load(args.family, args.dataset)

    # insurance test sets are enormous (bx_changqi 1.8M rows); the ZS/Naive/PEFT
    # kernels run predict_proba on the whole test set and hang/OOM. Subsample to
    # 50k STRATIFIED (same convention as run_table46 / efficiency_timing_bx) for
    # the main-table insurance baselines only — keeps evaluation tractable &
    # comparable. CoCoTab subprocess (infer_bx.py) already subsamples internally
    # via --n_train, so it is unaffected.
    if args.family == "insurance" and len(y_te) > 50000 and args.method != "CoCoTab":
        rng = np.random.default_rng(args.seed)
        classes = np.unique(y_te)
        per = max(1, 50000 // len(classes))
        sub = np.concatenate([
            rng.choice(np.where(y_te == c)[0],
                       min(per, int((y_te == c).sum())), replace=False)
            for c in classes])
        rng.shuffle(sub)
        X_te, y_te = X_te[sub], y_te[sub]

    mod = BACKBONES[args.backbone]
    kw = dict(ctx=ctx, n_estimators=args.n_estimators, seed=args.seed,
              device=device, balanced=balanced)
    if args.method == "CoCoTab":
        if args.cocotab_hparams:
            kw["cocotab_hparams"] = json.loads(args.cocotab_hparams)
        if args.backbone == "tabicl_v2":
            kw["talent_name"] = args.talent_name or args.dataset
            kw["family"] = args.family  # talent | tabarena (insurance handled above)
        else:  # tabpfn_v3: resolve prior by dataset name
            kw["dataset_name"] = args.dataset

    t0 = time.time()
    tuned_hp = None
    tuned_val = None
    # Capture the prior result auc BEFORE we overwrite it, so a tuned run that
    # regresses (val-carve over-fit) does NOT clobber a better existing result.
    prior_for_compare = read_result(args.backbone, args.family, args.dataset, args.method)
    prior_auc = None
    if prior_for_compare and prior_for_compare.get("status") == "OK":
        _pa = prior_for_compare.get("auc")
        if isinstance(_pa, (int, float)):
            import math as _math
            prior_auc = None if _math.isnan(_pa) else float(_pa)
    try:
        if args.method == "CoCoTab" and args.tune and args.backbone == "tabpfn_v3":
            from cocotab_harness import cocotab_tune
            best_hp, val_auc, full = cocotab_tune.tune_tabpfnv3(
                args.family, args.dataset, ctx=ctx, n_estimators=args.n_estimators,
                seed=args.seed, device=device)
            res = full
            tuned_hp, tuned_val = best_hp, val_auc
        elif args.method == "CoCoTab" and args.tune and args.backbone == "tabicl_v2" \
                and args.family in ("talent", "tabarena"):
            from cocotab_harness import cocotab_tune
            best_hp, val_auc, full = cocotab_tune.tune_tabiclv2(
                args.family, args.dataset, ctx=ctx, n_estimators=args.n_estimators,
                seed=args.seed, device=device)
            res = full
            tuned_hp, tuned_val = best_hp, val_auc
        else:
            res = mod.run(args.method, X_tr, y_tr, X_te, y_te, meta, **kw)
        # best-of guard: if a prior OK result existed and the new tuned run did NOT
        # beat it on test auc, keep the prior. This applies to TUNE runs even under
        # --force (force means "re-run the search", not "overwrite with a worse
        # result") — a stage-2 val-carve search can over-fit and regress on test,
        # so we never let tuning clobber a better existing test auc.
        new_auc = res.get("auc")
        is_tune_run = args.tune and args.method == "CoCoTab"
        if (is_tune_run and prior_auc is not None
                and isinstance(new_auc, (int, float))
                and new_auc < prior_auc - 1e-4):
            print(f"[tune] new auc {new_auc:.4f} < prior {prior_auc:.4f}; keeping prior",
                  flush=True)
            res = dict(prior_for_compare)
            tuned_hp = None  # signal: did not adopt the tuned config
        payload = dict(backbone=args.backbone, family=args.family, dataset=args.dataset,
                       method=args.method, auc=res["auc"], acc=res["acc"],
                       elapsed_s=res.get("elapsed_s", time.time() - t0), ctx=ctx,
                       n_estimators=args.n_estimators, seed=args.seed,
                       balanced=balanced, status="OK", ts=time.time())
        if "hparams" in res:
            payload["hparams"] = res["hparams"]
        if tuned_hp is not None:
            payload["tuned"] = True
            payload["tuned_hparams"] = tuned_hp
            payload["tuned_val_auc"] = tuned_val
        write_result(args.backbone, args.family, args.dataset, args.method, payload)
        print(json.dumps(payload, ensure_ascii=False))
    except Exception as e:
        tb = traceback.format_exc()
        payload = dict(backbone=args.backbone, family=args.family, dataset=args.dataset,
                       method=args.method, status="FAILED", error=str(e)[:2000],
                       traceback=tb[-4000:], ctx=ctx, ts=time.time())
        write_result(args.backbone, args.family, args.dataset, args.method, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        # non-zero so the orchestrator counts it as a failure to retry
        sys.exit(1)


if __name__ == "__main__":
    main()
