"""Unified inference for bx insurance datasets (yiwai / changqi).

Supports:
  --augment_row_stats   Append 10 per-row cross-feature statistics before ICL
  --max_ctx_size N      Subsample train context to N rows
  --ctx_sample random|gini   Context sampling strategy
  --chunk_size N        Chunked predict_proba to avoid OOM

Row stats (10 features appended per row):
  mean, std, median, max, min, count_positive, count_zero, Q25, Q75, IQR

Usage
-----
# yiwai zero-shot baseline
CUDA_VISIBLE_DEVICES=0 python scripts/infer_bx.py --dataset yiwai \
    --ckpt ckpts/classifier-v2.ckpt --output_dir results/yiwai_zs \
    --max_ctx_size 10000

# yiwai zero-shot + row stats
CUDA_VISIBLE_DEVICES=0 python scripts/infer_bx.py --dataset yiwai \
    --ckpt ckpts/classifier-v2.ckpt --output_dir results/yiwai_zs_rs \
    --max_ctx_size 10000 --augment_row_stats
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    roc_auc_score,
)

from tabicl import TabICLClassifier

DATASETS = {
    "yiwai": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/yiwai",
        "train": "bx_yiwai_data_train.csv",
        "test": "bx_yiwai_data_test.csv",
        "label": "if_dead",
        "drop_cols": ["train_test_label", "if_dead"],
    },
    "changqi": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/changqi",
        "train": "bx_changqi_data_train.csv",
        "test": "bx_changqi_data_test.csv",
        "label": "cls_label",
        "feat_slice": (13, None),
    },
    "yiliao": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/yiliao",
        "train": "bx_yiliao_data_train.csv",
        "test": "bx_yiliao_data_test.csv",
        "label": "cls_label",
        "feat_filter": "_clean",
    },
    "chongwu": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/chongwu",
        "train": "bx_chongwu_data_train.csv",
        "test": "bx_chongwu_data_test.csv",
        "label": "is_valid_rpt",
        "feat_filter": "_clean",
    },
}


def compute_row_stats(X):
    """Compute 10 per-row cross-feature statistics."""
    q25 = np.percentile(X, 25, axis=1)
    q75 = np.percentile(X, 75, axis=1)
    stats = np.column_stack([
        np.mean(X, axis=1),
        np.std(X, axis=1),
        np.median(X, axis=1),
        np.max(X, axis=1),
        np.min(X, axis=1),
        (X > 0).sum(axis=1).astype(np.float32),
        (X == 0).sum(axis=1).astype(np.float32),
        q25.astype(np.float32),
        q75.astype(np.float32),
        (q75 - q25).astype(np.float32),
    ])
    return np.hstack([X, stats])


def sample_random(X, y, n, seed=0):
    """Stratified random subsample preserving class ratio."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    ratios = counts / counts.sum()
    indices = []
    for cls, ratio in zip(classes, ratios):
        cls_idx = np.where(y == cls)[0]
        k = max(1, int(round(n * ratio)))
        k = min(k, len(cls_idx))
        indices.append(rng.choice(cls_idx, size=k, replace=False))
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]


def sample_gini(X, y, n, seed=0):
    """Select most informative samples based on DecisionTree leaf rarity."""
    from sklearn.tree import DecisionTreeClassifier

    print("[ctx_sample=gini] fitting DecisionTree ...", flush=True)
    t0 = time.time()
    dt = DecisionTreeClassifier(max_depth=10, random_state=seed)
    dt.fit(X, y)
    leaves = dt.apply(X)
    leaf_ids, leaf_counts = np.unique(leaves, return_counts=True)
    leaf_weight = 1.0 / leaf_counts
    leaf_to_weight = dict(zip(leaf_ids, leaf_weight))
    sample_weights = np.array([leaf_to_weight[l] for l in leaves])
    print(f"[ctx_sample=gini] done in {time.time()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    ratios = counts / counts.sum()
    indices = []
    for cls, ratio in zip(classes, ratios):
        cls_idx = np.where(y == cls)[0]
        k = max(1, int(round(n * ratio)))
        k = min(k, len(cls_idx))
        w = sample_weights[cls_idx]
        w = w / w.sum()
        chosen = rng.choice(cls_idx, size=k, replace=False, p=w)
        indices.append(chosen)
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]


def _impute2(X):
    X = X.astype(np.float32)
    if np.isnan(X).any():
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median")
        X = imp.fit_transform(X).astype(np.float32)
        X = np.nan_to_num(X).astype(np.float32)
    return X


def load_dataset(name, test_csv_override=None):
    # talent: / tabarena: prefix → use the unified_eval / tabtune loaders (no CSV cfg)
    if name.startswith("talent:") or name.startswith("tabarena:"):
        src, ds_name = name.split(":", 1)
        ue = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval"
        tabtune = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/tabtune/TabTune-main"
        for p in (ue, tabtune):
            if p not in sys.path:
                sys.path.insert(0, p)
        print(f"[load] {name} via {'load._load_talent' if src=='talent' else 'tabarena loader'} ...", flush=True)
        t0 = time.time()
        if src == "talent":
            import load as _load
            X_train, y_train, X_test, y_test = _load._load_talent(ds_name)
        else:
            import eval_tabpfnv3_tabarena_ft as _ta
            X_tr, y_tr, _Xtf, _ytf, X_te, y_te, _info = _ta.load_tabarena_dataset(ds_name)
            X_train, y_train, X_test, y_test = X_tr, y_tr, X_te, y_te
        y_train = y_train.astype(np.int64); y_test = y_test.astype(np.int64)
        # median-impute NaN (mirror tabicl_unified_eval/load.load) so inference
        # does not raise on NaN-bearing TALENT/TabArena tables.
        X_train, X_test = _impute2(X_train), _impute2(X_test)
        print(f"[load] train={X_train.shape} test={X_test.shape} pos_tr={int(y_train.sum())} "
              f"| {time.time()-t0:.1f}s", flush=True)
        return X_train, y_train, X_test, y_test

    cfg = DATASETS[name]
    d = cfg["dir"]
    print(f"[load] reading {name} CSVs ...", flush=True)
    t0 = time.time()
    train_df = pd.read_csv(f"{d}/{cfg['train']}")
    test_csv = test_csv_override if test_csv_override else f"{d}/{cfg['test']}"
    test_df = pd.read_csv(test_csv)

    if "feat_filter" in cfg:
        suffix = cfg["feat_filter"]
        feat_cols = [c for c in train_df.columns if c.endswith(suffix)]
        X_train = train_df[feat_cols].values.astype(np.float32)
        X_test = test_df[feat_cols].values.astype(np.float32)
    elif "drop_cols" in cfg:
        feat_cols = [c for c in train_df.columns if c not in cfg["drop_cols"]]
        X_train = train_df[feat_cols].values.astype(np.float32)
        X_test = test_df[feat_cols].values.astype(np.float32)
    else:
        s, e = cfg["feat_slice"]
        X_train = train_df.iloc[:, s:e].to_numpy(dtype=np.float32)
        X_test = test_df.iloc[:, s:e].to_numpy(dtype=np.float32)

    y_train = train_df[cfg["label"]].to_numpy(dtype=np.int64)
    y_test = test_df[cfg["label"]].to_numpy(dtype=np.int64)
    print(
        f"[load] train={X_train.shape} pos={int(y_train.sum())} | "
        f"test={X_test.shape} pos={int(y_test.sum())} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return X_train, y_train, X_test, y_test


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True,
                   help="bx preset (yiwai/changqi/yiliao/chongwu) | talent:<name> | tabarena:<name>")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--n_estimators", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--chunk_size", type=int, default=50000)
    p.add_argument("--max_ctx_size", type=int, default=0)
    p.add_argument("--ctx_sample", type=str, default="random", choices=["random", "gini"])
    p.add_argument("--augment_row_stats", action="store_true",
                   help="Append 10 per-row cross-feature statistics to X before ICL.")
    p.add_argument("--test_csv_override", type=str, default=None,
                   help="If set, load test CSV from this path instead of DATASETS[ds]['dir']/test. "
                        "Used for fair 50k stratified test comparison vs in-process baselines.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mask_type", type=str, default=None,
                   choices=["none", "learnable", "adaptive", "one", "direct", "add_raw", "mul_raw", "add_pn", "mul_pn"],
                   help="Row interaction mask variant (must match training; 'none' = pass-through with hypergraph-conv hook)")
    p.add_argument("--no_hyper_conv", action="store_true",
                   help="Disable §4.4 hypergraph convolution at inference (must match training 'w/o conv')")
    p.add_argument("--mask_embed_dim", type=int, default=32,
                   help="Embedding dim for mask")
    p.add_argument("--mask_topk", type=int, default=3,
                   help="Top-k for positive-negative mask")
    p.add_argument("--mask_backend", type=str, default="flex",
                   choices=["flex", "eager"],
                   help="flex=flex_attention; eager=plain SDPA (match training)")
    p.add_argument("--per_estimator_ctx", action="store_true",
                   help="Each estimator independently samples its own context")
    # Test-set sharding for multi-GPU parallel inference. Each shard predicts
    # X_test[shard_id::num_shards]; context sampling uses identical seeds across
    # shards so predictions match the unsharded run up to GPU floating-point
    # nondeterminism (verified: max abs diff ~1e-4, AUC agrees to 5 decimals).
    # Run with --num_shards N + --shard_id i for each i, then --merge for metrics.
    p.add_argument("--num_shards", type=int, default=1,
                   help="Total number of test-set shards (1 = no sharding)")
    p.add_argument("--shard_id", type=int, default=0,
                   help="This process's shard index in [0, num_shards)")
    p.add_argument("--merge", action="store_true",
                   help="Merge all shard_*.npz in output_dir and compute metrics")
    return p.parse_args()


def _report_metrics(y_true, proba, config, output_dir, pred_time=0.0):
    """Compute, print, and save metrics for a full probability matrix."""
    p1 = proba[:, 1]
    auc = roc_auc_score(y_true, p1)
    ap = average_precision_score(y_true, p1)
    ll = log_loss(y_true, proba, labels=[0, 1])
    preds = (p1 >= 0.5).astype(np.int64)
    acc = accuracy_score(y_true, preds)

    metrics = {"roc_auc": auc, "pr_auc": ap, "log_loss": ll, "accuracy": acc, "pred_time_s": pred_time}
    print(f"\n{'='*60}", flush=True)
    print(f"  ROC-AUC:   {auc:.6f}")
    print(f"  PR-AUC:    {ap:.6f}")
    print(f"  Log-loss:  {ll:.6f}")
    print(f"  Acc@0.5:   {acc:.6f}")
    print(f"{'='*60}\n", flush=True)

    np.save(output_dir / "test_proba.npy", proba)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump({"config": config, "metrics": metrics}, f, indent=2)
    print(f"[saved] {output_dir}", flush=True)
    return metrics


def merge_shards(output_dir, config):
    """Concatenate all shard_*.npz, restore original test order, compute metrics."""
    shard_files = sorted(output_dir.glob("shard_*.npz"))
    print(f"[merge] found {len(shard_files)} shards in {output_dir}", flush=True)
    idx_all, proba_all, y_all = [], [], []
    for f in shard_files:
        d = np.load(f)
        idx_all.append(d["idx"])
        proba_all.append(d["proba"])
        y_all.append(d["y"])
    idx = np.concatenate(idx_all)
    proba = np.concatenate(proba_all, axis=0)
    y = np.concatenate(y_all)
    order = np.argsort(idx)
    proba, y = proba[order], y[order]
    print(f"[merge] total rows={len(y)} pos={int(y.sum())}", flush=True)
    return _report_metrics(y, proba, config, output_dir)


def _apply_mask(clf, args, n_features):
    """Replace clf's row_interactor with MaskedRowInteraction and load checkpoint.

    Reconstructs the §4.4 HypergraphConvolution when the checkpoint trained one,
    so its θ1/2/3 weights and incidence/ω/α buffers reload from state_dict and
    inference matches training (otherwise the conv would be silently dropped).
    """
    import torch
    from tabicl._model.masked_interaction import MaskedRowInteraction
    from tabicl._model.hypergraph_conv import HypergraphConvolution
    from tabicl._model.tabicl import TabICL

    print(f"[mask] loading mask variant: type={args.mask_type}", flush=True)
    ckpt_data = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    base_model = TabICL(**ckpt_data["config"])
    N = n_features + base_model.row_interactor.num_cls
    sd = ckpt_data["state_dict"]
    has_hg = any(k.startswith("row_interactor.hypergraph_conv.") for k in sd)
    hg_conv = HypergraphConvolution(base_model.row_interactor.embed_dim) if has_hg else None
    base_model.row_interactor = MaskedRowInteraction(
        base=base_model.row_interactor,
        mask_type=args.mask_type,
        num_positions=N,
        mask_embed_dim=args.mask_embed_dim,
        mask_topk=getattr(args, 'mask_topk', 3),
        mask_backend=getattr(args, 'mask_backend', 'flex'),
        hypergraph_conv=hg_conv,
        use_hypergraph_conv=not getattr(args, 'no_hyper_conv', False),
    )
    base_model.load_state_dict(sd, strict=False)
    base_model.eval()
    clf.model_ = base_model
    clf.model_config_ = ckpt_data["config"]
    clf.model_path_ = args.ckpt
    clf._load_model = lambda: None


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = vars(args)
    print(f"[config] {config}", flush=True)

    if args.merge:
        merge_shards(output_dir, config)
        return

    X_train, y_train, X_test, y_test = load_dataset(args.dataset, args.test_csv_override)

    # Test-set sharding: this process handles a strided slice. Context sampling
    # below is seed-identical across shards, so per-row predictions match the
    # unsharded run up to GPU fp nondeterminism (query rows attend only to
    # context, not each other). test_idx records original positions for merge.
    if args.num_shards > 1:
        test_idx = np.arange(len(X_test))[args.shard_id::args.num_shards]
        X_test, y_test = X_test[test_idx], y_test[test_idx]
        print(f"[shard] {args.shard_id}/{args.num_shards}: {len(X_test)} test rows", flush=True)
    else:
        test_idx = np.arange(len(X_test))

    # Row stats augmentation — applied to raw features before any ICL processing
    if args.augment_row_stats:
        n_orig = X_train.shape[1]
        print(f"[row_stats] augmenting: {n_orig} -> {n_orig + 10} features ...", flush=True)
        t0 = time.time()
        X_train = compute_row_stats(X_train)
        X_test = compute_row_stats(X_test)
        print(f"[row_stats] done in {time.time()-t0:.1f}s  train={X_train.shape} test={X_test.shape}", flush=True)

    # Context subsampling
    if args.max_ctx_size > 0 and args.max_ctx_size < len(X_train):
        print(f"[ctx] sampling {args.max_ctx_size} from {len(X_train)} via '{args.ctx_sample}' ...", flush=True)
        t0 = time.time()
        if args.ctx_sample == "random":
            X_ctx, y_ctx = sample_random(X_train, y_train, args.max_ctx_size, seed=args.seed)
        else:
            X_ctx, y_ctx = sample_gini(X_train, y_train, args.max_ctx_size, seed=args.seed)
        print(f"[ctx] done: {X_ctx.shape} pos={int(y_ctx.sum())} | {time.time()-t0:.1f}s", flush=True)
    else:
        X_ctx, y_ctx = X_train, y_train

    if args.per_estimator_ctx:
        print(f"[per_estimator_ctx] {args.n_estimators} estimators, each sampling {args.max_ctx_size} ctx independently", flush=True)
        all_probas = []
        t0_total = time.time()
        for est_idx in range(args.n_estimators):
            est_seed = args.seed + est_idx
            X_est_ctx, y_est_ctx = sample_random(X_train, y_train, args.max_ctx_size, seed=est_seed)
            print(f"[est {est_idx+1}/{args.n_estimators}] ctx sampled: {X_est_ctx.shape} pos={int(y_est_ctx.sum())} seed={est_seed}", flush=True)

            clf_single = TabICLClassifier(
                model_path=args.ckpt,
                allow_auto_download=False,
                n_estimators=1,
                batch_size=args.batch_size,
                random_state=est_seed,
                device="cuda",
                verbose=True,
            )
            if args.mask_type is not None:
                _apply_mask(clf_single, args, X_est_ctx.shape[1])
            clf_single.fit(X_est_ctx, y_est_ctx)

            n_chunks = math.ceil(len(X_test) / args.chunk_size) if args.chunk_size > 0 else 1
            est_probas = []
            for i in range(n_chunks):
                tc = time.time()
                if args.chunk_size > 0:
                    chunk = X_test[i * args.chunk_size : (i + 1) * args.chunk_size]
                else:
                    chunk = X_test
                p = clf_single.predict_proba(chunk)
                est_probas.append(p)
                print(f"[est {est_idx+1}] chunk {i+1}/{n_chunks} ({len(chunk)} rows) {time.time()-tc:.1f}s", flush=True)
            est_proba = np.concatenate(est_probas, axis=0)
            all_probas.append(est_proba)
            del clf_single

        proba = np.mean(all_probas, axis=0)
        pred_time = time.time() - t0_total
        print(f"[predict] total {pred_time:.1f}s ({args.n_estimators} estimators)", flush=True)

        if args.num_shards > 1:
            np.savez(output_dir / f"shard_{args.shard_id}.npz",
                     idx=test_idx, proba=proba, y=y_test)
            print(f"[shard] saved shard_{args.shard_id}.npz ({len(y_test)} rows)", flush=True)
        else:
            _report_metrics(y_test, proba, config, output_dir, pred_time)
        return

    clf = TabICLClassifier(
        model_path=args.ckpt,
        allow_auto_download=False,
        n_estimators=args.n_estimators,
        batch_size=args.batch_size,
        random_state=args.seed,
        device="cuda",
        verbose=True,
    )

    if args.mask_type is not None:
        _apply_mask(clf, args, X_ctx.shape[1])

    print(f"[fit] ICL fit (ctx={len(X_ctx)}, features={X_ctx.shape[1]}, n_estimators={args.n_estimators}) ...", flush=True)
    t0 = time.time()
    clf.fit(X_ctx, y_ctx)
    print(f"[fit] done in {time.time()-t0:.1f}s", flush=True)

    print(f"[predict] predict_proba on test ({len(X_test)} rows, chunk_size={args.chunk_size}) ...", flush=True)
    t0 = time.time()
    if args.chunk_size > 0:
        n_chunks = math.ceil(len(X_test) / args.chunk_size)
        probas = []
        for i in range(n_chunks):
            tc = time.time()
            chunk = X_test[i * args.chunk_size : (i + 1) * args.chunk_size]
            p = clf.predict_proba(chunk)
            probas.append(p)
            print(f"[predict] chunk {i+1}/{n_chunks} ({len(chunk)} rows) {time.time()-tc:.1f}s", flush=True)
        proba = np.concatenate(probas, axis=0)
    else:
        proba = clf.predict_proba(X_test)
    pred_time = time.time() - t0
    print(f"[predict] total {pred_time:.1f}s", flush=True)

    if args.num_shards > 1:
        np.savez(output_dir / f"shard_{args.shard_id}.npz",
                 idx=test_idx, proba=proba, y=y_test)
        print(f"[shard] saved shard_{args.shard_id}.npz ({len(y_test)} rows)", flush=True)
    else:
        _report_metrics(y_test, proba, config, output_dir, pred_time)


if __name__ == "__main__":
    main()
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[peak_gpu_gb] {torch.cuda.max_memory_allocated()/1e9:.4f}", flush=True)
    except Exception as _e:
        print(f"[peak_gpu_gb_err] {_e}", flush=True)
