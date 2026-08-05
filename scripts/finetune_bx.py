"""Fine-tune TabICL v2 classifier on bx insurance datasets.

Training only — no test inference. Use infer_bx.py for inference.

Behavior:
  - No held-out validation: uses all train rows for training.
  - Monkey-patches _validate_current_model to skip val (avoids OOM).
  - Forces best_state = last-epoch weights (not pretrained fallback).
  - Supports selective freezing: --mode all/row/ln.

Usage:
  # Full fine-tune, 16 GPUs
  torchrun --standalone --nproc_per_node=16 scripts/finetune_bx.py \
      --dataset yiwai --mode all --output_dir model/bx_yiwai_ft20_all

  # Row-only fine-tune, 12 GPUs
  CUDA_VISIBLE_DEVICES=4,5,6,7,8,9,10,11,12,13,14,15 \
  torchrun --standalone --nproc_per_node=12 scripts/finetune_bx.py \
      --dataset changqi --mode row --output_dir model/bx_changqi_ft20_row
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tabicl import FinetunedTabICLClassifier
from tabicl._finetune.base import ValidationMetrics

CKPT_PATH = "/mnt/aifordata-p/common/aifordata/340109/checkpoint/tabicl-checkpoint/tabicl-classifier-v2-20260212.ckpt"
SEED = 0

DATASET_CONFIGS = {
    "yiwai": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/yiwai",
        "train": "bx_yiwai_data_train.csv",
        "test": "bx_yiwai_data_test.csv",
        "label_col": "if_dead",
        "drop_cols": ["train_test_label", "if_dead"],
        "feat_slice": None,
    },
    "changqi": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/changqi",
        "train": "bx_changqi_data_train.csv",
        "test": "bx_changqi_data_test.csv",
        "label_col": "cls_label",
        "drop_cols": None,
        "feat_slice": (13, None),
        "feat_filter": None,
    },
    "yiliao": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/yiliao",
        "train": "bx_yiliao_data_train.csv",
        "test": "bx_yiliao_data_test.csv",
        "label_col": "cls_label",
        "drop_cols": None,
        "feat_slice": None,
        "feat_filter": "_clean",
    },
    "chongwu": {
        "dir": "/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/chongwu",
        "train": "bx_chongwu_data_train.csv",
        "test": "bx_chongwu_data_test.csv",
        "label_col": "is_valid_rpt",
        "drop_cols": None,
        "feat_slice": None,
        "feat_filter": "_clean",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument("--mode", type=str, default="all", choices=["all", "row", "ln", "row_ln"],
                   help="'all'=full FT, 'row'=row_interactor only, 'ln'=LayerNorm only, 'row_ln'=row+LN")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max_data_size", type=int, default=2000)
    p.add_argument("--ctx_query_ratio", type=float, default=0.2,
                   help="context / (context+query) ratio per chunk")
    p.add_argument("--n_estimators_finetune", type=int, default=1)
    p.add_argument("--save_interval", type=int, default=5)
    p.add_argument("--ckpt", type=str, default=CKPT_PATH)
    p.add_argument("--mask_type", type=str, default=None,
                   choices=["learnable", "adaptive", "add_raw", "mul_raw", "add_pn", "mul_pn"],
                   help="Row interaction mask variant")
    p.add_argument("--mask_embed_dim", type=int, default=32,
                   help="Embedding dim for mask")
    p.add_argument("--mask_topk", type=int, default=3,
                   help="Top-k for positive-negative mask")
    return p.parse_args()


def load_train_data(dataset: str):
    cfg = DATASET_CONFIGS[dataset]
    train_df = pd.read_csv(f"{cfg['dir']}/{cfg['train']}")
    if cfg.get("feat_filter"):
        suffix = cfg["feat_filter"]
        feat_cols = [c for c in train_df.columns if c.endswith(suffix)]
        X = train_df[feat_cols].to_numpy(dtype=np.float32)
    elif cfg["feat_slice"] is not None:
        s, e = cfg["feat_slice"]
        X = train_df.iloc[:, s:e].to_numpy(dtype=np.float32)
    else:
        feat_cols = [c for c in train_df.columns if c not in cfg["drop_cols"]]
        X = train_df[feat_cols].to_numpy(dtype=np.float32)
    y = train_df[cfg["label_col"]].to_numpy(dtype=np.int64)
    return X, y


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    is_main = int(os.environ.get("RANK", "0")) == 0
    X_train, y_train = load_train_data(args.dataset)

    if is_main:
        print(f"[train] dataset={args.dataset} mode={args.mode} epochs={args.epochs}", flush=True)
        print(f"[train] X={X_train.shape} pos={int(y_train.sum())}/{len(y_train)} ({y_train.mean():.4%})", flush=True)

    clf = FinetunedTabICLClassifier(
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        grad_clip=1.0,
        amp=True,
        use_lr_scheduler=True,
        warmup_proportion=0.05,
        n_estimators_finetune=args.n_estimators_finetune,
        n_estimators_validation=args.n_estimators_finetune,
        n_estimators_inference=1,
        max_data_size=args.max_data_size,
        finetune_ctx_query_ratio=args.ctx_query_ratio,
        validation_split_ratio=0.001,
        early_stopping=True,
        patience=10000,
        save_interval=args.save_interval,
        eval_metric="roc_auc",
        model_path=args.ckpt,
        allow_auto_download=False,
        freeze_col=False,
        freeze_row=False,
        freeze_icl=False,
        random_state=SEED,
        verbose=True,
    )

    if args.mode in ("row", "ln", "row_ln"):
        target_mode = args.mode
        def _selective_freezing(model):
            n_train, n_total = 0, 0
            for name, p in model.named_parameters():
                n_total += p.numel()
                if target_mode == "row":
                    trainable = name.startswith("row_interactor")
                elif target_mode == "ln":
                    parts = name.split(".")
                    ends_wb = parts[-1] in ("weight", "bias")
                    has_ln = any(seg.startswith("norm") or seg == "ln" for seg in parts[:-1])
                    trainable = ends_wb and has_ln
                else:  # row_ln
                    is_row = name.startswith("row_interactor")
                    parts = name.split(".")
                    ends_wb = parts[-1] in ("weight", "bias")
                    has_ln = any(seg.startswith("norm") or seg == "ln" for seg in parts[:-1])
                    trainable = is_row or (ends_wb and has_ln)
                p.requires_grad = trainable
                if trainable:
                    n_train += p.numel()
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[mode={target_mode}] trainable: {n_train:,} / {n_total:,} ({100*n_train/n_total:.3f}%)", flush=True)
            return True
        clf._apply_freezing = _selective_freezing

    clf._metric_improved = lambda current, best: True
    clf._validate_current_model = lambda *a, **kw: ValidationMetrics(primary=0.0, secondary={})

    if args.mask_type is not None:
        from tabicl._model.masked_interaction import MaskedRowInteraction
        n_features = X_train.shape[1]
        _original_load = clf._load_pretrained
        def _patched_load(device):
            _original_load(device)
            N = n_features + clf.model_.row_interactor.num_cls
            clf.model_.row_interactor = MaskedRowInteraction(
                base=clf.model_.row_interactor,
                mask_type=args.mask_type,
                num_positions=N,
                mask_embed_dim=args.mask_embed_dim,
                mask_topk=getattr(args, 'mask_topk', 3),
            )
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[mask] type={args.mask_type} N={N} embed_dim={args.mask_embed_dim}", flush=True)
        clf._load_pretrained = _patched_load

    output_dir = Path(args.output_dir)
    clf.fit(X_train, y_train, output_dir=output_dir)

    if is_main:
        print(f"[train] done. checkpoint: {output_dir / 'best.ckpt'}", flush=True)

    del clf
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
