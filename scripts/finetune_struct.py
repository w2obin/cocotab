"""Fine-tune TabICL v2 with Consensus-Gated Column-Structure Loss.

Extends finetune_bx.py by injecting a structure loss that encourages
the row interaction layer's column representations to align with
LLM-derived semantic grouping priors.

Usage:
    python scripts/finetune_struct.py \
        --dataset yiwai --mode row --epochs 20 \
        --prior_path prior_yiwai.pt \
        --lambda_max 0.1 --tau 0.5 \
        --output_dir model/struct_row

    # Multi-GPU
    torchrun --standalone --nproc_per_node=16 scripts/finetune_struct.py \
        --dataset yiwai --mode row --epochs 20 \
        --prior_path prior_yiwai.pt \
        --output_dir model/struct_row_16gpu
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tabicl import FinetunedTabICLClassifier
from tabicl._finetune.base import ValidationMetrics
from tabicl._finetune.data import count_chunks
from tabicl._sklearn.preprocessing import UniqueFeatureFilter

# Disable UniqueFeatureFilter so all 686 columns are always preserved.
# This ensures col_repr always matches the prior S matrix dimensions.
UniqueFeatureFilter.__init__ = lambda self, threshold=0: setattr(self, 'threshold', 0)

from struct_loss import ConsensusGatedStructLoss
from tabicl._model.hypergraph_conv import HypergraphConvolution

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
    p.add_argument("--dataset", type=str, required=True,
                   help="bx preset (yiwai/changqi/yiliao/chongwu) | talent:<name> | tabarena:<name>")
    p.add_argument("--mode", type=str, default="row", choices=["all", "row"],
                   help="'all'=full FT, 'row'=row_interactor only (struct loss needs row grad)")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max_data_size", type=int, default=2000)
    p.add_argument("--ctx_query_ratio", type=float, default=0.2)
    p.add_argument("--n_estimators_finetune", type=int, default=1)
    p.add_argument("--save_interval", type=int, default=5)
    p.add_argument("--ckpt", type=str, default=CKPT_PATH)
    # Struct loss params
    p.add_argument("--prior_path", type=str, required=True, help="Path to prior_yiwai.pt")
    p.add_argument("--lambda_max", type=float, default=0.01, help="Initial struct loss weight")
    p.add_argument("--lambda_schedule", type=str, default="linear",
                   choices=["linear", "cosine", "constant"])
    p.add_argument("--tau", type=float, default=0.5, help="Softmax temperature for struct loss")
    p.add_argument("--learnable_trust", type=lambda x: x.lower() != "false", default=True,
                   help="Whether trust weights are learnable")
    p.add_argument("--struct_max_rows", type=int, default=512,
                   help="Max rows sampled for struct loss (memory control)")
    # Attention mask params (combine struct loss with MaskedRowInteraction)
    p.add_argument("--mask_type", type=str, default=None,
                   choices=["none", "learnable", "adaptive", "one", "direct", "add_raw", "mul_raw", "add_pn", "mul_pn"],
                   help="Row interaction mask variant ('none'=pass-through/struct-only; None defaults to 'none')")
    p.add_argument("--mask_embed_dim", type=int, default=32,
                   help="Embedding dim for mask")
    p.add_argument("--mask_topk", type=int, default=3,
                   help="Top-k for positive-negative mask")
    p.add_argument("--mask_backend", type=str, default="flex",
                   choices=["flex", "eager"],
                   help="flex=flex_attention (fast, crashes on torch 2.10); "
                        "eager=plain SDPA (slower, bug-free, use for 2.10 training)")
    # Plan I (decoupled): warm-start the mask from a stage-1 CE-only add_pn
    # checkpoint and freeze it, so the struct loss can only reshape the row
    # block weights (and trust gate), never the mask. This severs the
    # struct -> mask gradient backdoor that let struct loss hijack the mask.
    p.add_argument("--init_mask_ckpt", type=str, default=None,
                   help="Stage-1 add_pn CE checkpoint to warm-start row+mask weights")
    p.add_argument("--freeze_mask", action="store_true",
                   help="Freeze col_embed1/2 + mask_temp (Plan I: struct cannot touch the mask)")
    p.add_argument("--no_hyper_conv", action="store_true",
                   help="Disable §4.4 hypergraph convolution (ablation 'w/o conv'); struct loss still applies to R^L")
    return p.parse_args()


# Parameter names of the MaskedRowInteraction mask (under the row_interactor
# prefix once wrapped). Frozen in Plan I so struct loss cannot reshape them.
MASK_PARAM_NAMES = {
    "row_interactor.col_embed",
    "row_interactor.col_embed1",
    "row_interactor.col_embed2",
    "row_interactor.mask_temp",
    "row_interactor.mask_logits",
    "row_interactor.struct_trust_logits",
}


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


# ---------------------------------------------------------------------------
# TALENT / TabArena dataset loaders — added so finetune_struct_native.py
# (which does `import finetune_struct as FS`) finds FS._parse_dataset_name /
# FS.load_train_data_talent / FS.load_train_data_tabarena / FS.subset_stratified.
# These reuse tabicl_unified_eval.load._load_talent and the TabArena loader.
# ---------------------------------------------------------------------------
_UNIFIED_EVAL = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval"
_TABICL_PPU_SCRIPTS = os.path.dirname(os.path.abspath(__file__))


def _parse_dataset_name(dataset: str):
    """'talent:<name>' -> ('talent', name); 'tabarena:<name>' -> ('tabarena', name);
    a bare DATASET_CONFIGS key -> ('bx', dataset)."""
    if dataset.startswith("talent:"):
        return "talent", dataset.split(":", 1)[1]
    if dataset.startswith("tabarena:"):
        return "tabarena", dataset.split(":", 1)[1]
    return "bx", dataset


def load_train_data_talent(name: str, talent_data_dir: str = None):
    """Load a TALENT dataset's TRAIN split (X, y) via the unified_eval loader.
    Returns only the train half (the native trainer evaluates via infer_bx)."""
    if _UNIFIED_EVAL not in sys.path:
        sys.path.insert(0, _UNIFIED_EVAL)
    import load as _load  # tabicl_unified_eval/load.py
    X_train, y_train, _X_test, _y_test = _load._load_talent(name)
    X_train = _impute(X_train)
    return X_train, y_train


def load_train_data_tabarena(name: str, tabarena_data_dir: str = None):
    """Load a TabArena dataset's TRAIN split (X, y) using the tabtune loader."""
    if _UNIFIED_EVAL not in sys.path:
        sys.path.insert(0, _UNIFIED_EVAL)
    tabtune = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/tabtune/TabTune-main"
    if tabtune not in sys.path:
        sys.path.insert(0, tabtune)
    import eval_tabpfnv3_tabarena_ft as _ta
    X_tr, y_tr, _Xtf, _ytf, _Xte, _yte, _info = _ta.load_tabarena_dataset(name)
    X_tr = _impute(X_tr)
    return X_tr, y_tr


def _impute(X):
    """Median-impute NaN columns; nan_to_num fallback for all-NaN columns.
    Mirrors tabicl_unified_eval/load.py:103-109 so struct training accepts
    NaN-bearing TALENT/TabArena tables."""
    X = X.astype(np.float32)
    if np.isnan(X).any():
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median")
        X = imp.fit_transform(X).astype(np.float32)
        X = np.nan_to_num(X).astype(np.float32)
    return X


def _safe_val_ratio(n, n_classes, base=0.001):
    """validation_split_ratio that never makes the stratified val split raise
    `test_size < n_classes`. Returns base for large datasets; for small ones
    ensures at least 2*n_classes val samples (≤ 49% of n). Fit-time validation
    is skipped here anyway (_metric_improved=True), but _fit_impl still runs
    train_test_split, which crashes on tiny tables without this guard."""
    need = max(2 * max(n_classes, 2), 4)
    return min(0.49, max(base, (need + 1) / max(n, 1)))


def subset_stratified(X, y, n, seed=0):
    """Stratified subsample of n rows preserving the class ratio."""
    rng = np.random.default_rng(seed)
    if n <= 0 or n >= len(y):
        return X, y
    classes, counts = np.unique(y, return_counts=True)
    ratios = counts / counts.sum()
    parts = []
    for cls, ratio in zip(classes, ratios):
        ci = np.where(y == cls)[0]
        k = min(max(1, int(round(n * ratio))), len(ci))
        parts.append(rng.choice(ci, k, replace=False))
    idx = np.concatenate(parts); rng.shuffle(idx)
    return X[idx], y[idx]


def compute_lambda(step: int, total_steps: int, lambda_max: float, schedule: str,
                   warmup_frac: float = 0.5) -> float:
    progress = step / max(total_steps, 1)
    if schedule == "linear":
        return lambda_max * (1.0 - progress)
    elif schedule == "cosine":
        return lambda_max * 0.5 * (1.0 + math.cos(math.pi * progress))
    elif schedule == "warmup":
        # ramp from 0 to lambda_max over warmup_frac of training, then hold constant
        return lambda_max * min(1.0, progress / max(warmup_frac, 1e-9))
    else:
        return lambda_max


def patch_aggregate_embeddings(model):
    """Legacy: save column representations for the struct loss.

    Used only by harness/scripts/finetune_struct_native.py (a struct-loss-only
    trainer that does not wrap MaskedRowInteraction). The main finetune_struct
    path uses MaskedRowInteraction, which saves _col_repr (possibly hypergraph-
    enhanced) internally. Kept for backward compatibility; not invoked by the
    main trainer.
    """
    ri = model.row_interactor
    assert not ri.recompute, "Struct loss hook does not support gradient checkpointing"

    def _patched(self, embeddings, key_mask=None):
        rope = self.tf_row.rope
        for block in self.tf_row.blocks[:-1]:
            embeddings = block(embeddings, key_padding_mask=key_mask, rope=rope)

        self._col_repr = embeddings[..., self.num_cls:, :]

        last_block = self.tf_row.blocks[-1]
        cls_outputs = last_block(
            q=embeddings[..., :self.num_cls, :],
            k=embeddings, v=embeddings,
            key_padding_mask=key_mask, rope=rope,
        )
        del embeddings
        cls_outputs = self.out_ln(cls_outputs)
        return cls_outputs.flatten(-2)

    ri._aggregate_embeddings = types.MethodType(_patched, ri)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    is_main = int(os.environ.get("RANK", "0")) == 0
    source, ds_name = _parse_dataset_name(args.dataset)
    if source == "talent":
        X_train, y_train = load_train_data_talent(ds_name)
    elif source == "tabarena":
        X_train, y_train = load_train_data_tabarena(ds_name)
    else:
        X_train, y_train = load_train_data(args.dataset)

    if is_main:
        print(f"[struct] dataset={args.dataset} mode={args.mode} epochs={args.epochs}", flush=True)
        print(f"[struct] X={X_train.shape} pos={int(y_train.sum())}/{len(y_train)} ({y_train.mean():.4%})", flush=True)
        print(f"[struct] prior={args.prior_path} lambda_max={args.lambda_max} "
              f"tau={args.tau} schedule={args.lambda_schedule}", flush=True)

    # Load prior
    prior = torch.load(args.prior_path, map_location="cpu")
    S = prior["S"]
    g = prior["g"]
    A = prior.get("A", None)
    omega = prior.get("omega", None)
    alpha = prior.get("alpha", None)
    has_hypergraph = (A is not None and omega is not None)
    use_hypergraph = has_hypergraph and not args.no_hyper_conv
    if is_main:
        print(f"[struct] Prior loaded: S={S.shape}, g=[{g.min():.3f}, {g.max():.3f}], "
              f"hypergraph_conv={'ON' if use_hypergraph else 'OFF'}", flush=True)

    # Estimate total steps for lambda schedule
    chunks_per_epoch = max(1, count_chunks(len(X_train), args.max_data_size))
    total_steps = args.epochs * chunks_per_epoch
    if is_main:
        print(f"[struct] total_steps={total_steps} ({chunks_per_epoch} chunks/epoch × {args.epochs} epochs)", flush=True)

    # Build struct loss module. When the prior carries the consensus hypergraph
    # (alpha), use the fixed §4.4 structural weight α = A ω; otherwise fall back
    # to the per-column g / learnable-trust path.
    use_alpha = alpha is not None
    struct_loss_module = ConsensusGatedStructLoss(
        S=S, g=g if not use_alpha else None,
        tau=args.tau,
        learnable_trust=args.learnable_trust,
        max_rows=args.struct_max_rows,
        alpha=alpha,
    )

    # Build classifier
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
        validation_split_ratio=_safe_val_ratio(len(y_train), len(np.unique(y_train))),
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

    # Selective freezing for --mode row
    if args.mode == "row":
        def _selective_freezing(model):
            n_train, n_total = 0, 0
            for name, p in model.named_parameters():
                n_total += p.numel()
                trainable = name.startswith("row_interactor") or name == "struct_trust_logits"
                # Plan I: keep the warm-started mask frozen so struct loss
                # cannot reshape it (severs the struct -> mask backdoor).
                if args.freeze_mask and name in MASK_PARAM_NAMES:
                    trainable = False
                p.requires_grad = trainable
                if trainable:
                    n_train += p.numel()
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[mode=row] trainable: {n_train:,} / {n_total:,} ({100*n_train/n_total:.3f}%)"
                      f"{' [mask FROZEN]' if args.freeze_mask else ''}", flush=True)
            return True
        clf._apply_freezing = _selective_freezing

    # When the add_pn (or any) mask is active, the mask is computed once from
    # col_embed1/col_embed2 and reused across all 3 attention blocks, and
    # struct_trust_logits is used outside model.forward(). With
    # find_unused_parameters=True this trips DDP's reducer ("mark a variable
    # ready only once"). A static graph resolves it: the graph is identical
    # every iteration, and static_graph handles both multiply-used and unused
    # parameters correctly, so find_unused_parameters is no longer needed.
    if args.mask_type is not None:
        import tabicl._finetune.base as _base
        _orig_DDP = _base.DDP

        def _DDP_static(module, **kwargs):
            kwargs.pop("find_unused_parameters", None)
            ddp = _orig_DDP(module, **kwargs)
            ddp._set_static_graph()
            return ddp

        _base.DDP = _DDP_static
        if is_main:
            print("[ddp] static_graph enabled for masked row interaction", flush=True)

    # Skip validation (same as finetune_bx.py)
    clf._metric_improved = lambda current, best: True
    clf._validate_current_model = lambda *a, **kw: ValidationMetrics(primary=0.0, secondary={})

    # Patch model loading to install hook and struct loss params
    _original_load = clf._load_pretrained

    n_features = X_train.shape[1]

    def _patched_load(device):
        _original_load(device)
        # Always wrap row_interactor with MaskedRowInteraction so the §4.4
        # hypergraph-conv hook is available. mask_type="none" is a pass-through
        # (zero additive bias) for struct-loss-only / w/o-adp variants; the
        # explicit mask types add the adaptive-graph bias. This replaces the
        # old patch_aggregate_embeddings monkey-patch.
        from tabicl._model.masked_interaction import MaskedRowInteraction
        N = n_features + clf.model_.row_interactor.num_cls
        effective_mask = args.mask_type if args.mask_type is not None else "none"
        hg_conv = None
        if has_hypergraph and not args.no_hyper_conv:
            # Build the §4.4 convolution only when the prior carries the
            # consensus structure AND it is not disabled. Under --no_hyper_conv
            # we leave hg_conv=None so no θ parameters register (avoids dead
            # params under DDP static_graph and untrained-θ in the checkpoint).
            hg_conv = HypergraphConvolution(clf.model_.row_interactor.embed_dim)
            hg_conv.set_structure(A, omega)
        clf.model_.row_interactor = MaskedRowInteraction(
            base=clf.model_.row_interactor,
            mask_type=effective_mask,
            num_positions=N,
            mask_embed_dim=args.mask_embed_dim,
            mask_topk=args.mask_topk,
            mask_backend=args.mask_backend,
            hypergraph_conv=hg_conv,
            use_hypergraph_conv=not args.no_hyper_conv,
        )
        if is_main:
            hg_state = "ON" if (hg_conv is not None and not args.no_hyper_conv) else "OFF"
            print(f"[mask] type={effective_mask} N={N} embed_dim={args.mask_embed_dim} "
                  f"topk={args.mask_topk} hypergraph_conv={hg_state}", flush=True)

        # Plan I warm-start: load stage-1 (CE-only add_pn) weights into the
        # wrapped model so we start from the CE-optimal mask + row blocks.
        if args.init_mask_ckpt is not None:
            ck = torch.load(args.init_mask_ckpt, map_location=device, weights_only=False)
            sd = ck["state_dict"] if "state_dict" in ck else ck
            missing, unexpected = clf.model_.load_state_dict(sd, strict=False)
            if is_main:
                mask_loaded = [k for k in sd if k in MASK_PARAM_NAMES]
                print(f"[init] warm-started from {args.init_mask_ckpt}: "
                      f"mask params loaded={mask_loaded}, "
                      f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        # Register trust_logits on model for DDP sync + optimizer inclusion
        # (only on the g/learnable-trust path; the alpha path uses fixed α).
        if not use_alpha and args.learnable_trust:
            clf.model_.register_parameter("struct_trust_logits", struct_loss_module.trust_logits)
        # Move struct loss buffers/params to device
        struct_loss_module.to(device)
        if is_main:
            print("[struct] Hook installed; trust_logits registered on model" if not use_alpha
                  else "[struct] Hook installed; using fixed α (no trust_logits)", flush=True)

    clf._load_pretrained = _patched_load

    # Override _compute_batch_loss
    step_counter = [0]

    def _struct_compute_batch_loss(batch, model):
        logits = model(batch.X, batch.y_train.float())
        n_classes = int(batch.y_train.max().item()) + 1
        ce_loss = F.cross_entropy(
            logits[..., :n_classes].reshape(-1, n_classes),
            batch.y_query.long().reshape(-1),
        )

        raw_model = model.module if hasattr(model, "module") else model
        col_repr = raw_model.row_interactor._col_repr

        l_struct = struct_loss_module(col_repr)

        lam = compute_lambda(step_counter[0], total_steps, args.lambda_max, args.lambda_schedule)
        total_loss = ce_loss + lam * l_struct

        if is_main and step_counter[0] % 10 == 0:
            w = (struct_loss_module.alpha if struct_loss_module._use_alpha
                 else torch.sigmoid(struct_loss_module.trust_logits))
            print(f"  [step={step_counter[0]}] ce={ce_loss.item():.4f} struct={l_struct.item():.4f} "
                  f"λ={lam:.4f} λ*s={lam*l_struct.item():.4f} "
                  f"w=[{w.min().item():.3f},{w.max().item():.3f}]", flush=True)

        step_counter[0] += 1
        return total_loss

    clf._compute_batch_loss = _struct_compute_batch_loss

    # Train
    output_dir = Path(args.output_dir)
    clf.fit(X_train, y_train, output_dir=output_dir)

    if is_main:
        print(f"[struct] Done. Checkpoint: {output_dir / 'best.ckpt'}", flush=True)
        # Print final trust weights summary
        w = (struct_loss_module.alpha if struct_loss_module._use_alpha
             else torch.sigmoid(struct_loss_module.trust_logits)).detach().cpu()
        low_trust = (w < 0.5).sum().item()
        print(f"[struct] Final trust: min={w.min():.3f} max={w.max():.3f} "
              f"mean={w.mean():.3f} low(<0.5)={low_trust}/{len(w)}", flush=True)

    del clf
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
    try:
        if torch.cuda.is_available():
            print(f"[peak_gpu_gb] {torch.cuda.max_memory_allocated()/1e9:.4f}", flush=True)
    except Exception as _e:
        print(f"[peak_gpu_gb_err] {_e}", flush=True)
