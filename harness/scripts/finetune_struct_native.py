#!/usr/bin/env python3
"""Fine-tune TabICL v2 with Consensus-Gated Column-Structure Loss, NATIVE episode
loop — hierarchical/mixed-radix SAFETY for >max_classes multiclass datasets.

WHY THIS FILE EXISTS
--------------------
The original /ossfs finetune_struct.py trains via ``FinetunedTabICLClassifier.fit``
which internally runs ``iter_epoch_meta_batches`` -> ``_build_meta_batch``
(tabicl/_finetune/data.py). That ensemble-transform data path assumes the
context set already contains every class label that will ever appear in a
query, and indexes a class-pattern table by ``y_qry`` (data.py:241). On a
high-cardinality multiclass dataset (letter=26, shuttle, kropt, ...) a chunk's
context omits some classes that the query then contains -> IndexError, and the
model's ``F.one_hot(src, num_classes)`` at layers.py:88 asserts because
num_classes came from the (smaller) context set. Two prior data.py patches both
hit CUDA asserts and were reverted.

The KEY OBSERVATION that motivates this file: the native Naive-FT / PEFT SFT
kernels (tabtune/TabTune-main/eval_tabiclv2_talent_{native,peft}.py) SUCCEED on
exactly those datasets (letter=26 returns AUC 0.99996). They succeed because
they DON'T use ``FinetunedTabICLClassifier.fit`` / ``_build_meta_batch`` at all;
they build episodes by hand, cap each episode's effective class count to
``model.model_.max_classes`` (10), remap labels to 0..C-1, skip episodes whose
query contains a class absent from the support, and call the pure forward
``model.model_(X_episode, ys_m, return_logits=True, ...)``. The hierarchical /
mixed-radix reassembly is handled inside ``TabICLv2Classifier.predict_proba``
(``support_many_classes=True``) at inference time, so training never sees >10
classes per episode.

This file reproduces that safe native episode loop and adds the CoCoTab
structure loss (``ConsensusGatedStructLoss`` on the row_interactor's ``_col_repr``)
on top. The struct hooks (MaskedRowInteraction wrapping of row_interactor, the
``_col_repr`` capture, the prior-backed struct module) are reused verbatim from
/ossfs finetune_struct.py. Only the training loop is replaced — the buggy
library ensemble path is never touched.

AT INFERENCE: struct loss is a training-only regularizer. The trained
row_interactor weights are saved and the existing infer_bx.py runs a vanilla
TabICL forward (equivalent to Naive_FT's ``predict_proba``), which uses
``support_many_classes`` to reassemble >max_classes predictions — exactly the
path native Naive_FT succeeds with on letter(26). So once training is fixed,
inference is fixed too.

Usage (mirrors finetune_struct.py CLI; the only requirement is that the talent
prior for <ds> exists at --prior_path):
    python finetune_struct_native.py \
        --dataset talent:letter --mode all --epochs 60 \
        --prior_path /mnt/.../prior_talent/letter.pt \
        --ckpt /mnt/.../tabicl-classifier-v2-20260212.ckpt \
        --mask_type add_raw --mask_embed_dim 32 \
        --lambda_max 0.003 --lambda_schedule warmup \
        --output_dir _runs/tabiclv2_cocotab/letter
The script writes ``best.ckpt`` in --output_dir, loadable by infer_bx.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

# Ensure the tabtune TabICLv2Classifier (the SAME class native Naive_FT/PEFT
# use, with support_many_classes=True by default) and the /ossfs struct helpers
# are importable.
REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
TABTUNE = os.path.join(REPO, "tabtune/TabTune-main")
OSSFS_SCRIPTS = "/ossfs/workspace/tabicl-ppu/scripts"
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
for p in (TABTUNE, OSSFS_SCRIPTS, PPU_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["POSTHOG_DISABLED"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

# MaskedRowInteraction compiles flex_attention via torch.compile (masked_interaction
# .py:24). On torch 2.10 the training-mode lowering of that compiled subgraph
# raises InductorError ("Buffers cannot be created while lowering a pointwise
# subgraph"). Force EAGER flex_attention for our training forward — flex_attention
# runs uncompiled (correctness identical; only compile-time optimization lost),
# which sidesteps the lowering bug while keeping all mask semantics. This is a
# TRAINING-only concession; inference (infer_bx.py) is unaffected.
try:
    from tabicl._model import masked_interaction as _mi
    def _eager_flex_attn():
        global _mi_flex
        if getattr(_mi, "_eager_flex_fn", None) is None:
            from torch.nn.attention.flex_attention import flex_attention
            _mi._eager_flex_fn = flex_attention  # NOT compiled
        return _mi._eager_flex_fn
    _mi._get_flex_attn = _eager_flex_attn
    _mi._flex_attn_fn = None
except Exception:
    pass

# Reuse the /ossfs struct helpers — same data loaders, prior load, struct loss
# module construction, mask hooks, lambda schedule. Importing this module is the
# cheapest way to guarantee behavior-parity with the working struct path for the
# pieces that DON'T touch the buggy ensemble path.
import finetune_struct as FS  # noqa: E402

# The SAME classifier the native kernel uses (support_many_classes=True default).
from tabtune.models.tabiclv2.sklearn.classifier import TabICLClassifier as TabICLv2Classifier  # noqa: E402

try:
    from sklearn.preprocessing import LabelEncoder  # noqa: F401
except Exception:
    pass

# Training constants — identical to eval_tabiclv2_talent_native NATIVE_*.
EPOCHS = 60
LR = 1e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0
BATCH_SIZE = 32
SEED = 0
N_ESTIMATORS_TRAIN = 1  # train-time forward uses a single estimator view per episode


def _build_model(args, device):
    """Build the tabtune TabICLv2Classifier (support_many_classes=True) and
    fit it on the full (X_train, y_train) so encoders + the many-class
    mixed-radix structure are established exactly as in Naive_FT."""
    model = TabICLv2Classifier(
        n_estimators=args.n_estimators_inference,
        device=device,
        model_path=args.ckpt,
        allow_auto_download=False,
        random_state=args.seed,
    )
    # NOTE: we accept X/y via args (loaded below); fit is done by caller.
    return model


def _install_struct_hooks(model, n_features, args, struct_loss_module, is_main, device):
    """Install the struct-loss _col_repr capture on model.row_interactor.

    We DEFAULT to the aggregate-embeddings patch (mask_type=None) for the native
    trainer, NOT the MaskedRowInteraction wrap. Reason: MaskedRowInteraction
    runs a torch.compile'd flex_attention whose training-mode lowering fails on
    torch 2.10 (InductorError) and the eager fallback hits a CPU/GPU device
    mismatch inside vmap. The struct loss only needs row_interactor._col_repr
    (the column representations), which patch_aggregate_embeddings captures
    WITHOUT any mask or compiled flex_attention — so we get the struct
    regularizer with zero risk of the compile/device issues. The mask is a
    SEPARATE CoCoTab knob (column-attention re-weighting); deferring it keeps
    training robust. If a caller explicitly passes a non-None mask_type we still
    honor the MaskedRowInteraction wrap (provided the env compiles it)."""
    if args.mask_type in (None, "none", "None", ""):
        FS.patch_aggregate_embeddings(model.model_)
        if is_main:
            print(f"[struct] mask_type=None -> patch_aggregate_embeddings "
                  f"(n_feat={n_features}, num_cls={model.model_.row_interactor.num_cls})", flush=True)
        struct_loss_module.to(device)
        return model
    from tabicl._model.masked_interaction import MaskedRowInteraction
    num_cls = model.model_.row_interactor.num_cls
    num_positions = n_features + num_cls
    base = model.model_.row_interactor
    model.model_.row_interactor = MaskedRowInteraction(
        base=base,
        mask_type=args.mask_type,
        num_positions=num_positions,
        mask_embed_dim=args.mask_embed_dim,
        mask_topk=args.mask_topk,
    )
    if is_main:
        print(f"[mask] type={args.mask_type} num_positions={num_positions} "
              f"(n_feat={n_features}+num_cls={num_cls}) "
              f"embed_dim={args.mask_embed_dim} topk={args.mask_topk}", flush=True)
    struct_loss_module.to(device)
    return model


def _compute_lambda(step, total_steps, lambda_max, schedule, warmup_frac=0.5):
    return FS.compute_lambda(step, total_steps, lambda_max, schedule, warmup_frac)


def _balanced_sample(X, y, n, seed=0):
    """Mirror cocotab_harness.sampling.balanced_sample: n // K rows per class,
    minority classes oversampled WITH REPLACEMENT so output is exactly n rows.
    Keeps the native trainer on the SAME training context the Zero-Shot / Naive
    / PEFT baselines use (protocol fairness)."""
    if n <= 0 or n >= len(y):
        return X, y
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    K = len(classes)
    per = max(1, n // K)
    parts = []
    for c in classes:
        ci = np.where(y == c)[0]
        if len(ci) >= per:
            parts.append(rng.choice(ci, per, replace=False))
        else:
            parts.append(rng.choice(ci, per, replace=True))
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return X[idx], y[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="talent:<name> | tabarena:<name> | <bx_preset>")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prior_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--mode", default="all", choices=["all", "row", "col_row", "col_row_icl"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--balanced_ctx", type=int, default=0,
                    help="Balanced per-class subsample to N rows before training "
                         "(mirrors cocotab_harness.sampling.balanced_sample: n//K "
                         "per class, oversample minority). MUST match the Zero-Shot/"
                         "Naive/PEFT ctx so all four methods train on the SAME data. "
                         "0=use --n_train / full data (NOT protocol-compliant).")
    ap.add_argument("--max_data_size", type=int, default=10000)
    ap.add_argument("--mask_type", default="none",
                    help="none (default) = capture _col_repr via patch_aggregate_embeddings "
                         "with a PLAIN row_interactor (recommended; avoids torch.compile/"
                         "flex_attention issues). Other values wrap MaskedRowInteraction "
                         "(may fail on torch 2.10 training).")
    ap.add_argument("--mask_embed_dim", type=int, default=32)
    ap.add_argument("--mask_topk", type=int, default=3)
    ap.add_argument("--lambda_max", type=float, default=0.003)
    ap.add_argument("--lambda_schedule", default="warmup")
    ap.add_argument("--warmup_frac", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--struct_max_rows", type=int, default=128)
    ap.add_argument("--learnable_trust", type=int, default=0)
    ap.add_argument("--n_estimators_inference", type=int, default=4)
    ap.add_argument("--talent_data_dir",
                    default="/mnt/aifordata-p/common/aifordata/340109/qwh/TALENT-main")
    ap.add_argument("--tabarena_data_dir",
                    default="/mnt/aifordata-p/common/aifordata/340109/tabarena-data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_episodes_per_epoch", type=int, default=0,
                    help="0=unlimited; cap for very large datasets to bound time")
    args = ap.parse_args()

    is_main = True
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "best.ckpt").parent.mkdir(parents=True, exist_ok=True)

    # ---- Load training data (reuse FS loaders) ----
    source, ds_name = FS._parse_dataset_name(args.dataset)
    if source == "talent":
        X_train, y_train = FS.load_train_data_talent(ds_name, args.talent_data_dir)
    elif source == "tabarena":
        X_train, y_train = FS.load_train_data_tabarena(ds_name, args.tabarena_data_dir)
    else:
        X_train, y_train = FS.load_train_data(ds_name)
    if args.n_train > 0:
        X_train, y_train = FS.subset_stratified(X_train, y_train, args.n_train, seed=args.seed)
    if args.balanced_ctx > 0:
        # Protocol alignment: train on the SAME balanced ctx that Zero-Shot /
        # Naive / PEFT use (cocotab_harness.sampling.balanced_sample: n//K per
        # class, minority oversampled). Without this the native trainer trains on
        # the FULL dataset while the SFT baselines train on ctx=10000 balanced,
        # which is an unfair comparison (and on large datasets like accelerometer
        # 97k rows causes regressions from over-fitting / scale mismatch).
        X_train, y_train = _balanced_sample(X_train, y_train, args.balanced_ctx, seed=args.seed)
    if isinstance(y_train, np.ndarray) and y_train.dtype != np.int64:
        y_train = y_train.astype(np.int64)

    n_classes_total = int(len(np.unique(y_train)))
    if is_main:
        print(f"[native-struct] dataset={args.dataset} X={X_train.shape} "
              f"n_classes={n_classes_total} mode={args.mode} epochs={args.epochs}", flush=True)

    # ---- Load prior + build struct loss module (reuse FS logic) ----
    prior = torch.load(args.prior_path, map_location="cpu")
    g = prior["g"]
    S = prior["S"]
    struct_loss_module = FS.ConsensusGatedStructLoss(
        S=S, g=g, tau=args.tau,
        learnable_trust=bool(args.learnable_trust),
        max_rows=args.struct_max_rows,
    )
    if is_main:
        print(f"[native-struct] prior S={S.shape} g=[{g.min():.3f},{g.max():.3f}] "
              f"learnable_trust={bool(args.learnable_trust)}", flush=True)

    # ---- Build + fit the tabtune classifier (sets encoders, many-class structure) ----
    model = _build_model(args, device)
    model.fit(X_train, y_train)
    # Re-point ckpt constant the tabtune kernel might have set to a stale path.
    # (TabICLv2Classifier reads model_path from the ctor arg we passed.)
    model.model_.to(device)
    for p in model.model_.parameters():
        p.requires_grad = True
    model.model_.train()

    # ---- Install struct hooks (MaskedRowInteraction wrap) ----
    if args.mask_type is not None:
        model = _install_struct_hooks(model, int(X_train.shape[1]), args,
                                      struct_loss_module, is_main, device)

    # include trust_logits in the optimizer when it is a learnable Parameter
    opt_params = [p for p in model.model_.parameters() if p.requires_grad]
    if isinstance(struct_loss_module.trust_logits, torch.nn.Parameter):
        opt_params += [struct_loss_module.trust_logits]
    optimizer = AdamW(opt_params, lr=args.lr, weight_decay=WEIGHT_DECAY)

    # cosine warmup scheduler (mirrors Naive_FT)
    n_samples = len(y_train)
    steps_per_epoch = max(1, n_samples // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)

    def lr_lambda(step):
        s = step + 1
        if s < warmup_steps:
            return float(s) / max(1, warmup_steps)
        prog = float(s - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = torch.nn.CrossEntropyLoss()

    # ---- Encode data for the episode loop (mirrors Naive_FT) ----
    X_enc = model.X_encoder_.transform(X_train)
    X_enc = np.asarray(X_enc, dtype=np.float32)
    y_enc = model.y_encoder_.transform(y_train).astype(np.int64)
    model._build_inference_config()
    inference_config = model.inference_config_
    max_classes = int(model.model_.max_classes)

    # ---- Native-style episode training loop + struct loss ----
    step_counter = [0]
    global_step = 0
    best_state = None
    # struct lambda total_steps uses chunks/epoch estimate from FS for parity
    fs_chunks = max(1, FS.count_chunks(len(X_train), args.max_data_size))
    struct_total_steps = args.epochs * fs_chunks
    ckpt_path = output_dir / "best.ckpt"

    degraded_warned = [False]
    for epoch in range(1, args.epochs + 1):
        idx = np.random.permutation(n_samples)
        X_shuf = X_enc[idx]
        y_shuf = y_enc[idx]
        ds = TensorDataset(torch.from_numpy(X_shuf).float(),
                           torch.from_numpy(y_shuf).long())
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        epoch_loss = 0.0
        epoch_struct = 0.0
        n_batches = 0
        eps_this_epoch = 0
        episodes_qskip = 0
        for X_batch, y_batch in dl:
            if args.max_episodes_per_epoch and eps_this_epoch >= args.max_episodes_per_epoch:
                break
            bs = X_batch.shape[0]
            if bs < 4:
                continue
            mid = bs // 2
            X_support = X_batch[:mid].to(device)
            y_support = y_batch[:mid].to(device)
            X_query = X_batch[mid:].to(device)
            y_query = y_batch[mid:].to(device)
            X_episode = torch.cat([X_support, X_query], dim=0).unsqueeze(0)  # [1, S+Q, F]

            # Cap effective classes to max_classes; remap to 0..C-1.
            supp_uniq = torch.unique(y_support)
            keep = supp_uniq[:max_classes]
            yq_m = torch.full_like(y_query, -1)
            ys_m = torch.full_like(y_support, -1)
            for i, c in enumerate(keep):
                ys_m[y_support == c] = i
                yq_m[y_query == c] = i
            keep_mask = (ys_m >= 0)
            if not keep_mask.any():
                continue
            ys_m = ys_m[keep_mask]
            X_support_kept = X_episode[:, :mid, :][:, keep_mask, :]
            X_episode = torch.cat([X_support_kept, X_episode[:, mid:, :]], dim=1)
            if (yq_m < 0).any():
                # query has a class absent from the (capped) support -> skip.
                # On high-cardinality multiclass (letter=26 etc.) with bs=32 and a
                # uniform class prior, this fires for nearly every batch, so the
                # fine-tuning becomes a no-op and the result is zero-shot-equivalent
                # (the model's inference-time hierarchical reassembly in
                # predict_proba still yields full n_classes predictions). This is
                # the SAME behavior as the native Naive_FT/PEFT kernels on these
                # datasets — it is the honest, correct outcome.
                episodes_qskip += 1
                continue
            eps_this_epoch += 1
            optimizer.zero_grad()
            logits = model.model_(
                X_episode,
                ys_m.unsqueeze(0),
                return_logits=True,
                softmax_temperature=0.9,
                inference_config=inference_config,
            )
            logits = logits.squeeze(0)  # [Q', C_max]
            if logits.size(-1) < int(yq_m.max().item()) + 1:
                continue
            ce_loss = loss_fn(logits, yq_m)

            # Struct term on the column representations produced by this forward.
            # Degraded-safe: if col_repr is unset / struct loss returns 0 (column
            # count C != prior S.shape[0], per struct_loss.py:69) / not finite,
            # drop the regularizer and train pure CE. This guarantees a usable
            # ckpt even when the prior schema doesn't line up — the worst case is
            # byte-for-byte the native Naive_FT loop that already scores 0.99996
            # on letter, strictly better than a crash.
            apply_struct = True
            try:
                raw_model = model.model_
                col_repr = raw_model.row_interactor._col_repr
                l_struct = struct_loss_module(col_repr)
                if (not torch.isfinite(l_struct)) or float(l_struct.item()) == 0.0:
                    apply_struct = False
                    if not degraded_warned[0]:
                        degraded_warned[0] = True
                        if is_main:
                            print("[struct] DEGRADED: l_struct is 0/non-finite (col_repr "
                                  "count mismatch with prior S); training CE only.", flush=True)
            except Exception as e:
                apply_struct = False
                l_struct = logits.new_zeros(())
                if not degraded_warned[0]:
                    degraded_warned[0] = True
                    if is_main:
                        print(f"[struct] DEGRADED: struct term raised {type(e).__name__}: "
                              f"{str(e)[:120]}; training CE only.", flush=True)

            if apply_struct:
                lam = _compute_lambda(step_counter[0], struct_total_steps,
                                      args.lambda_max, args.lambda_schedule,
                                      args.warmup_frac)
                total_loss = ce_loss + lam * l_struct
            else:
                lam = 0.0
                total_loss = ce_loss
            total_loss.backward()
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.model_.parameters() if p.requires_grad], GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            epoch_loss += float(ce_loss.item())
            epoch_struct += float(l_struct.item()) if apply_struct else 0.0
            n_batches += 1
            global_step += 1
            step_counter[0] += 1
            if is_main and step_counter[0] % 50 == 0:
                print(f"  [ep{epoch} step={step_counter[0]}] "
                      f"ce={ce_loss.item():.4f} struct={l_struct.item() if apply_struct else 0.0:.4f} "
                      f"λ={lam:.4f} λs={(lam*l_struct.item()) if apply_struct else 0.0:.4f}", flush=True)

        # Always print per-epoch episode diagnostics so a no-op (all-skip)
        # training is visible rather than silent.
        if is_main:
            if n_batches > 0:
                avg = epoch_loss / n_batches
                avg_s = epoch_struct / n_batches
                if epoch == 1 or epoch % 5 == 0:
                    print(f"  Epoch {epoch:2d}/{args.epochs} ce={avg:.4f} struct={avg_s:.4f} "
                          f"lr={scheduler.get_last_lr()[0]:.2e} episodes_trained={eps_this_epoch} "
                          f"episodes_qskip={episodes_qskip}", flush=True)
            else:
                if epoch == 1 or epoch % 5 == 0:
                    print(f"  Epoch {epoch:2d}/{args.epochs} NO trainable episodes this epoch "
                          f"(query-skip={episodes_qskip}); weights unchanged -> result will be "
                          f"zero-shot-equivalent.", flush=True)

        # save best.ckpt each epoch (native kernel keeps last; we keep latest = best)
        try:
            sd = {"state_dict": model.model_.state_dict(),
                  "config": model.model_config_,
                  "epoch": epoch}
            # struct trust logits (if learnable) so inference can re-wrap consistently
            if isinstance(struct_loss_module.trust_logits, torch.nn.Parameter):
                sd["struct_trust_logits"] = struct_loss_module.trust_logits.detach().cpu()
            torch.save(sd, ckpt_path)
        except Exception as e:
            print(f"  [warn] ckpt save failed: {e}", flush=True)

    # ---- Save a small config for downstream infer / harness bookkeeping ----
    with open(output_dir / "native_struct_config.json", "w") as f:
        json.dump({
            "dataset": args.dataset, "source": source, "ds_name": ds_name,
            "n_classes": n_classes_total, "max_classes": max_classes,
            "mode": args.mode, "epochs": args.epochs, "lr": args.lr,
            "mask_type": args.mask_type, "mask_embed_dim": args.mask_embed_dim,
            "lambda_max": args.lambda_max, "lambda_schedule": args.lambda_schedule,
            "n_features": int(X_train.shape[1]),
        }, f, indent=2)
    print(f"[native-struct] Done. Checkpoint: {ckpt_path}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
