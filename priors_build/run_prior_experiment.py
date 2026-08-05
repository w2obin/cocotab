"""Run a single prior-method experiment: fine-tune + eval on one TALENT dataset.

Usage:
    python run_prior_experiment.py \
        --gpu 3 --method conf_sharpen --seed 0 --dataset adult \
        --prior_dir /path/to/prior --output_dir /path/to/logs

Note: --gpu must be processed BEFORE torch imports, so it's parsed early.
"""

from __future__ import annotations

# ── EARLY GPU PINNING (before torch import) ──────────────────────────────────
import os as _os
import sys as _sys

# Parse --gpu from command line BEFORE any other imports
_gpu_id = None
for i, arg in enumerate(_sys.argv):
    if arg == "--gpu" and i + 1 < len(_sys.argv):
        _gpu_id = int(_sys.argv[i + 1])
        break
    if arg.startswith("--gpu="):
        _gpu_id = int(arg.split("=", 1)[1])
        break

if _gpu_id is not None:
    pass  # GPU pinning done after torch import via set_device

import argparse
import gc
import json
import logging
import math
import os
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("POSTHOG_DISABLED", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
import torch.nn.functional as F

# ── GPU pinning: use torch.cuda.set_device (works on both CUDA and PPU) ──
if _gpu_id is not None and torch.cuda.device_count() > 1:
    torch.cuda.set_device(_gpu_id)
    print(f"[gpu] pinned to device {_gpu_id} ({torch.cuda.get_device_name()})", flush=True)
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

# ── sklearn compat: tabicl passes ensure_all_finite=False (old API).
# sklearn 1.9 renames this to ensure_all_finite=True (default). Just strip the kwarg.
# Patch at module level BEFORE any tabicl imports.
import sklearn.utils.validation as _val
_orig_check_X_y = _val.check_X_y
_orig_check_array = _val.check_array
def _patched_check_X_y(*args, **kwargs):
    kwargs.pop('ensure_all_finite', None)
    kwargs.pop('force_all_finite', None)
    return _orig_check_X_y(*args, **kwargs)
def _patched_check_array(*args, **kwargs):
    kwargs.pop('ensure_all_finite', None)
    kwargs.pop('force_all_finite', None)
    return _orig_check_array(*args, **kwargs)
_val.check_X_y = _patched_check_X_y
_val.check_array = _patched_check_array

# Also patch sklearn.utils itself (tabicl imports from there)
import sklearn.utils as _su
_su.check_X_y = _patched_check_X_y
_su.check_array = _patched_check_array

# ── TabICL imports ──────────────────────────────────────────────────────────
from tabicl import FinetunedTabICLClassifier
from tabicl._finetune.data import count_chunks

# We need struct_loss and the UniqueFeatureFilter patch from the scripts dir
SCRIPTS_DIR = "/ossfs/workspace/tabicl-ppu/scripts"
sys.path.insert(0, SCRIPTS_DIR)
from struct_loss import ConsensusGatedStructLoss, DirectedStructLoss

# Disable UniqueFeatureFilter so all columns are preserved.
from tabicl._sklearn.preprocessing import UniqueFeatureFilter
UniqueFeatureFilter.__init__ = lambda self, threshold=0: setattr(self, 'threshold', 0)

# ── Constants ───────────────────────────────────────────────────────────────
CKPT_PATH = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval/ckpt/tabicl-classifier-v2-20260212.ckpt"
TALENT_DATA_DIR = "/mnt/aifordata-p/common/aifordata/340109/qwh/TALENT-main/datasets/data"
SEED = 0


# ── Data loading ────────────────────────────────────────────────────────────
def load_talent_data(name: str):
    """Load TALENT .npy dataset. Returns (X_train, y_train, X_test, y_test)."""
    data_dir = Path(TALENT_DATA_DIR) / name
    info = json.loads((data_dir / "info.json").read_text())

    # Features
    parts = []
    n_path = data_dir / "N_train.npy"
    c_path = data_dir / "C_train.npy"
    if n_path.exists():
        N = np.load(str(n_path), allow_pickle=True)
        parts.append(N.astype(np.float32))
    if c_path.exists():
        C_cat = np.load(str(c_path), allow_pickle=True)
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        parts.append(oe.fit_transform(C_cat).astype(np.float32))
    X_train = np.concatenate(parts, axis=1)

    # Test features
    parts_te = []
    n_path_te = data_dir / "N_test.npy"
    c_path_te = data_dir / "C_test.npy"
    if n_path_te.exists():
        N_te = np.load(str(n_path_te), allow_pickle=True)
        parts_te.append(N_te.astype(np.float32))
    if c_path_te.exists():
        C_cat_te = np.load(str(c_path_te), allow_pickle=True)
        oe_te = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        parts_te.append(oe_te.fit_transform(C_cat_te).astype(np.float32))
    X_test = np.concatenate(parts_te, axis=1)

    # Labels
    y_train = np.load(str(data_dir / "y_train.npy"), allow_pickle=True)
    y_test = np.load(str(data_dir / "y_test.npy"), allow_pickle=True)
    le = LabelEncoder()
    le.fit(np.concatenate([y_train, y_test]))
    y_train = le.transform(y_train).astype(np.int64)
    y_test = le.transform(y_test).astype(np.int64)

    # NaN handling: force to float32, replace NaN with 0
    import pandas as pd
    X_train = pd.DataFrame(X_train).astype(float).fillna(0.0).values.astype(np.float32)
    X_test = pd.DataFrame(X_test).astype(float).fillna(0.0).values.astype(np.float32)

    return X_train, y_train, X_test, y_test, info


# ── Lambda schedule ─────────────────────────────────────────────────────────
def compute_lambda(step: int, total_steps: int, lambda_max: float, schedule: str,
                   warmup_frac: float = 0.5) -> float:
    progress = step / max(total_steps, 1)
    if schedule == "linear":
        return lambda_max * (1.0 - progress)
    elif schedule == "cosine":
        return lambda_max * 0.5 * (1.0 + math.cos(math.pi * progress))
    elif schedule == "warmup":
        return lambda_max * min(1.0, progress / max(warmup_frac, 1e-9))
    else:
        return lambda_max


# ── Monkey-patch to capture column representations ───────────────────────────
def patch_aggregate_embeddings(model):
    ri = model.row_interactor
    if ri.recompute:
        raise RuntimeError("Struct loss hook does not support gradient checkpointing")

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


# ── Main ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True,
                   choices=["block", "conf_sharpen", "topk", "directed"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--prior_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lambda_max", type=float, default=0.003)
    p.add_argument("--lambda_schedule", default="warmup")
    p.add_argument("--warmup_frac", type=float, default=0.5)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--max_data_size", type=int, default=10000)
    p.add_argument("--gpu", type=int, default=None,
                   help="GPU device ID (uses torch.cuda.set_device)")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Setup logging ───────────────────────────────────────────────────────
    log_dir = Path(args.output_dir) / args.method / str(args.seed)
    log_dir.mkdir(parents=True, exist_ok=True)
    result_path = log_dir / f"{args.dataset}.json"
    log_path = log_dir / f"{args.dataset}.log"

    if result_path.exists():
        # Re-run if previous result was an error
        try:
            with open(result_path) as f:
                prev = json.load(f)
            if prev.get("status") != "ERROR":
                print(f"[SKIP] {result_path} already exists", flush=True)
                return
            else:
                print(f"[RERUN] previous ERROR, retrying: {result_path}", flush=True)
        except (json.JSONDecodeError, KeyError):
            pass  # corrupt file, re-run

    # File logger
    fh = logging.FileHandler(str(log_path))
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger().addHandler(fh)
    logging.getLogger().setLevel(logging.INFO)

    t_start = time.time()
    print(f"[start] method={args.method} seed={args.seed} dataset={args.dataset}", flush=True)

    try:
        # ── Load data ───────────────────────────────────────────────────────
        X_train, y_train, X_test, y_test, info = load_talent_data(args.dataset)
        n_features = X_train.shape[1]
        n_classes = len(np.unique(y_train))
        print(f"[data] {args.dataset}: X_train={X_train.shape} X_test={X_test.shape} "
              f"n_classes={n_classes}", flush=True)

        # ── Load prior ──────────────────────────────────────────────────────
        prior_path = Path(args.prior_dir) / args.method / f"{args.dataset}.pt"
        prior = torch.load(str(prior_path), map_location="cpu")

        if args.method == "directed":
            D = prior["D"]
            g = prior["g"]
            print(f"[prior] directed: D={D.shape}, g=[{g.min():.3f},{g.max():.3f}]", flush=True)
        else:
            S = prior["S"]
            g = prior["g"]
            print(f"[prior] {args.method}: S={S.shape}, g=[{g.min():.3f},{g.max():.3f}]", flush=True)

        # ── Build struct loss ───────────────────────────────────────────────
        if args.method == "directed":
            ck_cfg = torch.load(CKPT_PATH, map_location="cpu", weights_only=False).get("config", {})
            embed_dim = int(ck_cfg.get("embed_dim", 128))
            struct_loss_module = DirectedStructLoss(
                D=D, g=g, embed_dim=embed_dim, dir_dim=64,
                tau=args.tau, learnable_trust=True, max_rows=512,
            )
        else:
            struct_loss_module = ConsensusGatedStructLoss(
                S=S, g=g, tau=args.tau, learnable_trust=True, max_rows=512,
            )

        # ── Build classifier ────────────────────────────────────────────────
        clf = FinetunedTabICLClassifier(
            epochs=args.epochs,
            learning_rate=args.lr,
            n_estimators_finetune=2,
            n_estimators_validation=2,
            n_estimators_inference=4,
            early_stopping=True,
            patience=10,
            eval_metric="roc_auc",
            max_data_size=args.max_data_size,
            model_path=CKPT_PATH,
            allow_auto_download=False,
            freeze_col=False,
            freeze_row=False,
            freeze_icl=False,
            random_state=args.seed,
            verbose=True,
        )

        # ── Patch model loading to inject struct loss ───────────────────────
        _original_load = clf._load_pretrained

        def _patched_load(device):
            _original_load(device)
            # Install add_raw mask
            from tabicl._model.masked_interaction import MaskedRowInteraction
            N = n_features + clf.model_.row_interactor.num_cls
            clf.model_.row_interactor = MaskedRowInteraction(
                base=clf.model_.row_interactor,
                mask_type="add_raw",
                num_positions=N,
                mask_embed_dim=32,
                mask_topk=3,
            )
            # Move struct loss to device and register on model
            struct_loss_module.to(device)
            if args.method == "directed":
                clf.model_.register_parameter("struct_trust_logits", struct_loss_module.trust_logits)
                clf.model_.register_parameter("struct_W_src", struct_loss_module.W_src.weight)
                clf.model_.register_parameter("struct_W_tgt", struct_loss_module.W_tgt.weight)
            else:
                clf.model_.register_parameter("struct_trust_logits", struct_loss_module.trust_logits)
            print(f"[struct] Hook installed, mask=add_raw, trust_logits registered", flush=True)

        clf._load_pretrained = _patched_load

        # ── Static graph DDP for masked interaction ─────────────────────────
        import tabicl._finetune.base as _base
        _orig_DDP = _base.DDP

        def _DDP_static(module, **kwargs):
            kwargs.pop("find_unused_parameters", None)
            ddp = _orig_DDP(module, **kwargs)
            ddp._set_static_graph()
            return ddp

        _base.DDP = _DDP_static

        # ── Override _compute_batch_loss ────────────────────────────────────
        total_steps = args.epochs * max(1, count_chunks(len(X_train), args.max_data_size))
        step_counter = [0]

        def _struct_compute_batch_loss(batch, model):
            logits = model(batch.X, batch.y_train.float())
            nc = int(batch.y_train.max().item()) + 1
            ce_loss = F.cross_entropy(
                logits[..., :nc].reshape(-1, nc),
                batch.y_query.long().reshape(-1),
            )
            raw_model = model.module if hasattr(model, "module") else model
            col_repr = raw_model.row_interactor._col_repr
            l_struct = struct_loss_module(col_repr)
            lam = compute_lambda(step_counter[0], total_steps, args.lambda_max,
                                 args.lambda_schedule, args.warmup_frac)
            total_loss = ce_loss + lam * l_struct
            step_counter[0] += 1
            return total_loss

        clf._compute_batch_loss = _struct_compute_batch_loss

        # ── Train ───────────────────────────────────────────────────────────
        print(f"[fit] starting fit on {len(X_train)} rows, {args.epochs} epochs", flush=True)
        clf.fit(X_train, y_train)
        print(f"[fit] done in {time.time() - t_start:.0f}s", flush=True)

        # ── Evaluate ────────────────────────────────────────────────────────
        # Predict on test set (chunked if needed)
        chunk_size = 50000
        if len(X_test) > chunk_size:
            probas = []
            for i in range(0, len(X_test), chunk_size):
                chunk = X_test[i:i + chunk_size]
                probas.append(clf.predict_proba(chunk))
            proba = np.concatenate(probas)
        else:
            proba = clf.predict_proba(X_test)

        if n_classes == 2:
            auc = roc_auc_score(y_test, proba[:, 1])
            acc = accuracy_score(y_test, proba.argmax(axis=1))
        else:
            auc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
            acc = accuracy_score(y_test, proba.argmax(axis=1))

        elapsed = time.time() - t_start
        print(f"[eval] AUC={auc:.4f} ACC={acc:.4f} ({elapsed:.0f}s)", flush=True)

        # ── Save result ─────────────────────────────────────────────────────
        result = {
            "method": args.method,
            "seed": args.seed,
            "dataset": args.dataset,
            "auc": float(auc),
            "acc": float(acc),
            "time_s": float(elapsed),
            "n_features": n_features,
            "n_classes": n_classes,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
        with open(result_path, "w") as f:
            json.dump(result, f)
        print(f"[done] -> {result_path}", flush=True)

    except Exception as e:
        elapsed = time.time() - t_start
        error_result = {
            "method": args.method,
            "seed": args.seed,
            "dataset": args.dataset,
            "status": "ERROR",
            "error": str(e),
            "time_s": float(elapsed),
        }
        with open(result_path, "w") as f:
            json.dump(error_result, f)
        print(f"[ERROR] {args.dataset}: {e}", flush=True)
        import traceback
        traceback.print_exc()

    finally:
        del clf
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()