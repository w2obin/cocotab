"""CoCoTab ablation + sensitivity driver for insurance datasets (TabICL v2).

A generalised sibling of run_structraw_bx.py that exposes the mask / struct-loss
hyperparameters and the prior path on the CLI so the paper's Table 5 ablation
variants and the Figure 6 d_m / λ sensitivity sweeps can be run with one entry
point.

Ablation variants (Table 5), all on TabICL v2, ctx=2000 balanced train + 50k
stratified test:
  w/o adp    → --mask_type none      (struct loss only, no adaptive-graph bias)
  one        → --mask_type one        (single embedding Γ=softmax(relu(B B^T)))
  direct     → --mask_type direct     (MTGNN directed Γ=softmax(relu(tanh(B1B2^T-B2B1^T))))
  w/o hyper  → --lambda_max 0         (drop struct loss; keep mask)
  statistic  → --prior_path <pearson.pt>  (Pearson prior instead of LLM)
  single     → --prior_path <k1_prior.pt> (single LLM query, no agentic loop)
  CoCoTab    → defaults (add_raw mask + LLM K=10 prior + λ)

Sensitivity (Figure 6): sweep --mask_embed_dim {8,16,32,64} and
--lambda_max {0,0.003,0.01,0.03} on Long-Term + Hospitalization.

Output JSON (one per cell): tag, variant, dataset, ctx, auc, acc, train_time_s,
test_time_s, peak_gpu_gb, n_trainable_params, plus the full HP config for provenance.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
PPU_SCRIPTS = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/scripts"
TABICL_CKPT = "/mnt/aifordata2026-p/common/aifordata/340109/tab_bench/ckpt/tabicl-classifier-v2-20260212.ckpt"
PRIOR_DIR = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval/prior_talent"
SHADOW_ROOT = os.path.join(REPO, "cocotab_harness", "_runs", "shadow_csv")
os.makedirs(SHADOW_ROOT, exist_ok=True)

_LABEL = {"yiwai": "if_dead", "changqi": "cls_label", "yiliao": "cls_label", "chongwu": "is_valid_rpt"}
_ORIG_DIR = lambda d: f"/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/{d}"


def _balanced_idx(y, n, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y != 1)[0]
    half = n // 2
    p = rng.choice(pos, min(half, len(pos)), replace=False) if len(pos) else np.array([], dtype=int)
    ng = rng.choice(neg, min(n - len(p), len(neg)), replace=False) if len(neg) else np.array([], dtype=int)
    idx = np.concatenate([p, ng]); rng.shuffle(idx); return idx


def _strat_idx(y, n, seed=0):
    """Stratified subsample preserving class ratio."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    parts = []
    for c in classes:
        ci = np.where(y == c)[0]
        ratio = len(ci) / len(y)
        k = min(max(1, int(round(n * ratio))), len(ci))
        parts.append(rng.choice(ci, k, replace=False))
    idx = np.concatenate(parts); rng.shuffle(idx); return idx


def _write_shadow_train(dataset, ctx, strategy, seed=0):
    label = _LABEL[dataset]
    src = f"{_ORIG_DIR(dataset)}/bx_{dataset}_data_train.csv"
    print(f"[shadow-tr] reading {src} ...", flush=True)
    t0 = time.time(); df = pd.read_csv(src)
    print(f"[shadow-tr] {df.shape} in {time.time()-t0:.1f}s", flush=True)
    y = df[label].to_numpy(dtype=np.int64)
    idx = _balanced_idx(y, ctx, seed) if strategy == "balanced" else _strat_idx(y, ctx, seed)
    sub = df.iloc[idx]
    d = os.path.join(SHADOW_ROOT, f"{dataset}_ctx{ctx}_{strategy}")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"bx_{dataset}_data_train.csv")
    sub.to_csv(out, index=False)
    ys = sub[label].to_numpy(dtype=np.int64)
    npos = int((ys == 1).sum()); nneg = int((ys != 1).sum())
    print(f"[shadow-tr] wrote {out} pos={npos} neg={nneg}", flush=True)
    del df, sub; gc.collect()
    return d, len(idx), npos, nneg


def _write_shadow_test(dataset, n, seed=0):
    label = _LABEL[dataset]
    src = f"{_ORIG_DIR(dataset)}/bx_{dataset}_data_test.csv"
    print(f"[shadow-te] reading {src} ...", flush=True)
    t0 = time.time(); df = pd.read_csv(src)
    print(f"[shadow-te] {df.shape} in {time.time()-t0:.1f}s", flush=True)
    y = df[label].to_numpy(dtype=np.int64)
    idx = _strat_idx(y, n, seed)
    sub = df.iloc[idx]
    d = os.path.join(SHADOW_ROOT, f"{dataset}_test{n}")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"bx_{dataset}_data_test.csv")
    sub.to_csv(out, index=False)
    print(f"[shadow-te] wrote {out} {sub.shape}", flush=True)
    del df, sub; gc.collect()
    return out


def _run_train(dataset, shadow_dir, ctx, epochs, prior_path, work_dir,
               mask_type, mask_embed_dim, mask_topk, lambda_max, lambda_schedule,
               tau, struct_max_rows, struct_mode, no_conv=False):
    """Invoke finetune_struct.py in-process (monkey-patch DATASET_CONFIGS dir)."""
    if PPU_SRC not in sys.path: sys.path.insert(0, PPU_SRC)
    if PPU_SCRIPTS not in sys.path: sys.path.insert(0, PPU_SCRIPTS)
    import finetune_struct as FS
    cfg = FS.DATASET_CONFIGS[dataset]; cfg_prev = dict(cfg)
    cfg["dir"] = shadow_dir
    argv_bak = sys.argv
    argv = ["finetune_struct.py",
            "--dataset", dataset, "--mode", struct_mode, "--epochs", str(epochs),
            "--prior_path", prior_path,
            "--lambda_max", str(lambda_max), "--lambda_schedule", lambda_schedule,
            "--tau", str(tau),
            "--struct_max_rows", str(struct_max_rows),
            "--ckpt", TABICL_CKPT, "--output_dir", work_dir,
            "--max_data_size", str(ctx), "--ctx_query_ratio", "0.2"]
    if mask_type and mask_type != "none":
        argv += ["--mask_type", mask_type, "--mask_embed_dim", str(mask_embed_dim),
                 "--mask_topk", str(mask_topk)]
    if no_conv:
        argv += ["--no_hyper_conv"]
    sys.argv = argv
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); peak = None
    try:
        FS.main()
    finally:
        sys.argv = argv_bak
        FS.DATASET_CONFIGS[dataset] = cfg_prev
        train_wall = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    return train_wall, peak


def _strip_struct_params(infer_ckpt):
    """For w/o-adp (mask_type=none) the trained ckpt carries struct_trust_logits
    + mask params that the plain TabICL loader rejects (strict load). Write a
    cleaned ckpt missing those keys and return its path."""
    import torch
    cleaned = infer_ckpt.replace("best.ckpt", "best_infer.ckpt")
    ck = torch.load(infer_ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    # the w/o-adp trainer ran with a PLAIN row_interactor (MaskedRowInteraction not
    # wrapped) but still registered struct_trust_logits. Drop struct_trust_logits
    # and any stray mask/col_embed params so the plain TabICL loader accepts it.
    sd = {k: v for k, v in sd.items()
          if not (k == "struct_trust_logits"
                  or k.startswith("row_interactor.col_embed")
                  or k.startswith("row_interactor.mask")
                  or k.startswith("row_interactor.hypergraph_conv"))}
    ck["state_dict"] = sd
    torch.save(ck, cleaned)
    return cleaned


def _run_infer(dataset, infer_ckpt, work_dir, ctx, mask_type, mask_embed_dim, mask_topk,
               test_csv_override, seed=0, no_conv=False):
    env = dict(os.environ, PYTHONPATH=PPU_SRC + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    # legacy plain-ckpt path (mask_type None): clean stray struct/mask params so
    # the strict loader accepts it. mask_type="none" now routes through
    # MaskedRowInteraction (infer_bx --mask_type none), which reloads the
    # hypergraph-conv θ via state_dict — no stripping needed.
    if mask_type is None:
        infer_ckpt = _strip_struct_params(infer_ckpt)
    cmd = [sys.executable, f"{PPU_SCRIPTS}/infer_bx.py",
           "--dataset", dataset, "--ckpt", infer_ckpt, "--output_dir", work_dir,
           "--n_estimators", "4", "--chunk_size", "50000", "--seed", str(seed),
           "--max_ctx_size", str(ctx), "--ctx_sample", "random"]
    if mask_type is not None:
        cmd += ["--mask_type", mask_type, "--mask_embed_dim", str(mask_embed_dim),
                "--mask_topk", str(mask_topk)]
    if no_conv:
        cmd += ["--no_hyper_conv"]
    if test_csv_override:
        cmd += ["--test_csv_override", test_csv_override]
    # clear stale shards
    import glob
    for old in glob.glob(os.path.join(work_dir, "shard_*.npz")):
        try: os.remove(old)
        except OSError: pass
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[infer] FAILED:\n{proc.stderr[-800:]}\n--- stdout tail ---\n{proc.stdout[-400:]}", flush=True)
    m = re.search(r"\[peak_gpu_gb\]\s*([0-9.]+)", proc.stdout or "")
    peak = float(m.group(1)) if m else None
    return time.time() - t0, peak


def _count_trainable(ckpt_path):
    try:
        import torch
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else {}
        keys = [k for k in sd if any(s in k for s in
                ("mask_logits", "mask_temp", "col_embed1", "col_embed2", "col_embed", "struct_trust_logits"))]
        return int(sum(sd[k].numel() for k in keys)) if keys else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["changqi", "yiliao", "chongwu"])
    ap.add_argument("--ctx", type=int, default=2000)
    ap.add_argument("--strategy", default="balanced", choices=["balanced", "random"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", required=True, help="ablation label: wo_adp/one/direct/wo_hyper/statistic/single/cocotab/sensitivity")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-subsample", type=int, default=50000)
    ap.add_argument("--struct-max-rows", type=int, default=128)
    ap.add_argument("--struct-mode", default="row", choices=["all", "row"])
    ap.add_argument("--mode", default="all", choices=["all", "train-only", "infer-only"])
    # ablation/sensitivity HPs (defaults = CoCoTab full)
    ap.add_argument("--mask-type", default="add_raw",
                    choices=["none", "learnable", "adaptive", "one", "direct", "add_raw", "mul_raw", "add_pn", "mul_pn"])
    ap.add_argument("--mask-embed-dim", type=int, default=32)
    ap.add_argument("--mask-topk", type=int, default=3)
    ap.add_argument("--lambda-max", type=float, default=0.003)
    ap.add_argument("--lambda-schedule", default="constant", choices=["linear", "cosine", "constant"])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--prior-path", default=None,
                    help="override prior .pt (default prior_talent/bx_<ds>.pt; set for statistic/single)")
    ap.add_argument("--no-conv", action="store_true",
                    help="Disable §4.4 hypergraph convolution (ablation 'w/o conv')")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    prior_path = args.prior_path or os.path.join(PRIOR_DIR, f"bx_{args.dataset}.pt")
    if not os.path.exists(prior_path):
        raise FileNotFoundError(f"prior missing: {prior_path}")
    work_dir = os.path.join(args.outdir, args.tag)
    os.makedirs(work_dir, exist_ok=True)

    n_train = n_pos = n_neg = 0; train_wall = train_peak = 0.0
    if args.mode in ("all", "train-only"):
        shadow_dir, n_train, n_pos, n_neg = _write_shadow_train(args.dataset, args.ctx, args.strategy, args.seed)
        train_wall, train_peak = _run_train(args.dataset, shadow_dir, args.ctx, args.epochs, prior_path, work_dir,
                                            args.mask_type, args.mask_embed_dim, args.mask_topk,
                                            args.lambda_max, args.lambda_schedule, args.tau,
                                            args.struct_max_rows, args.struct_mode, args.no_conv)

    best_ckpt = os.path.join(work_dir, "best.ckpt")
    infer_ckpt = best_ckpt if os.path.exists(best_ckpt) else TABICL_CKPT

    if args.mode == "train-only":
        out = {"tag": args.tag, "variant": args.variant, "dataset": args.dataset, "ctx": args.ctx,
               "strategy": args.strategy, "epochs": args.epochs, "n_train": n_train, "n_pos": n_pos, "n_neg": n_neg,
               "status": "TRAIN_ONLY", "train_time_s": train_wall, "train_peak_gpu": train_peak,
               "best_ckpt": best_ckpt, "mask_type": args.mask_type, "mask_embed_dim": args.mask_embed_dim,
               "lambda_max": args.lambda_max, "prior_path": prior_path}
        json.dump(out, open(os.path.join(args.outdir, f"{args.tag}.json"), "w"), indent=2, ensure_ascii=False)
        print(f"TRAIN_DONE {args.tag}: train={train_wall:.0f}s peak={train_peak} n_train={n_train} -> {best_ckpt}", flush=True)
        return

    test_override_csv = None
    if args.test_subsample > 0:
        test_override_csv = _write_shadow_test(args.dataset, args.test_subsample, args.seed)
    infer_wall, infer_peak = _run_infer(args.dataset, infer_ckpt, work_dir, args.ctx,
                                        args.mask_type, args.mask_embed_dim, args.mask_topk,
                                        test_override_csv, args.seed, args.no_conv)
    mpath = os.path.join(work_dir, "metrics.json")
    m = json.load(open(mpath))
    auc = float(m["metrics"]["roc_auc"]); acc = float(m["metrics"]["accuracy"])
    test_time = float(m["metrics"].get("pred_time_s") or infer_wall)
    nparams = _count_trainable(infer_ckpt)
    peak = max(p for p in (train_peak, infer_peak) if p is not None) if any(p is not None for p in (train_peak, infer_peak)) else None

    out = {"tag": args.tag, "variant": args.variant, "dataset": args.dataset, "ctx": args.ctx,
           "strategy": args.strategy, "epochs": args.epochs, "n_train": n_train, "n_pos": n_pos, "n_neg": n_neg,
           "status": "OK", "auc": auc, "acc": acc, "train_time_s": train_wall, "test_time_s": test_time,
           "total_time_s": train_wall + infer_wall, "peak_gpu_gb": peak, "n_trainable_params": nparams,
           "mask_type": args.mask_type, "mask_embed_dim": args.mask_embed_dim, "mask_topk": args.mask_topk,
           "lambda_max": args.lambda_max, "lambda_schedule": args.lambda_schedule, "tau": args.tau,
           "struct_mode": args.struct_mode, "prior_path": prior_path, "test_subsample": args.test_subsample}
    outp = os.path.join(args.outdir, f"{args.tag}.json")
    json.dump(out, open(outp, "w"), indent=2, ensure_ascii=False)
    print(f"RESULT {args.tag} [{args.variant}/{args.dataset}]: auc={auc:.4f} acc={acc:.4f} "
          f"train={train_wall:.0f}s test={test_time:.0f}s peak={peak} params={nparams} "
          f"mask={args.mask_type} d_m={args.mask_embed_dim} λ={args.lambda_max}", flush=True)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
