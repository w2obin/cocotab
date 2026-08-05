"""Balanced/random-context struct_raw CoCoTab runner for insurance (TabICLv2).

Reproduces the archive `chongwu_struct_raw_{2k,5k,10k}.json` recipe — struct_raw
fine-tune on a balanced-or-random subsample of `ctx` training rows, TabICLv2
backbone, ConsensusGatedStructLoss + add_raw mask. Used to fill the cells that
the manifest marks OOM (random ctx) or missing (Long balanced 2k/5k) and the
table-6 CoCoTab efficiency row.

Why a bespoke runner, not the existing harness `cocotab()`:
  - the legacy upstream `finetune_struct.py` uses `--max_data_size` as a CHUNK
    granularity (count_chunks(1.8M, 2000)=924 chunks/epoch — full-data train),
    which would train on the whole 5.5GB insurance table, not `ctx` balanced
    rows. The archive cells used `n_train = ctx` balanced (pos:neg=1:1).
  - to get count_chunks==1 with only `ctx` balanced rows, we write a shadow
    train CSV containing exactly `ctx` balanced/random rows (same columns so
    feat_slice/feat_filter still apply), and point finetune_struct's
    DATASET_CONFIGS[ds] at it via monkey-patch before calling its main().

Output JSON (one per cell): auc, acc, train_time_s, test_time_s, peak_gpu_gb,
n_trainable_params, n_train, strategy, ctx, dataset — exactly what tab4/tab6
aggregation needs (AUC for tab4; all five columns for tab6).

Usage:
  CUDA_VISIBLE_DEVICES=0 python3 -m cocotab_harness.scripts.run_structraw_bx \
      --dataset changqi --ctx 2000 --strategy balanced --epochs 60 \
      --tag long_balanced_2k --outdir OUT
  CUDA_VISIBLE_DEVICES=0 python3  -m cocotab_harness.scripts.run_structraw_bx \
      --dataset chongwu --ctx 2000 --strategy random --epochs 60 \
      --tag hospi_random_2k --outdir OUT --for-table6
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import time
import traceback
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


def _balanced_idx(y: np.ndarray, n: int, seed: int = 0):
    """pos:neg = 1:1 within n rows (archive `chongwu_struct_raw` protocol)."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y != 1)[0]
    half = n // 2
    p = rng.choice(pos, min(half, len(pos)), replace=False) if len(pos) else np.array([], dtype=int)
    n_need = n - len(p)
    ng = rng.choice(neg, min(n_need, len(neg)), replace=False) if len(neg) else np.array([], dtype=int)
    idx = np.concatenate([p, ng])
    rng.shuffle(idx)
    return idx


def _random_idx(y: np.ndarray, n: int, seed: int = 0):
    """Stratified-random subsample preserving original class ratio."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    ratios = counts / counts.sum()
    parts = []
    for cls, ratio in zip(classes, ratios):
        cls_idx = np.where(y == cls)[0]
        k = min(max(1, int(round(n * ratio))), len(cls_idx))
        parts.append(rng.choice(cls_idx, k, replace=False))
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return idx


def _label_col(dataset: str) -> str:
    return {"yiwai": "if_dead", "changqi": "cls_label", "yiliao": "cls_label", "chongwu": "is_valid_rpt"}[dataset]


def _orig_csv_dir(dataset: str) -> str:
    return f"/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/{dataset}"


def _write_shadow_train_csv(dataset: str, ctx: int, strategy: str, seed: int = 0) -> tuple[str, int, int, int]:
    """Subsample the FULL train CSV to `ctx` rows and write a shadow CSV into
    a per-cell dir; return (shadow_dir, n_rows, n_pos, n_neg). Same columns as
    the original so feat_slice/feat_filter still resolve identically."""
    label = _label_col(dataset)
    src = f"{_orig_csv_dir(dataset)}/bx_{dataset}_data_train.csv"
    print(f"[shadow] reading {src} (may be GBs) ...", flush=True)
    t0 = time.time()
    df = pd.read_csv(src)
    print(f"[shadow] full train {df.shape} loaded in {time.time()-t0:.1f}s", flush=True)
    y = df[label].to_numpy(dtype=np.int64)
    if strategy == "balanced":
        idx = _balanced_idx(y, ctx, seed=seed)
    else:
        idx = _random_idx(y, ctx, seed=seed)
    sub = df.iloc[idx]
    shadow_dir = os.path.join(SHADOW_ROOT, f"{dataset}_ctx{ctx}_{strategy}")
    os.makedirs(shadow_dir, exist_ok=True)
    out_csv = os.path.join(shadow_dir, f"bx_{dataset}_data_train.csv")
    sub.to_csv(out_csv, index=False)
    ys = sub[label].to_numpy(dtype=np.int64)
    n_pos = int((ys == 1).sum()); n_neg = int((ys != 1).sum())
    print(f"[shadow] wrote {out_csv} {sub.shape} pos={n_pos} neg={n_neg}", flush=True)
    # free the big frame
    del df, sub
    gc.collect()
    return shadow_dir, len(idx), n_pos, n_neg


def _write_shadow_test_csv(dataset: str, n: int = 50000, seed: int = 0) -> str:
    """Subsample the FULL test CSV to `n` rows stratified by class (same convention
    as run_table46/run_one baselines) and write into the dataset's shadow_dir as
    bx_<ds>_data_test.csv. This makes CoCoTab infer on the SAME 50k rows as ZS/Naive/PEFT
    (instead of the full 1.5M) → fair test_time comparison. Returns shadow_dir."""
    label = _label_col(dataset)
    src = f"{_orig_csv_dir(dataset)}/bx_{dataset}_data_test.csv"
    print(f"[shadow-test] reading {src} (may be GBs) ...", flush=True)
    t0 = time.time()
    df = pd.read_csv(src)
    print(f"[shadow-test] full test {df.shape} loaded in {time.time()-t0:.1f}s", flush=True)
    y = df[label].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per = max(1, n // len(classes))
    idx = np.concatenate([rng.choice(np.where(y == c)[0], min(per, (y == c).sum()),
                                     replace=False) for c in classes])
    rng.shuffle(idx)
    sub = df.iloc[idx]
    shadow_dir = os.path.join(SHADOW_ROOT, f"{dataset}_ctx_test{n}")
    os.makedirs(shadow_dir, exist_ok=True)
    out_csv = os.path.join(shadow_dir, f"bx_{dataset}_data_test.csv")
    sub.to_csv(out_csv, index=False)
    print(f"[shadow-test] wrote {out_csv} {sub.shape}", flush=True)
    del df, sub
    gc.collect()
    return shadow_dir


def _run_train(dataset: str, shadow_dir: str, ctx: int, epochs: int, prior_path: str, out_dir: str,
               struct_max_rows: int = 128, struct_mode: str = "all") -> tuple[float, "float|None"]:
    """Invoke finetune_struct.py with DATASET_CONFIGS[dataset] shadowed to the
    balanced ctx-row CSV. max_data_size=ctx → count_chunks(ctx,ctx)=1/epoch.
    Returns (train_wall_s, peak_gpu_gb_or_None)."""
    # import finetune_struct as a module so we can monkey-patch its config before main()
    if PPU_SRC not in sys.path:
        sys.path.insert(0, PPU_SRC)
    if PPU_SCRIPTS not in sys.path:
        sys.path.insert(0, PPU_SCRIPTS)
    import finetune_struct as FS  # the legacy preset trainer
    # shadow the dataset config: same train CSV name, but in shadow_dir
    cfg = FS.DATASET_CONFIGS[dataset]
    cfg_prev = dict(cfg)
    cfg["dir"] = shadow_dir  # train CSV lives here now
    print(f"[train] shadowed {dataset} dir → {shadow_dir}", flush=True)
    # emulate the CLI this harness used for insurance, but via main() so we can patch
    argv_bak = sys.argv
    sys.argv = [
        "finetune_struct.py",
        "--dataset", dataset, "--mode", struct_mode,
        "--epochs", str(epochs),
        "--prior_path", prior_path,
        "--lambda_max", "0.003", "--lambda_schedule", "constant", "--tau", "0.5",
        "--mask_type", "add_raw", "--mask_embed_dim", "32", "--mask_topk", "3",
        "--ckpt", TABICL_CKPT, "--output_dir", out_dir,
        "--max_data_size", str(ctx), "--ctx_query_ratio", "0.2",
        "--struct_max_rows", str(struct_max_rows),
    ]
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    peak = None
    try:
        FS.main()
    finally:
        sys.argv = argv_bak
        # restore config (in-process reuse safety)
        FS.DATASET_CONFIGS[dataset] = cfg_prev
        train_wall = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    return train_wall, peak


def _run_infer(dataset: str, infer_ckpt: str, out_dir: str, ctx: int, strategy: str,
               seed: int = 0, shards: int = 1, shard_gpus: str = "",
               test_csv_override: str = None) -> tuple[float, "float|None"]:
    """Run infer_bx.py to produce metrics.json. If shards>1, fork `shards`
    parallel shard processes (test_idx[shard_id::num_shards]) across the GPUs
    listed in shard_gpus (comma-sep), then a final --merge pass combines them.
    Context subsampled via --max_ctx_size + --ctx_sample. Returns (wall_s, peak).
    test_csv_override: if set, pass --test_csv_override so infer_bx loads this
    50k subsample instead of the full 1.5M test → fair test_time vs baselines."""
    import subprocess, re
    # infer-side context sampling: use 'random' (stratified, fast). 'gini' fits a
    # DecisionTree on the full 1.8M-row train → CPU-bound minutes of dead time and
    # matches nothing useful here (training-row balancing already happened upstream).
    strat = "random"
    env = dict(os.environ, PYTHONPATH=PPU_SRC + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    base = [sys.executable, f"{PPU_SCRIPTS}/infer_bx.py",
            "--dataset", dataset, "--ckpt", infer_ckpt,
            "--output_dir", out_dir, "--n_estimators", "4",
            "--chunk_size", "50000", "--seed", str(seed),
            "--max_ctx_size", str(ctx), "--ctx_sample", strat,
            "--mask_type", "add_raw", "--mask_embed_dim", "32"]
    if test_csv_override:
        base += ["--test_csv_override", test_csv_override]
    # clear any stale shard files (corrupt shards from a killed run break merge)
    import glob
    for old in glob.glob(os.path.join(out_dir, "shard_*.npz")):
        try: os.remove(old)
        except OSError: pass
    gpus = [g.strip() for g in shard_gpus.split(",") if g.strip()] if shard_gpus else []
    t0 = time.time()
    if shards > 1:
        procs = []
        for sid in range(shards):
            cmd = base + ["--num_shards", str(shards), "--shard_id", str(sid)]
            e = dict(env)
            if gpus:
                e["CUDA_VISIBLE_DEVICES"] = gpus[sid % len(gpus)]
            p = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            procs.append(p)
        shard_peaks = []
        for p in procs:
            out, _ = p.communicate()
            if p.returncode != 0:
                print(f"[infer] shard FAILED:\n{out[-500:]}", flush=True)
            m = re.search(r"\[peak_gpu_gb\]\s*([0-9.]+)", out or "")
            if m: shard_peaks.append(float(m.group(1)))
        # merge shards into metrics.json
        merge = subprocess.run(base + ["--merge"], env=env, capture_output=True, text=True)
        if merge.returncode != 0:
            print(f"[infer] merge FAILED:\n{merge.stderr[-500:]}", flush=True)
        peak = max(shard_peaks) if shard_peaks else None
    else:
        proc = subprocess.run(base, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[infer] FAILED:\n{proc.stderr[-500:]}", flush=True)
        m = re.search(r"\[peak_gpu_gb\]\s*([0-9.]+)", proc.stdout or "")
        peak = float(m.group(1)) if m else None
    return time.time() - t0, peak


def _count_trainable(infer_ckpt: str) -> "int|None":
    try:
        import torch
        ck = torch.load(infer_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else {}
        keys = [k for k in sd if any(s in k for s in
                ("mask_logits", "mask_temp", "col_embed1", "col_embed2", "col_embed", "struct_trust_logits"))]
        return int(sum(sd[k].numel() for k in keys)) if keys else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["changqi", "yiliao", "chongwu"])
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--strategy", default="balanced", choices=["balanced", "random"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tag", required=True, help="cell label, e.g. long_balanced_2k")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--for-table6", action="store_true")
    ap.add_argument("--mode", default="all", choices=["all", "train-only", "infer-only"],
                    help="train-only: just produce best.ckpt; infer-only: reuse existing best.ckpt")
    ap.add_argument("--infer-shards", type=int, default=1, help="parallelize test infer across N shards")
    ap.add_argument("--infer-gpus", default="", help="comma-sep GPU ids for shard processes")
    ap.add_argument("--struct-max-rows", type=int, default=128, help="struct loss row cap (lower=cures 10k OOM)")
    ap.add_argument("--struct-mode", default="all", choices=["all", "row"], help="finetune_struct --mode: all=full FT, row=row_interactor only (lower mem)")
    ap.add_argument("--test-subsample", type=int, default=0,
                    help="If >0, write a stratified subsample of the full test CSV with this many rows and infer on it (fair test_set vs baselines). 0=use full test.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    prior_path = os.path.join(PRIOR_DIR, f"bx_{args.dataset}.pt")
    if not os.path.exists(prior_path):
        raise FileNotFoundError(f"prior missing: {prior_path}")
    work_dir = os.path.join(args.outdir, args.tag)
    os.makedirs(work_dir, exist_ok=True)

    n_train = n_pos = n_neg = 0
    train_wall = train_peak = 0.0
    if args.mode in ("all", "train-only"):
        # 1. balanced/random-subsample train CSV to ctx rows (shadow CSV)
        shadow_dir, n_train, n_pos, n_neg = _write_shadow_train_csv(
            args.dataset, args.ctx, args.strategy, seed=args.seed)
        # 2. train struct_raw on the ctx-row shadow CSV
        train_wall, train_peak = _run_train(args.dataset, shadow_dir, args.ctx, args.epochs, prior_path, work_dir,
                                           struct_max_rows=args.struct_max_rows, struct_mode=args.struct_mode)

    best_ckpt = os.path.join(work_dir, "best.ckpt")
    infer_ckpt = best_ckpt if os.path.exists(best_ckpt) else TABICL_CKPT

    if args.mode == "train-only":
        out = {"tag": args.tag, "dataset": args.dataset, "ctx": args.ctx, "strategy": args.strategy,
               "epochs": args.epochs, "n_train": n_train, "n_pos": n_pos, "n_neg": n_neg,
               "status": "TRAIN_ONLY", "train_time_s": train_wall, "train_peak_gpu": train_peak,
               "best_ckpt": best_ckpt}
        json.dump(out, open(os.path.join(args.outdir, f"{args.tag}.json"), "w"), indent=2, ensure_ascii=False)
        print(f"TRAIN_DONE {args.tag}: train={train_wall:.0f}s peak_gpu={train_peak} n_train={n_train} -> {best_ckpt}", flush=True)
        return

    # 3. infer (sharded parallel if --infer-shards>1)
    # For fair table6: if --test-subsample>0, write a stratified 50k test CSV and
    # pass --test_csv_override so infer_bx predicts on the SAME 50k as ZS/Naive/PEFT.
    test_override_csv = None
    if args.test_subsample > 0:
        td = _write_shadow_test_csv(args.dataset, n=args.test_subsample, seed=args.seed)
        test_override_csv = os.path.join(td, f"bx_{args.dataset}_data_test.csv")
    infer_wall, infer_peak = _run_infer(args.dataset, infer_ckpt, work_dir, args.ctx, args.strategy,
                                        seed=args.seed, shards=args.infer_shards, shard_gpus=args.infer_gpus,
                                        test_csv_override=test_override_csv)
    mpath = os.path.join(work_dir, "metrics.json")
    m = json.load(open(mpath))
    auc = float(m["metrics"]["roc_auc"]); acc = float(m["metrics"]["accuracy"])
    test_time = float(m["metrics"].get("pred_time_s") or infer_wall)
    nparams = _count_trainable(infer_ckpt)
    peak = max(p for p in (train_peak, infer_peak) if p is not None) if any(p is not None for p in (train_peak, infer_peak)) else None

    out = {
        "tag": args.tag, "dataset": args.dataset, "ctx": args.ctx, "strategy": args.strategy,
        "epochs": args.epochs, "n_train": n_train, "n_pos": n_pos, "n_neg": n_neg,
        "status": "OK", "auc": auc, "acc": acc,
        "train_time_s": train_wall, "test_time_s": test_time, "total_time_s": train_wall + infer_wall,
        "peak_gpu_gb": peak, "n_trainable_params": nparams,
        "for_table6": bool(args.for_table6),
    }
    outp = os.path.join(args.outdir, f"{args.tag}.json")
    json.dump(out, open(outp, "w"), indent=2, ensure_ascii=False)
    print(f"RESULT {args.tag}: auc={auc:.4f} acc={acc:.4f} train={train_wall:.0f}s test={test_time:.0f}s "
          f"peak_gpu={peak} params={nparams} ({args.strategy}-ctx{args.ctx}, n_train={n_train})", flush=True)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
