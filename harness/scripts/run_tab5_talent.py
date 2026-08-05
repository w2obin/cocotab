"""TALENT-Bin ablation cell runner (TabICL v2) for paper Table 5 variants
that the native trainer (flex_attention torch.compile vmap bug on torch 2.10)
cannot train with a mask. Uses the ppu `finetune_struct.py` training path
(FinetunedTabICLClassifier.fit, which trains masks fine) + infer_bx.py talent
prefix, mirroring run_talent_struct_raw.py's train→strip→infer→aggregate.

Variants (--variant):  one | direct | statistic | single | cocotab | wo_adp | wo_hyper
  one/direct: mask_type one/direct, consensus prior, lambda 0.003
  statistic:  mask add_raw, PEARSON prior, lambda 0.003
  single:     mask add_raw, SINGLE (uniform-g) prior, lambda 0.003
  cocotab:    mask add_raw, consensus prior, lambda 0.003 (= struct_raw_talent)
  wo_adp:     mask none, consensus prior, lambda 0.003
  wo_hyper:   mask add_raw, consensus prior, lambda 0.0

Each rank processes a strided slice of the 120 binary × (variant list). Outputs
per-dataset metrics.json; aggregation (mean AUC) done by the rank-0 collector
after all ranks finish.

Usage (16 GPUs, one variant block at a time to keep priors simple):
  CUDA_VISIBLE_DEVICES=<r> python3 run_tab5_talent.py --rank <r> --world_size 16 \
      --variant one --epochs 60
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time

import torch

BASE = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval"
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
PPU_SCRIPTS = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/scripts"
TABTUNE = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/tabtune/TabTune-main"
PRIOR_DIR = os.path.join(BASE, "prior_talent")          # consensus + single priors
ABL_PRIOR_DIR = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper/_abl_priors_talent"
CKPT = os.path.join(BASE, "ckpt", "tabicl-classifier-v2-20260212.ckpt")
TALENT_NAMES_CSV = "/mnt/aifordata-p/common/aifordata/340109/qwh/TALENT-main/开源数据集结果.csv"
RESULTS = os.path.join(BASE, "results", "abl_talent")

PYTHONPATH = f"{PPU_SRC}:{PPU_SCRIPTS}:{TABTUNE}:{BASE}"

VARIANT_CFG = {
    # variant: (mask_type, lambda_max, prior_suffix)
    "one":       ("one",    0.003, "consensus"),
    "direct":    ("direct", 0.003, "consensus"),
    "statistic": ("add_raw", 0.003, "pearson"),
    "single":    ("add_raw", 0.003, "single"),
    "cocotab":   ("add_raw", 0.003, "consensus"),
    "wo_adp":    ("none",   0.003, "consensus"),
    "wo_hyper":  ("add_raw", 0.0,  "consensus"),
}


def talent_names():
    names = []
    with open(TALENT_NAMES_CSV) as f:
        r = csv.reader(f); next(r)
        for row in r:
            if row and row[0].strip():
                names.append(row[0].strip())
    return names


def prior_path(variant, ds):
    suf = VARIANT_CFG[variant][2]
    if suf == "consensus":
        return os.path.join(PRIOR_DIR, f"{ds}.pt")
    return os.path.join(ABL_PRIOR_DIR, f"{ds}_{suf}.pt")


def strip_struct_params(best_ckpt, infer_ckpt):
    sd = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    s = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    s = {k: v for k, v in s.items()
         if not (k == "struct_trust_logits"
                 or k.startswith("row_interactor.col_embed")
                 or k.startswith("row_interactor.mask"))}
    sd["state_dict"] = s
    torch.save(sd, infer_ckpt)


def run_one(ds, variant, epochs):
    mt, lam, _ = VARIANT_CFG[variant]
    pp = prior_path(variant, ds)
    if not os.path.exists(pp):
        return None, "no prior"
    mdir = os.path.join(RESULTS, variant, ds); os.makedirs(mdir, exist_ok=True)
    best_ckpt = os.path.join(mdir, "best.ckpt")
    infer_ckpt = os.path.join(mdir, "best_infer.ckpt")
    metrics_path = os.path.join(mdir, "metrics.json")
    if os.path.exists(metrics_path):
        try:
            return json.load(open(metrics_path))["metrics"]["roc_auc"], "cached"
        except Exception:
            pass
    env = dict(os.environ, PYTHONPATH=PYTHONPATH)
    # train
    tcmd = [sys.executable, f"{PPU_SCRIPTS}/finetune_struct.py",
            "--dataset", f"talent:{ds}", "--mode", "row", "--epochs", str(epochs),
            "--prior_path", pp, "--lambda_max", str(lam), "--lambda_schedule", "constant",
            "--tau", "0.5", "--ckpt", CKPT, "--output_dir", mdir,
            "--max_data_size", "10000", "--ctx_query_ratio", "0.2", "--struct_max_rows", "128"]
    if mt != "none":
        tcmd += ["--mask_type", mt, "--mask_embed_dim", "32", "--mask_topk", "3"]
    r = subprocess.run(tcmd, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(best_ckpt):
        with open(os.path.join(mdir, "train_error.log"), "w") as f:
            f.write(r.stderr + "\n--stdout--\n" + r.stdout[-2000:])
        return None, "train_fail"
    # strip + infer
    if mt == "none":
        strip_struct_params(best_ckpt, infer_ckpt)
        ic = infer_ckpt
    else:
        # mask variants: infer_bx _apply_mask uses strict=False; keep best.ckpt
        ic = best_ckpt
    icmd = [sys.executable, f"{PPU_SCRIPTS}/infer_bx.py",
            "--dataset", f"talent:{ds}", "--ckpt", ic, "--output_dir", mdir,
            "--n_estimators", "4", "--ctx_sample", "random", "--chunk_size", "50000",
            "--seed", "0"]
    if mt != "none":
        icmd += ["--mask_type", mt, "--mask_embed_dim", "32"]
    r2 = subprocess.run(icmd, env=env, capture_output=True, text=True)
    if r2.returncode != 0 or not os.path.exists(metrics_path):
        with open(os.path.join(mdir, "infer_error.log"), "w") as f:
            f.write(r2.stderr + "\n--stdout--\n" + r2.stdout[-2000:])
        return None, "infer_fail"
    auc = json.load(open(metrics_path))["metrics"]["roc_auc"]
    return auc, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world_size", type=int, default=16)
    ap.add_argument("--variant", required=True, choices=list(VARIANT_CFG.keys()))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--datasets", default="all", help="comma-sep names or 'all'")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.rank), PYTHONPATH=PYTHONPATH)

    ds_list = talent_names() if args.datasets == "all" else [s.strip() for s in args.datasets.split(",")]
    mine = ds_list[args.rank::args.world_size]
    log = os.path.join(RESULTS, f"{args.variant}_rank{args.rank}.log")
    aucs = []
    with open(log, "w") as lf:
        lf.write(f"rank {args.rank}/{args.world_size} variant={args.variant} n={len(mine)}\n"); lf.flush()
        for i, ds in enumerate(mine, 1):
            t0 = time.time()
            auc, status = run_one(ds, args.variant, args.epochs)
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if auc is not None:
                aucs.append(auc)
            lf.write(f"[{i}/{len(mine)}] {ds} auc={auc} {status} ({time.time()-t0:.0f}s)\n"); lf.flush()
            print(f"[{args.variant} r{args.rank}] {i}/{len(mine)} {ds}: auc={auc} {status}", flush=True)
    # write per-rank aucs for aggregation
    with open(os.path.join(RESULTS, f"{args.variant}_rank{args.rank}.json"), "w") as f:
        json.dump({"variant": args.variant, "rank": args.rank, "aucs": aucs,
                   "n": len(aucs)}, f)
    print(f"[r{args.rank} {args.variant}] DONE n_ok={len(aucs)} mean={sum(aucs)/max(len(aucs),1):.4f}", flush=True)


if __name__ == "__main__":
    main()
