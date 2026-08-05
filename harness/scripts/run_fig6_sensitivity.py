"""Launcher for paper Figure 6 — d_m and λ sensitivity on Long-Term + Hospitalization.

Two one-at-a-time sweeps, both on TabICL v2, ctx=2000 balanced train + 50k test:
  d_m sweep : mask_embed_dim ∈ {8, 16, 32, 64}, λ fixed 0.003, add_raw mask
  λ sweep   : lambda_max     ∈ {0.0, 0.003, 0.01, 0.03}, d_m fixed 32, add_raw mask

Datasets: Long-Term (changqi, 632 col) + Hospitalization (yiliao, 634 col).
Total cells = 4×2 + 4×2 = 16. Each cell uses the consensus (LLM) prior.

Output JSON per cell records d_m, λ, auc, acc, train/test time → fed to the
plotting script that renders pic/mofo_fig_sensitivity_3ds_barline.pdf.

Dispatch: --rank/--world_size strided across GPUs.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
PRIOR_DIR = os.path.join(REPO, "cocotab_harness", "_paper", "_abl_priors")
OUT = os.path.join(REPO, "cocotab_harness", "_paper", "_fig6_results")
DRIVER = os.path.join(REPO, "cocotab_harness", "scripts", "run_ablation_bx.py")

DM_SWEEP = [8, 16, 32, 64]
LAM_SWEEP = [0.0, 0.003, 0.01, 0.03]
DATASETS = ["changqi", "yiliao"]  # Long-Term, Hospitalization
CTX = 2000
EPOCHS = 60
TEST_SUB = 50000


def cell_jobs():
    jobs = []
    for ds in DATASETS:
        prior = os.path.join(PRIOR_DIR, f"bx_{ds}_consensus.pt")
        for dm in DM_SWEEP:
            jobs.append({"tag": f"fig6_dm{dm}_{ds}", "variant": "sens_dm",
                         "dataset": ds, "mask_type": "add_raw", "mask_embed_dim": dm,
                         "lambda_max": 0.003, "prior": prior, "sweep": "dm", "sweep_val": dm})
        for lam in LAM_SWEEP:
            jobs.append({"tag": f"fig6_lam{lam}_{ds}", "variant": "sens_lam",
                         "dataset": ds, "mask_type": "add_raw", "mask_embed_dim": 32,
                         "lambda_max": lam, "prior": prior, "sweep": "lam", "sweep_val": lam})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = cell_jobs()
    mine = [j for i, j in enumerate(jobs) if i % args.world_size == args.rank]
    print(f"[fig6-launch] rank {args.rank}/{args.world_size}: {len(mine)} jobs (of {len(jobs)})", flush=True)
    for j in mine:
        print(f"  - {j['tag']} ({j['sweep']}={j['sweep_val']})", flush=True)
    if args.dry_run:
        return

    for j in mine:
        if os.path.exists(os.path.join(OUT, f"{j['tag']}.json")):
            print(f"[fig6-launch] SKIP {j['tag']} (exists)", flush=True)
            continue
        cmd = [sys.executable, DRIVER,
               "--dataset", j["dataset"], "--ctx", str(CTX), "--strategy", "balanced",
               "--epochs", str(args.epochs), "--variant", j["variant"], "--tag", j["tag"],
               "--outdir", OUT, "--test-subsample", str(TEST_SUB), "--struct-mode", "row",
               "--mask-type", j["mask_type"], "--mask-embed-dim", str(j["mask_embed_dim"]),
               "--lambda-max", str(j["lambda_max"]), "--prior-path", j["prior"]]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.rank), PYTHONPATH=PPU_SRC)
        print(f"[fig6-launch] RUN {j['tag']} GPU {args.rank}", flush=True)
        r = subprocess.run(cmd, env=env)
        print(f"[fig6-launch] {j['tag']} exit={r.returncode}", flush=True)


if __name__ == "__main__":
    main()
