"""One-off: run Figure 6 d_m + λ sweep on chongwu (Pet-Health) to complete the
3-dataset sensitivity (changqi=Long-Term, yiliao=Hospitalization, chongwu=Pet-Health).
Mirrors run_fig6_sensitivity.py's cell definitions but only chongwu.
"""
from __future__ import annotations
import argparse, os, subprocess, sys
REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
PRIOR_DIR = os.path.join(REPO, "cocotab_harness", "_paper", "_abl_priors")
OUT = os.path.join(REPO, "cocotab_harness", "_paper", "_fig6_results")
DRIVER = os.path.join(REPO, "cocotab_harness", "scripts", "run_ablation_bx.py")
DM_SWEEP = [8, 16, 32, 64]
LAM_SWEEP = [0.0, 0.003, 0.01, 0.03]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    ds = "chongwu"
    prior = os.path.join(PRIOR_DIR, f"bx_{ds}_consensus.pt")
    jobs = []
    for dm in DM_SWEEP:
        jobs.append({"tag": f"fig6_dm{dm}_{ds}", "variant": "sens_dm", "dataset": ds,
                     "mask_type": "add_raw", "mask_embed_dim": dm, "lambda_max": 0.003, "prior": prior})
    for lam in LAM_SWEEP:
        jobs.append({"tag": f"fig6_lam{lam}_{ds}", "variant": "sens_lam", "dataset": ds,
                     "mask_type": "add_raw", "mask_embed_dim": 32, "lambda_max": lam, "prior": prior})
    mine = [j for i, j in enumerate(jobs) if i % args.world_size == args.rank]
    print(f"[fig6-chongwu] rank {args.rank}/{args.world_size}: {len(mine)} jobs", flush=True)
    for j in mine:
        if os.path.exists(os.path.join(OUT, f"{j['tag']}.json")):
            print(f"SKIP {j['tag']} (exists)", flush=True); continue
        cmd = [sys.executable, DRIVER, "--dataset", j["dataset"], "--ctx", "2000",
               "--strategy", "balanced", "--epochs", str(args.epochs), "--variant", j["variant"],
               "--tag", j["tag"], "--outdir", OUT, "--test-subsample", "50000", "--struct-mode", "row",
               "--mask-type", j["mask_type"], "--mask-embed-dim", str(j["mask_embed_dim"]),
               "--lambda-max", str(j["lambda_max"]), "--prior-path", j["prior"]]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.rank), PYTHONPATH=PPU_SRC)
        print(f"RUN {j['tag']} GPU {args.rank}", flush=True)
        subprocess.run(cmd, env=env)


if __name__ == "__main__":
    main()
