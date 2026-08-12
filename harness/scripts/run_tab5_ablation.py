"""Launcher for paper Table 5 (ablation) — 7 variants on insurance (TabICL v2).

Cells (7 variants × 2 insurance datasets shown in the table = Pet Health, Long-Term):
  w/o adp    mask_type=none          (struct loss only; no adaptive graph)
  one        mask_type=one            (single-matrix Γ=softmax(relu(B B^T)))
  direct     mask_type=direct         (MTGNN directed Γ)
  w/o hyper  lambda_max=0             (drop struct loss; keep add_raw mask)
  statistic  prior=pearson            (Pearson prior; add_raw mask; default λ)
  single     prior=single (uniform g) (K=1 single LLM query; keep add_raw mask)
  CoCoTab    defaults (add_raw + consensus prior + λ=0.003)

All insurance runs use the SAME protocol for comparability:
  ctx=2000 balanced train, 50k stratified test, 60 epochs, struct-mode row,
  TabICL v2 backbone. Priors are column-aligned (build_llm_prior/build_pearson_prior).

TALENT-Bin row uses the existing per-dataset aggregation pipeline
(run_talent_struct_raw.py, mean over 120 binary datasets) and is NOT dispatched
by this launcher — see run_tab5_talent.sh.

Dispatch: cells fanned out across GPUs by --rank/--world_size (one cell per GPU,
rank picks GPU id). Run 16 ranks in parallel (16 GPUs) to clear the 14 insurance
cells + figure-6 sweep together.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
PRIOR_DIR = os.path.join(REPO, "cocotab_harness", "_paper", "_abl_priors")
OUT = os.path.join(REPO, "cocotab_harness", "_paper", "_abl_results")
DRIVER = os.path.join(REPO, "cocotab_harness", "scripts", "run_ablation_bx.py")

# variant -> (mask_type, lambda_max, prior_suffix)
# prior_suffix in {consensus, single, pearson}; CoCoTab/none/one/direct/wo_hyper use consensus
VARIANTS = {
    "wo_adp":    ("none",   0.003, "consensus", False),
    "one":       ("one",    0.003, "consensus", False),
    "direct":    ("direct", 0.003, "consensus", False),
    "wo_hyper":  ("add_raw", 0.0,  "consensus", False),
    "wo_conv":   ("add_raw", 0.003, "consensus", True),   # §4.4 hypergraph conv off, struct loss on
    "statistic": ("add_raw", 0.003, "pearson",   False),
    "single":    ("add_raw", 0.003, "single",    False),
    "cocotab":   ("add_raw", 0.003, "consensus", False),
}
# insurance datasets shown in the table rows: Pet Health (chongwu), Long-Term (changqi)
DATASETS = ["chongwu", "changqi"]
CTX = 2000
EPOCHS = 60
TEST_SUB = 50000


def cell_jobs():
    jobs = []
    for ds in DATASETS:
        for v, (mt, lam, psuf, no_conv) in VARIANTS.items():
            prior = os.path.join(PRIOR_DIR, f"bx_{ds}_{psuf}.pt")
            tag = f"tab5_{v}_{ds}"
            jobs.append({"tag": tag, "variant": v, "dataset": ds,
                         "mask_type": mt, "lambda_max": lam, "prior": prior,
                         "no_conv": no_conv})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True, help="this GPU's id (0..world_size-1)")
    ap.add_argument("--world_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = cell_jobs()
    mine = [j for i, j in enumerate(jobs) if i % args.world_size == args.rank]
    print(f"[tab5-launch] rank {args.rank}/{args.world_size}: {len(mine)} jobs "
          f"(of {len(jobs)} total insurance cells)", flush=True)
    for j in mine:
        print(f"  - {j['tag']} (mask={j['mask_type']} λ={j['lambda_max']} prior={os.path.basename(j['prior'])} no_conv={j['no_conv']})", flush=True)

    if args.dry_run:
        return

    for j in mine:
        if os.path.exists(os.path.join(OUT, f"{j['tag']}.json")):
            print(f"[tab5-launch] SKIP {j['tag']} (exists)", flush=True)
            continue
        cmd = [sys.executable, DRIVER,
               "--dataset", j["dataset"], "--ctx", str(CTX), "--strategy", "balanced",
               "--epochs", str(args.epochs), "--variant", j["variant"], "--tag", j["tag"],
               "--outdir", OUT, "--test-subsample", str(TEST_SUB), "--struct-mode", "row",
               "--mask-type", j["mask_type"], "--lambda-max", str(j["lambda_max"]),
               "--prior-path", j["prior"]]
        if j["no_conv"]:
            cmd += ["--no-conv"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.rank), PYTHONPATH=PPU_SRC)
        print(f"[tab5-launch] RUN {j['tag']} on GPU {args.rank}", flush=True)
        r = subprocess.run(cmd, env=env)
        print(f"[tab5-launch] {j['tag']} exit={r.returncode}", flush=True)


if __name__ == "__main__":
    main()
