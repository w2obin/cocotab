"""Per-GPU worker: runs its strided job list serially.

Each job is a JSON line (backbone, family, dataset, method). The worker shells
out to `cocotab_harness.run_one` so each job is a clean process (no cross-job
GPU memory leakage / import-state pollution between backbones).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--job-list", required=True, help="jsonl file of jobs")
    ap.add_argument("--ctx", type=int, default=10000)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--force", action="store_true",
                    help="pass --force to run_one (re-run even if OK exists)")
    args = ap.parse_args()

    jobs = []
    with open(args.job_list) as f:
        for line in f:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))

    print(f"[worker gpu{args.gpu_id}] {len(jobs)} jobs", flush=True)
    for i, j in enumerate(jobs):
        # jobs are serialised as JSON lists [backbone, family, dataset, method]
        if isinstance(j, (list, tuple)):
            bb, fam, ds, m = j[0], j[1], j[2], j[3]
        else:
            bb, fam, ds, m = j["backbone"], j["family"], j["dataset"], j["method"]
        t0 = time.time()
        cmd = [sys.executable, "-m", "cocotab_harness.run_one",
               "--backbone", bb, "--family", fam, "--dataset", ds,
               "--method", m, "--gpu-id", "0",  # CUDA_VISIBLE_DEVICES pins us already
               "--ctx", str(args.ctx), "--n-estimators", str(args.n_estimators)]
        if bb == "tabicl_v2" and m == "CoCoTab":
            cmd += ["--talent-name", ds]
        if bb == "tabpfn_v3" and m == "CoCoTab":
            cmd += ["--tune"]  # per-dataset CoCoTab hparam tuning
        if args.force:
            cmd += ["--force"]
        print(f"[worker gpu{args.gpu_id}] {i+1}/{len(jobs)} {bb}/{fam}/{ds}/{m} ...", flush=True)
        r = subprocess.run(cmd, cwd=REPO)
        dt = time.time() - t0
        tag = "OK" if r.returncode == 0 else f"FAIL(rc={r.returncode})"
        print(f"[worker gpu{args.gpu_id}]    -> {tag} ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
