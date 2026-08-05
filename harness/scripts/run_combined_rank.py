"""Per-rank combined dispatcher: runs this GPU's Table-5 cells THEN its Figure-6
cells, sequentially (two processes on one 96GB GPU risks OOM at ~70GB each).

Each of the 16 ranks is launched as one background process bound to GPU=rank.
The two sub-launchers do NOT share the OUT dir, so results never collide.

Usage (one per GPU):
    CUDA_VISIBLE_DEVICES=<r> python3 run_combined_rank.py --rank <r> --world_size 16
"""
from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_tab5_ablation as T5
import run_fig6_sensitivity as F6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--only", choices=["tab5", "fig6", "both"], default="both")
    args, rest = ap.parse_known_args()
    # mirror into the sub-launchers' argv expectation
    sys.argv = ["run_combined_rank.py", "--rank", str(args.rank),
                "--world_size", str(args.world_size), "--epochs", str(args.epochs)]

    if args.only in ("tab5", "both"):
        print(f"[rank {args.rank}] === TABLE 5 cells ===", flush=True)
        T5.main()
    if args.only in ("fig6", "both"):
        print(f"[rank {args.rank}] === FIGURE 6 cells ===", flush=True)
        F6.main()
    print(f"[rank {args.rank}] === ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
