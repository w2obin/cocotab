#!/usr/bin/env bash
# Launch the full CoCoTab experiment fan-out across 16 PPU GPUs.
#
# Usage:
#   bash cocotab_harness/run_all.sh             # normal: only needs-run jobs
#   bash cocotab_harness/run_all.sh --methods Zero-Shot Naive FT   # subset of methods
#   bash cocotab_harness/run_all.sh --dry-run    # show per-GPU shard sizes, no launch
#
# The orchestrator filters to jobs that have no OK result yet, so this is safe
# to re-run: it re-attempts gaps + failures only, never re-does successful runs.
set -e
cd /mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab

NGPU=16
CTX=10000
EST=4

exec python3 -m cocotab_harness.orchestrator \
    --ngpu "$NGPU" --ctx "$CTX" --n-estimators "$EST" "$@"
