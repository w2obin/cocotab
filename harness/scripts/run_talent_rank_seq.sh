#!/usr/bin/env bash
# Sequential per-GPU TALENT-Bin variant runner: runs the given variant list
# one after another on this GPU (avoids 2 procs/GPU OOM).
# Usage: CUDA_VISIBLE_DEVICES=<r> run_talent_rank_seq.sh <r> <variant1> [variant2 ...]
set -e
RANK=$1; shift
VARIANTS="$@"
REPO=/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab
export PYTHONPATH=/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src:/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/scripts:${REPO}/tabtune/TabTune-main:/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval
cd $REPO
for v in $VARIANTS; do
  echo "===== rank ${RANK} variant ${v} ====="
  python3 -u cocotab_harness/scripts/run_tab5_talent.py --rank $RANK --world_size 16 --variant $v --epochs 60
done
echo "===== rank ${RANK} ALL DONE ====="
