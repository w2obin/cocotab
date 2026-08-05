#!/usr/bin/env bash
set -e
RANK=$1; shift
DS="$@"
REPO=/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab
export PYTHONPATH=/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src:/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/scripts:${REPO}/tabtune/TabTune-main:/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval
cd $REPO
for v in one direct statistic single; do
  python3 -u cocotab_harness/scripts/run_tab5_talent.py --rank $RANK --world_size 16 --variant $v --epochs 60 --datasets "$DS"
done
echo "rank $RANK RERUN DONE"
