#!/usr/bin/env bash
# Run Table 4 + Table 6 jobs serially on one GPU.
# Pass job specs via temp files (avoids nested-quoting hell in `bash -c`).
# Usage: bash cocotab_harness/run_tables46_batch.sh [GPU_ID]
set -u
cd /mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab
GPU=${1:-0}
TMP=$(mktemp -d)
python3 -c "
import json, sys; sys.path.insert(0, '.')
from cocotab_harness.tables46 import build_tab4_jobs, build_tab6_jobs
for j in build_tab4_jobs() + build_tab6_jobs():
    print(json.dumps(j))
" > "$TMP/jobs.jsonl"
N=$(wc -l < "$TMP/jobs.jsonl")
echo "[tables46] $N jobs on GPU$GPU"
i=0
while IFS= read -r line; do
  i=$((i+1))
  echo "[tables46] $i/$N ..."
  echo "$line" > "$TMP/job.json"
  CUDA_VISIBLE_DEVICES=$GPU timeout 1800 python3 -m cocotab_harness.run_table46 \
      --job "$line" --gpu-id 0 --force 2>&1 | tail -1
done < "$TMP/jobs.jsonl"
rm -rf "$TMP"
echo "[tables46] batch done"