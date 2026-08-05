#!/usr/bin/env bash
# Phase 2b: single-card full infer for the 6 trained cells (shards=1, no shard-npz
# corruption). 8 cells run in parallel, one GPU each (GPU 0..7).
# The 2 OOM cells (long_random_10k, hospi_random_10k) have no best.ckpt and are
# run separately with reduced memory (struct_max_rows lowered) — see rerun_oom10k.sh.
set -u
cd /mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab
OUT=cocotab_harness/_paper/_rerun
PY="python3 -m cocotab_harness.scripts.run_structraw_bx"

# tag|dataset|strategy|ctx  (only the 6 trained cells)
CELLS=(
  "long_balanced_2k|changqi|balanced|2000"
  "long_balanced_5k|changqi|balanced|5000"
  "long_random_2k|changqi|random|2000"
  "long_random_5k|changqi|random|5000"
  "hospi_random_2k|chongwu|random|2000"
  "hospi_random_5k|chongwu|random|5000"
)

echo "===== Phase 2b: single-card full infer for 6 trained cells (GPU 0..5) ====="
PIDS=()
gpu=0
for spec in "${CELLS[@]}"; do
  IFS='|' read -r tag ds strat ctx <<< "$spec"
  # clean any stale shards from the failed sharded run
  rm -f "$OUT/$tag/shard_*.npz" "$OUT/$tag/metrics.json" 2>/dev/null
  echo "[infer] GPU$gpu $tag ($ds $strat ctx$ctx) — single-card full test"
  CUDA_VISIBLE_DEVICES=$gpu $PY --dataset $ds --ctx $ctx --strategy $strat \
      --epochs 60 --tag $tag --outdir "$OUT" --mode infer-only \
      > "$OUT/$tag.infer2.log" 2>&1 &
  PIDS+=($!)
  gpu=$((gpu+1))
done
echo "waiting for 6 infer jobs: ${PIDS[@]}"
fail=0
for p in "${PIDS[@]}"; do wait $p || fail=$((fail+1)); done
echo "Phase 2b done ($fail failures)"

echo ""
echo "===== RESULTS (tab4 cells) ====="
for spec in "${CELLS[@]}"; do
  IFS='|' read -r tag _ _ _ <<< "$spec"
  python3 -c "import json;d=json.load(open('$OUT/$tag.json'));print('$tag: auc=%.4f acc=%.4f train=%.0fs test=%.0fs peak=%.1fGB'%(d.get('auc') or 0,d.get('acc') or 0,d.get('train_time_s') or 0,d.get('test_time_s') or 0,d.get('peak_gpu_gb') or 0))" 2>/dev/null || echo "$tag: FAILED"
done
