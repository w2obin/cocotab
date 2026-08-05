#!/usr/bin/env bash
# 16-卡补跑 OOM/缺失的 insurance struct_raw CoCoTab cells.
# 8 cells (table4: Long balanced 2k/5k + Long random 2k/5k/10k + Hospi random 2k/5k/10k).
# table6 CoCoTab row reuses the long_balanced_2k cell (same recipe + timing, --for-table6).
#
# Phase 1: 8 train-only jobs in parallel (GPU 0..7), each balanced-ctx struct_raw train (epochs=60).
# Phase 2: 8 infer jobs in parallel, each using 2 shards on a GPU pair (0:1, 2:3, ..., 14:15).
set -u
cd /mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab

OUT=cocotab_harness/_paper/_rerun
mkdir -p "$OUT"
PY="python3 -m cocotab_harness.scripts.run_structraw_bx"

# tag|dataset|strategy|ctx
CELLS=(
  "long_balanced_2k|changqi|balanced|2000"
  "long_balanced_5k|changqi|balanced|5000"
  "long_random_2k|changqi|random|2000"
  "long_random_5k|changqi|random|5000"
  "long_random_10k|changqi|random|10000"
  "hospi_random_2k|chongwu|random|2000"
  "hospi_random_5k|chongwu|random|5000"
  "hospi_random_10k|chongwu|random|10000"
)

echo "===== Phase 1: train 8 cells on GPU 0..7 (epochs=60, balanced-ctx struct_raw) ====="
PIDS=()
gpu=0
for spec in "${CELLS[@]}"; do
  IFS='|' read -r tag ds strat ctx <<< "$spec"
  echo "[train] GPU$gpu $tag ($ds $strat ctx$ctx)"
  CUDA_VISIBLE_DEVICES=$gpu $PY --dataset $ds --ctx $ctx --strategy $strat \
      --epochs 60 --tag $tag --outdir "$OUT" --mode train-only \
      > "$OUT/$tag.train.log" 2>&1 &
  PIDS+=($!)
  gpu=$((gpu+1))
done
echo "waiting for 8 train jobs: ${PIDS[@]}"
fail=0
for p in "${PIDS[@]}"; do wait $p || fail=$((fail+1)); done
echo "Phase 1 done ($fail failures)"
ls "$OUT"/*.json 2>/dev/null | head

echo ""
echo "===== Phase 2: infer 8 cells, 2 shards each on GPU pair (0:1, 2:3, ..., 14:15) ====="
PIDS=()
idx=0
for spec in "${CELLS[@]}"; do
  IFS='|' read -r tag ds strat ctx <<< "$spec"
  g0=$((idx*2)); g1=$((idx*2+1))
  gpulist="$g0,$g1"
  echo "[infer] GPUs[$gpulist] $tag"
  CUDA_VISIBLE_DEVICES=$g0 $PY --dataset $ds --ctx $ctx --strategy $strat \
      --epochs 60 --tag $tag --outdir "$OUT" --mode infer-only \
      --infer-shards 2 --infer-gpus "$gpulist" \
      > "$OUT/$tag.infer.log" 2>&1 &
  PIDS+=($!)
  idx=$((idx+1))
done
echo "waiting for 8 infer jobs: ${PIDS[@]}"
fail2=0
for p in "${PIDS[@]}"; do wait $p || fail2=$((fail2+1)); done
echo "Phase 2 done ($fail2 failures)"

echo ""
echo "===== table6: re-mark long_balanced_2k as the table6 CoCoTab row (same cell+timing) ====="
python3 - "$OUT/long_balanced_2k.json" "$OUT/tab6_cocotab.json" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(src))
d["tag"] = "tab6_cocotab"; d["for_table6"] = True
json.dump(d, open(dst, "w"), indent=2, ensure_ascii=False)
print(f"wrote {dst}: auc={d.get('auc')} train={d.get('train_time_s')} test={d.get('test_time_s')} peak={d.get('peak_gpu_gb')}")
PY

echo ""
echo "===== ALL RESULTS ====="
for spec in "${CELLS[@]}"; do
  IFS='|' read -r tag _ _ _ <<< "$spec"
  f="$OUT/$tag.json"
  [ -f "$f" ] && echo "$tag: $(python3 -c "import json;d=json.load(open('$f'));print('auc=%.4f acc=%.4f train=%.0fs test=%.0fs peak=%s'%(d.get('auc',-1),d.get('acc',-1),d.get('train_time_s',0),d.get('test_time_s',0),d.get('peak_gpu_gb')))" 2>/dev/null)" || echo "$tag: MISSING"
done
echo "tab6_cocotab: $(python3 -c "import json;d=json.load(open('$OUT/tab6_cocotab.json'));print('auc=%.4f train=%.0fs test=%.0fs peak=%s params=%s'%(d.get('auc',-1),d.get('train_time_s',0),d.get('test_time_s',0),d.get('peak_gpu_gb'),d.get('n_trainable_params'))" 2>/dev/null)"
