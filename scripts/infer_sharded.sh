#!/bin/bash
# Run sharded inference across 16 PPU GPUs, then merge for metrics.
# Usage: infer_sharded.sh <ckpt> <output_dir> <mask_topk> [num_shards]
set -e

CKPT="$1"
OUTDIR="$2"
TOPK="$3"
NSHARDS="${4:-16}"

cd /root/tabicl-ppu
mkdir -p "$OUTDIR"
rm -f "$OUTDIR"/shard_*.npz

echo "[sharded] ckpt=$CKPT outdir=$OUTDIR topk=$TOPK nshards=$NSHARDS"

pids=()
for ((i=0; i<NSHARDS; i++)); do
  CUDA_VISIBLE_DEVICES=$i python scripts/infer_bx.py --dataset yiwai \
    --ckpt "$CKPT" \
    --output_dir "$OUTDIR" \
    --mask_type add_pn --mask_topk "$TOPK" --mask_embed_dim 32 \
    --max_ctx_size 10000 --n_estimators 4 --per_estimator_ctx --chunk_size 2000 \
    --num_shards "$NSHARDS" --shard_id "$i" \
    > "$OUTDIR/shard_${i}.log" 2>&1 &
  pids+=($!)
done

echo "[sharded] launched ${#pids[@]} shards, waiting ..."
fail=0
for p in "${pids[@]}"; do
  wait "$p" || fail=1
done

if [ "$fail" -ne 0 ]; then
  echo "[sharded] ERROR: a shard failed; check $OUTDIR/shard_*.log"
  exit 1
fi

echo "[sharded] all shards done, merging ..."
python scripts/infer_bx.py --dataset yiwai --ckpt "$CKPT" \
  --output_dir "$OUTDIR" --merge \
  --mask_type add_pn --mask_topk "$TOPK" --mask_embed_dim 32
