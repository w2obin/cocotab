#!/bin/bash
# Sharded 16-GPU inference for one ckpt, then merge. Supports mask / no-mask.
# Same inference setting for all compared ckpts:
#   ctx 10K, query chunk 2K, 4 estimators (each random-samples its own ctx).
# Usage: infer_sharded_cmp.sh <ckpt> <output_dir> <mask_topk|none> [num_shards] [mask_type]
#   mask_topk=none  -> baseline, no MaskedRowInteraction (--mask_type omitted)
#   mask_type       -> add_pn (default) | add_raw | mul_raw | mul_pn | adaptive | learnable
set -e

CKPT="$1"
OUTDIR="$2"
TOPK="$3"
NSHARDS="${4:-16}"
MASK_TYPE="${5:-add_pn}"

cd /root/tabicl-ppu
mkdir -p "$OUTDIR"
rm -f "$OUTDIR"/shard_*.npz "$OUTDIR"/shard_*.log

if [ "$TOPK" = "none" ]; then
  MASK_ARGS=""
else
  MASK_ARGS="--mask_type $MASK_TYPE --mask_topk $TOPK --mask_embed_dim 32"
fi

COMMON="--dataset yiwai --max_ctx_size 10000 --n_estimators 4 --per_estimator_ctx \
  --chunk_size 2000 --ctx_sample random $MASK_ARGS"

echo "[cmp] ckpt=$CKPT outdir=$OUTDIR topk=$TOPK nshards=$NSHARDS mask='$MASK_ARGS'"

pids=()
for ((i=0; i<NSHARDS; i++)); do
  CUDA_VISIBLE_DEVICES=$i python scripts/infer_bx.py \
    --ckpt "$CKPT" --output_dir "$OUTDIR" $COMMON \
    --num_shards "$NSHARDS" --shard_id "$i" \
    > "$OUTDIR/shard_${i}.log" 2>&1 &
  pids+=($!)
done

echo "[cmp] launched ${#pids[@]} shards, waiting ..."
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [ "$fail" -ne 0 ]; then
  echo "[cmp] ERROR: a shard failed; check $OUTDIR/shard_*.log"
  exit 1
fi

echo "[cmp] all shards done, merging ..."
# Pass full config to merge so metrics.json records the true inference setting.
python scripts/infer_bx.py --ckpt "$CKPT" --output_dir "$OUTDIR" --merge $COMMON
