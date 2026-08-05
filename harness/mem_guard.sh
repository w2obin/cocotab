#!/usr/bin/env bash
# mem_guard.sh — kill runaway python jobs that breach an RSS ceiling.
# Insurance (1.8M rows × 632 feats) training can balloon to hundreds of GB and
# OOM the whole box (1536GB), starving the other 15 GPUs. This guard kills any
# `cocotab_harness` / finetune_struct python proc exceeding RSS_LIMIT_GB so the
# run stays alive but the runaway cell is recorded as FAILED (run_one wraps it).
set -u
LIMIT_GB=${1:-250}
SLEEP=${2:-30}
echo "[mem_guard] watching, kill procs > ${LIMIT_GB}GB RSS every ${SLEEP}s"
while true; do
  # snapshot RSS+pid of python procs; kill over limit
  while read -r rss_kb pid rest; do
    rss_gb=$((rss_kb / 1024 / 1024))
    if [ "$rss_gb" -gt "$LIMIT_GB" ]; then
      cmd=$(ps -o cmd= -p "$pid" 2>/dev/null | cut -c1-80)
      echo "[mem_guard] $(date +%H:%M:%S) KILL pid=$pid rss=${rss_gb}GB — $cmd"
      kill -9 "$pid" 2>/dev/null
    fi
  done < <(ps -eo rss=,pid=,cmd= 2>/dev/null | grep -iE "python.*(run_one|run_table46|finetune_struct|infer_bx|build_prior|tabtune)" | grep -v grep)
  sleep "$SLEEP"
done