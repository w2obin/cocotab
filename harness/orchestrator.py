"""16-GPU fan-out orchestrator for the CoCoTab harness.

Builds the full job list (backbone × family × dataset × method), filters it to
the "only run what's missing or config-mismatched" set, shards it round-robin
across N GPUs, and launches `cocotab_harness.run_one` per shard in parallel.

Design (mirrors the existing tabtune launcher convention, but cleaner):
  - one process per GPU, each process owns a strided slice of the job list
  - each process runs its jobs serially (run_one handles its own resume/OOM)
  - resume: run_one skips jobs that already have an OK result, so re-running
    the orchestrator is safe and cheap — it only re-attempts gaps + failures

The job list is generated from rosters + the paper spec (TabPNv3 × insurance
skipped). Tab4/Tab6 jobs (robustness / efficiency) are added by separate
helpers below and mixed into the same fan-out.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from cocotab_harness import datasets
from cocotab_harness.run_one import result_path, read_result

BACKBONES = ["tabicl_v2", "tabpfn_v3"]
METHODS = ["Zero-Shot", "Naive FT", "PEFT", "CoCoTab"]

# Table scope: which (backbone, family) cells are in the paper tables.
# TabPNv3 × insurance is SKIPPED per spec (handled in run_one too).
TABLE_FAMILIES = {
    "talent": ["tabicl_v2", "tabpfn_v3"],      # tables 2 (binary) + 3 (multiclass)
    "tabarena": ["tabicl_v2", "tabpfn_v3"],    # tables 2 + 3
    "insurance": ["tabicl_v2"],                # table 2 only; tabpfn_v3 skipped
}


def build_job_list(*, include_multiclass=True, include_methods=None,
                   include_backbones=None):
    """Enumerate (backbone, family, dataset, method) jobs for tables 2/3.

    Binary & multiclass talent are both covered (binary via talent_binclass_120,
    multiclass via multiclass_80); they share the 'talent' family and are later
    binned for the paper table by n_rows.
    """
    methods = include_methods or METHODS
    backbones = set(include_backbones) if include_backbones else None
    jobs = []
    # talent: binary 120 + multiclass 80
    talent_ds = datasets.talent_binary_roster()
    if include_multiclass:
        talent_ds = talent_ds + datasets.talent_multiclass_roster()
    for ds in talent_ds:
        for bb in TABLE_FAMILIES["talent"]:
            if backbones and bb not in backbones:
                continue
            for m in methods:
                jobs.append((bb, "talent", ds, m))
    # tabarena 34
    for ds in datasets.tabarena_roster():
        for bb in TABLE_FAMILIES["tabarena"]:
            if backbones and bb not in backbones:
                continue
            for m in methods:
                jobs.append((bb, "tabarena", ds, m))
    # insurance 3 (tabicl_v2 only)
    for ds in datasets.INSURANCE_DATASETS:
        for bb in TABLE_FAMILIES["insurance"]:
            if backbones and bb not in backbones:
                continue
            for m in methods:
                jobs.append((bb, "insurance", ds, m))
    return jobs


def needs_run(job, force=False):
    """A job needs (re)running if no OK result exists (or force)."""
    bb, fam, ds, m = job
    if bb == "tabpfn_v3" and fam == "insurance":
        return False  # spec: skip
    prior = read_result(bb, fam, ds, m)
    if force:
        return True
    if prior is None:
        return True
    # OK and NOT_RUN are terminal; only FAILED (or missing) needs a retry.
    return prior.get("status") not in ("OK", "NOT_RUN", "SKIPPED")


def shard(jobs, ngpu):
    return [jobs[i::ngpu] for i in range(ngpu)]


def launch_worker(gpu_id, jobs, log_dir, extra_args, tag=""):
    """Launch one process per GPU owning its strided job slice. Returns Popen."""
    os.makedirs(log_dir, exist_ok=True)
    tg = f"_{tag}" if tag else ""
    log_path = os.path.join(log_dir, f"worker{tg}_gpu{gpu_id}.log")
    log_f = open(log_path, "a")
    # Write the job list to a temp file so the worker loops over it.
    import tempfile
    list_file = tempfile.NamedTemporaryFile(mode="w", suffix=f".gpu{gpu_id}.jsonl",
                                            delete=False)
    for j in jobs:
        list_file.write(json.dumps(j) + "\n")
    list_file.close()
    cmd = [sys.executable, "-m", "cocotab_harness.worker",
           "--gpu-id", str(gpu_id), "--job-list", list_file.name] + extra_args
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    print(f"[orchestrator] gpu{gpu_id}: {len(jobs)} jobs -> {log_path}", file=sys.stderr)
    return subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngpu", type=int, default=16)
    ap.add_argument("--gpus", default=None,
                    help="comma-separated GPU ids to use (overrides --ngpu round-robin)")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--families", nargs="*", default=None,
                    help="restrict to these families (talent/tabarena/insurance)")
    ap.add_argument("--backbones", nargs="*", default=None,
                    help="restrict to these backbones (tabicl_v2/tabpfn_v3)")
    ap.add_argument("--no-multiclass", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-only", action="store_true",
                    help="print the filtered job list and exit")
    ap.add_argument("--ctx", type=int, default=10000)
    ap.add_argument("--n-estimators", type=int, default=4)
    ap.add_argument("--log-dir", default=os.path.join(REPO, "cocotab_harness", "_logs"))
    ap.add_argument("--tag", default="", help="suffix for worker log filenames (avoid clashes)")
    args = ap.parse_args()

    all_jobs = build_job_list(include_multiclass=not args.no_multiclass,
                              include_methods=args.methods,
                              include_backbones=args.backbones)
    if args.families:
        all_jobs = [j for j in all_jobs if j[1] in args.families]
    todo = [j for j in all_jobs if needs_run(j, force=args.force)]
    print(f"[orchestrator] total jobs={len(all_jobs)} needs-run={len(todo)}", file=sys.stderr)

    if args.list_only:
        for j in todo:
            print(json.dumps(j))
        return

    if args.gpus:
        gpu_ids = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    else:
        gpu_ids = list(range(args.ngpu))

    if args.dry_run:
        for i, sh in enumerate(shard(todo, len(gpu_ids))):
            print(f"gpu{gpu_ids[i]}: {len(sh)} jobs")
        return

    extra = ["--ctx", str(args.ctx), "--n-estimators", str(args.n_estimators)]
    if args.force:
        extra.append("--force")
    workers = []
    for i, sh in enumerate(shard(todo, len(gpu_ids))):
        if not sh:
            continue
        workers.append(launch_worker(gpu_ids[i], sh, args.log_dir, extra, tag=args.tag))
    rc = [w.wait() for w in workers]
    print(f"[orchestrator] done. exit codes={rc}", file=sys.stderr)


if __name__ == "__main__":
    main()
