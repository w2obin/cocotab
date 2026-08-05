"""Rerun the missing fair-protocol insurance cells found by the consistency audit.

Two job batches:
  A) Table2 insurance (tab6-style, ctx2k balanced, 50k test, 60ep) — fills gaps:
     chongwu {Zero-Shot, Naive FT, PEFT}, yiliao {Zero-Shot, Naive FT, PEFT}
     (Long-Term already complete; Pet-Health/Hospitalization CoCoTab reuse tab5/fig6).
  B) Table4 Hospi REAL (yiliao) ctx{2k,5k,10k} x {random,balanced} x {Zero-Shot, Naive FT, CoCoTab}
     — replaces the mislabeled chongwu row.

Each cell = one JSON job passed to run_table46.py. PEFT cells run with
FT_PEFT_EPOCHS=60 (fair). Fan out across GPUs by rank/world_size.
"""
import argparse, json, os, subprocess, sys

REPO = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab"
OUT = os.path.join(REPO, "cocotab_harness", "_results_tables")
RUNNER = os.path.join(REPO, "cocotab_harness", "run_table46.py")
PPU_SRC = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/src"
PPU_SCR = "/mnt/aifordata-p/common/aifordata/340109/qiuwanghui/tabicl-ppu/scripts"
PYTHONPATH = f"{PPU_SRC}:{PPU_SCR}"
ABL_PRIOR = os.path.join(REPO, "cocotab_harness", "_paper", "_abl_priors")

BIZ = {"bx_changqi": "Long-Term", "bx_chongwu": "Pet-Health", "bx_yiliao": "Hospi"}


def tab2_jobs():
    """tab6-style fair cells for the missing Table2 insurance baselines."""
    j = []
    for ds in ["bx_chongwu", "bx_yiliao"]:
        for m in ["Zero-Shot", "Naive FT", "PEFT"]:
            j.append({"table": "tab6", "backbone": "tabicl_v2", "family": "insurance",
                      "dataset": ds, "ctx": 2000, "method": m, "biz": BIZ[ds]})
    return j


def tab4_hospi_jobs():
    """REAL yiliao Table4 row: ctx{2,5,10}k x {random,balanced} x {ZS,Naive,CoCoTab}."""
    j = []
    for ctx in [2000, 5000, 10000]:
        for strat in ["random", "balanced"]:
            for m in ["Zero-Shot", "Naive FT", "CoCoTab"]:
                j.append({"table": "tab4", "backbone": "tabicl_v2", "family": "insurance",
                          "dataset": "bx_yiliao", "biz": "Hospi", "ctx": ctx, "strategy": strat,
                          "method": m})
    return j


def run_cell(job, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=PYTHONPATH,
               FT_PEFT_EPOCHS="60", FT_NATIVE_EPOCHS="60")
    # tab6 _path() keys only on {backbone}|{method} → chongwu & yiliao same-method
    # cells would overwrite each other. For the table2-insurance (tab6) batch we
    # copy the result JSON into a per-dataset filename (tab2fair_<ds>_<m>.json)
    # so all 6 baselines survive AND we always --force (to capture ACC).
    # tab4 _path already includes biz/ctx/strat/method → collision-free; skip if
    # an OK result already exists (don't waste GPU re-running the 16 done cells).
    extra_dst = None
    force = True
    if job["table"] == "tab6" and job.get("family") == "insurance":
        ds = job["dataset"].replace("bx_", "")
        extra_dst = os.path.join(OUT, f"tab2fair_{ds}_{job['method'].replace(' ','_')}.json")
        force = True  # tab2 baselines: always rerun to capture ACC
    elif job["table"] == "tab4":
        # tab4: skip if done OK (collision-free filename, so cache is safe)
        from cocotab_harness.run_table46 import _path
        p = _path(job)
        if os.path.exists(p):
            try:
                if json.load(open(p)).get("status") == "OK":
                    return None
            except Exception:
                pass
    cmd = [sys.executable, RUNNER, "--job", json.dumps(job), "--gpu-id", "0"]
    if force:
        cmd.append("--force")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if extra_dst and r.returncode == 0:
        src = os.path.join(OUT, f"tab6_tabicl_v2_{job['method'].replace(' ','_')}.json")
        if os.path.exists(src):
            import shutil
            shutil.copy(src, extra_dst)
            d = json.load(open(extra_dst))
            print(f"  -> {os.path.basename(extra_dst)} auc={d.get('auc')} acc={d.get('acc')}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, choices=["tab2", "tab4hospi", "both"])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world_size", type=int, default=16)
    args = ap.parse_args()
    jobs = []
    if args.batch in ("tab2", "both"):
        jobs += tab2_jobs()
    if args.batch in ("tab4hospi", "both"):
        jobs += tab4_hospi_jobs()
    mine = jobs[args.rank::args.world_size]
    print(f"[rerun r{args.rank}] batch={args.batch} {len(mine)}/{len(jobs)} jobs", flush=True)
    for jb in mine:
        m = jb["method"]
        print(f"[rerun r{args.rank}] {jb['table']} {jb.get('biz',BIZ.get(jb['dataset']))} "
              f"ctx{jb.get('ctx')} {jb.get('strategy','-')} {m} -> GPU{args.rank}", flush=True)
        r = run_cell(jb, args.rank)
        out = (r.stdout or "").strip().split("\n")[-1] if (r.stdout or "").strip() else ""
        print(f"  exit={r.returncode} {out[:200]}", flush=True)
        if r.returncode != 0:
            print(f"  ERR: {r.stderr[-300:]}", flush=True)
    print(f"[rerun r{args.rank}] DONE", flush=True)


if __name__ == "__main__":
    main()
