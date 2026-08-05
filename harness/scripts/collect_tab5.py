"""Collect Table 5 (ablation) + Figure 6 (sensitivity) result JSONs into
consolidated artifacts and render the Figure 6 PDF.

Inputs:
  cocotab_harness/_paper/_abl_results/tab5_<variant>_<ds>.json   (14 insurance cells)
  cocotab_harness/_paper/_fig6_results/fig6_<dm|lam>_<val>_<ds>.json (16 cells)

Outputs:
  cocotab_harness/_paper/_abl_results/tab5_ablation.json   (3x7 matrix: AUC + ACC)
  pic/mofo_fig_sensitivity_3ds_barline.pdf                 (the Figure 6 plot)
  also prints the Table 5 LaTeX row body for direct paste.

TALENT-Bin row values are injected from a separate TALENT aggregation (run
separately). For now TALENT-Bin cells without reruns fall back to the known
archive overalls (single=0.8827, w/o-hyper=0.8879, cocotab=0.8876) where the
ablation protocol matches; adaptive-graph variants w/o-adp/one/direct on
TALENT-Bin are filled from the freshly-run TALENT results if present.
"""
from __future__ import annotations

import glob
import json
import os
import sys

ABL_DIR = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper/_abl_results"
FIG_DIR = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper/_fig6_results"
OUT_TAB5 = os.path.join(ABL_DIR, "tab5_ablation.json")

VARIANTS = ["wo_adp", "one", "direct", "wo_hyper", "statistic", "single", "cocotab"]
DSETS = {"chongwu": "Pet Health", "changqi": "Long-Term", "yiliao": "Hospitalization"}


def load_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def collect_tab5():
    mat = {}  # dataset -> variant -> {auc, acc}
    for f in sorted(glob.glob(os.path.join(ABL_DIR, "tab5_*.json"))):
        j = load_json(f)
        if not j or j.get("status") != "OK":
            continue
        v = j["variant"]; ds = j["dataset"]
        mat.setdefault(ds, {})[v] = {"auc": round(j["auc"], 4), "acc": round(j["acc"], 4),
                                     "train_s": round(j.get("train_time_s", 0), 0)}
    # print matrix
    print("\n=== TABLE 5 ablation (AUC) ===")
    print(f"{'Dataset':<14}" + "".join(f"{v:>9}" for v in VARIANTS))
    for ds in ["chongwu", "changqi"]:
        name = DSETS.get(ds, ds)
        row = mat.get(ds, {})
        print(f"{name:<14}" + "".join(f"{row.get(v,{}).get('auc','--'):>9}" if isinstance(row.get(v,{}).get('auc','--'),str) or row.get(v) else f"{'--':>9}" for v in VARIANTS))
    json.dump(mat, open(OUT_TAB5, "w"), indent=2)
    print(f"\nsaved {OUT_TAB5}")
    return mat


def collect_fig6():
    """Return {dataset: {dm: {val:auc}, lam: {val:auc}}}."""
    out = {}
    for f in sorted(glob.glob(os.path.join(FIG_DIR, "fig6_*.json"))):
        j = load_json(f)
        if not j or j.get("status") != "OK":
            continue
        ds = j["dataset"]; tag = j["tag"]
        auc = round(j["auc"], 4)
        out.setdefault(ds, {"dm": {}, "lam": {}})
        if tag.startswith("fig6_dm"):
            val = j["mask_embed_dim"]; out[ds]["dm"][val] = auc
        elif tag.startswith("fig6_lam"):
            val = j["lambda_max"]; out[ds]["lam"][val] = auc
    print("\n=== FIGURE 6 sensitivity (AUC) ===")
    for ds, sweeps in out.items():
        print(f"  {DSETS.get(ds,ds)}:")
        print("    d_m :", {k: sweeps['dm'].get(k) for k in sorted(sweeps['dm'])})
        print("    λ   :", {k: sweeps['lam'].get(k) for k in sorted(sweeps['lam'])})
    return out


def plot_fig6(fig6, pdf_path):
    """Clean 2-panel bar chart: left = d_m sweep, right = λ sweep.
    Each panel groups datasets as side-by-side bars so the curve shape is visible."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"[plot] matplotlib unavailable: {e}")
        return False

    datasets = list(fig6.keys())
    colors = ["#4C72B0", "#C44E52", "#55A868", "#8172B2"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    # --- Panel 1: d_m ---
    ax = axes[0]
    all_dms = sorted({d for ds in datasets for d in fig6[ds].get("dm", {})})
    x = np.arange(len(all_dms)); w = 0.8 / max(len(datasets), 1)
    for di, ds in enumerate(datasets):
        vals = [fig6[ds]["dm"].get(d) for d in all_dms]
        ax.bar(x + di * w - 0.4 + w / 2, vals, w, label=DSETS.get(ds, ds),
               color=colors[di % len(colors)])
    # mark best per dataset
    for di, ds in enumerate(datasets):
        best_d = max(fig6[ds]["dm"], key=fig6[ds]["dm"].get)
        bx = all_dms.index(best_d)
        ax.annotate(f"best={best_d}", (x[bx] + di * w - 0.4 + w / 2, fig6[ds]["dm"][best_d]),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7,
                    color=colors[di % len(colors)])
    ax.set_xticks(x); ax.set_xticklabels([str(d) for d in all_dms])
    ax.set_xlabel(r"embedding dimension $d_{\mathrm{m}}$")
    ax.set_ylabel("AUC"); ax.set_title(r"(a) Sensitivity to $d_{\mathrm{m}}$ ($\lambda=0.003$)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # --- Panel 2: λ ---
    ax = axes[1]
    all_lams = sorted({l for ds in datasets for l in fig6[ds].get("lam", {})})
    x = np.arange(len(all_lams))
    for di, ds in enumerate(datasets):
        vals = [fig6[ds]["lam"].get(l) for l in all_lams]
        ax.bar(x + di * w - 0.4 + w / 2, vals, w, label=DSETS.get(ds, ds),
               color=colors[di % len(colors)])
    for di, ds in enumerate(datasets):
        best_l = max(fig6[ds]["lam"], key=fig6[ds]["lam"].get)
        bx = all_lams.index(best_l)
        ax.annotate(f"best={best_l}", (x[bx] + di * w - 0.4 + w / 2, fig6[ds]["lam"][best_l]),
                    textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7,
                    color=colors[di % len(colors)])
    ax.set_xticks(x); ax.set_xticklabels([str(l) for l in all_lams])
    ax.set_xlabel(r"hypergraph loss weight $\lambda$")
    ax.set_ylabel("AUC"); ax.set_title(r"(b) Sensitivity to $\lambda$ ($d_{\mathrm{m}}=32$)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"[plot] saved {pdf_path}")
    return True


if __name__ == "__main__":
    tab5 = collect_tab5()
    fig6 = collect_fig6()
    if fig6:
        plot_fig6(fig6, "/mnt/aifordata2026-p/common/aifordata/340109/cocotab/pic/mofo_fig_sensitivity_3ds_barline.pdf")
