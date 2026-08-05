"""Build per-dataset TALENT priors for the single (K=1, uniform-g) and statistic
(Pearson) ablation variants, matching the loader's column count.

Reuses tabicl_unified_eval.load._load_talent for the feature matrix so the
prior S is EXACTLY column-aligned with the model (no silent struct-loss zero).

Modes:
  --mode single    : LLM grouping, but g set uniform 1.0 (no consensus gating)
  --mode pearson   : |Pearson r| hierarchical clustering → S, g=mean within-cluster |r|

Output: _abl_priors_talent/<ds>_{single,pearson}.pt  (S,g,col_names,group_names)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

UNIFIED = "/mnt/aifordata-p/common/aifordata/340109/tabicl_unified_eval"
if UNIFIED not in sys.path:
    sys.path.insert(0, UNIFIED)
import load as _load  # _load_talent

GROUPING_DIR = "/mnt/aifordata-p/common/aifordata/340109/my-model/grouping/talent"
OUT_DIR = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper/_abl_priors_talent"


def build_single(ds, X, feat_dim):
    """LLM grouping + uniform g=1.0 (single query, no consensus gating)."""
    gj = json.load(open(os.path.join(GROUPING_DIR, f"{ds}_grouping.json")))
    m = gj["matrix"]; gn = m["group_names"]; G = len(gn)
    gi = {n: i for i, n in enumerate(gn)}
    col2a = {a["column"]: a for a in m["assignments"]}
    # talent loader columns are positional (no names); build P from the columns
    # the grouping knows. _load_talent concatenates num then ordinal-encoded cat
    # features; the grouping json column names are the ORIGINAL feature names.
    # Align by COUNT: if grouping assignment count == C, use it 1:1 in order;
    # else fall back to identity-like (each column its own group).
    C = feat_dim
    if len(m["assignments"]) == C and all(a["column"] for a in m["assignments"]):
        P = np.zeros((C, G), dtype=np.float32)
        for i, a in enumerate(m["assignments"]):
            for grp, w in a["groups"].items():
                if grp in gi:
                    P[i, gi[grp]] = w
    else:
        # mismatch: each column own group
        G = C; gn = [f"grp_{i}" for i in range(C)]
        P = np.eye(C, dtype=np.float32)
    S = P @ P.T; np.fill_diagonal(S, 0.0)
    rs = np.maximum(S.sum(1, keepdims=True), 1e-8); S = (S / rs).astype(np.float32)
    g = np.ones(C, dtype=np.float32)  # single query: uniform trust
    return torch.from_numpy(S), torch.from_numpy(g), list(gn)


def build_pearson(X, feat_dim, max_groups=0):
    C = feat_dim
    Xc = X - X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True); std[std < 1e-8] = 1.0
    Xn = Xc / std
    corr = (Xn.T @ Xn) / max(Xn.shape[0] - 1, 1)
    A = np.abs(corr).astype(np.float32)
    np.nan_to_num(A, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    A = np.clip(A, 0.0, 1.0); np.fill_diagonal(A, 0.0)
    G = max_groups if max_groups > 0 else int(np.clip(round(np.sqrt(C)), 5, 40))
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    dist = np.clip(1.0 - A, 0.0, 1.0); np.fill_diagonal(dist, 0.0)
    try:
        cond = squareform(dist, checks=False)
        Z = linkage(cond, method="average")
        labels = fcluster(Z, t=G, criterion="maxclust")
    except Exception:
        labels = np.zeros(C, dtype=int)
    uniq = sorted(set(labels.tolist())); remap = {v: i for i, v in enumerate(uniq)}
    G = len(uniq); gn = [f"grp_{i}" for i in range(G)]
    gidx = np.array([remap[l] for l in labels], dtype=np.int64)
    P = np.zeros((C, G), dtype=np.float32); P[np.arange(C), gidx] = 1.0
    S = P @ P.T; np.fill_diagonal(S, 0.0)
    rs = np.maximum(S.sum(1, keepdims=True), 1e-8); S = (S / rs).astype(np.float32)
    g = np.zeros(C, dtype=np.float32)
    for ci in range(G):
        members = np.where(gidx == ci)[0]
        if len(members) > 1:
            g[members] = A[np.ix_(members, members)].sum(axis=1) / max(len(members) - 1, 1)
        else:
            g[members] = 0.0
    g = np.clip(g, 0.0, 1.0)
    return torch.from_numpy(S), torch.from_numpy(g), list(gn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all", help="comma-sep names or 'all'")
    ap.add_argument("--mode", required=True, choices=["single", "pearson"])
    ap.add_argument("--max-groups", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_p = "/mnt/aifordata-p/common/aifordata/340109/qwh/TALENT-main/开源数据集结果.csv"
    import csv
    all_names = []
    with open(csv_p) as f:
        r = csv.reader(f); next(r)
        for row in r:
            if row and row[0].strip():
                all_names.append(row[0].strip())
    names = all_names if args.datasets == "all" else [s.strip() for s in args.datasets.split(",")]
    ok = 0
    for i, ds in enumerate(names, 1):
        outp = os.path.join(OUT_DIR, f"{ds}_{args.mode}.pt")
        if os.path.exists(outp):
            ok += 1; continue
        try:
            X, y, _Xte, _yte = _load._load_talent(ds)
            C = X.shape[1]
            if args.mode == "single":
                S, g, gn = build_single(ds, X, C)
            else:
                S, g, gn = build_pearson(X[:, :C], C, args.max_groups)
            torch.save({"S": S, "g": g, "col_names": [f"f{i}" for i in range(C)],
                        "group_names": gn, "method": args.mode}, outp)
            ok += 1
            if i % 20 == 0:
                print(f"[{args.mode}] {i}/{len(names)} {ds} S={tuple(S.shape)} g_mean={float(g.mean()):.3f}", flush=True)
        except Exception as e:
            print(f"[{args.mode}] ERR {ds}: {str(e)[:120]}", flush=True)
    print(f"[{args.mode}] done {ok}/{len(names)} priors in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
