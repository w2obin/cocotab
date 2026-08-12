"""Build a Pearson-correlation column-structure prior for the "statistic" ablation.

Replaces the LLM-derived hypergraph prior with a purely statistical one: columns
are hierarchically clustered by |Pearson r|, producing the same prior artefact
format consumed by ConsensusGatedStructLoss:
    {S: (C,C) row-normalised affinity, g: (C,) per-column stability,
     col_names: list, group_names: list}

This is the "statistic" variant of paper Table 5: it removes LLM world knowledge
and uses only the empirical correlation structure of the training columns.

Usage:
    python build_pearson_prior.py --dataset changqi --output prior/bx_changqi_pearson.pt
    python build_pearson_prior.py --dataset changqi --output ... --max-groups 20 --corr-sample 50000
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

_LABEL = {"yiwai": "if_dead", "changqi": "cls_label", "yiliao": "cls_label", "chongwu": "is_valid_rpt"}
_FSLICE = {"changqi": (13, None)}
_FFILTER = {"yiliao": "_clean", "chongwu": "_clean"}
_DROP = {"yiwai": ["train_test_label", "if_dead"]}


def _features(df, dataset):
    if dataset in _FFILTER:
        cols = [c for c in df.columns if c.endswith(_FFILTER[dataset])]
    elif dataset in _FSLICE:
        s, e = _FSLICE[dataset]; cols = list(df.columns)[s:e] if e is None else list(df.columns)[s:e]
    else:
        cols = [c for c in df.columns if c not in _DROP.get(dataset, [])]
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["changqi", "yiliao", "chongwu", "yiwai"])
    ap.add_argument("--train_csv", default=None, help="override train CSV; default bx_<ds>_data_train.csv")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-groups", type=int, default=0, help="0 = auto (sqrt(C) capped [5,40])")
    ap.add_argument("--corr-sample", type=int, default=50000, help="rows subsampled for correlation (memory)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = f"/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/{args.dataset}"
    csv = args.train_csv or f"{d}/bx_{args.dataset}_data_train.csv"
    print(f"[pearson] reading {csv} (subsample {args.corr_sample} rows for corr) ...", flush=True)
    n_skip = 0
    df = pd.read_csv(csv)
    if len(df) > args.corr_sample:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(df), args.corr_sample, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
    feat_cols = _features(df, args.dataset)
    X = df[feat_cols].to_numpy(dtype=np.float32)
    C = len(feat_cols)
    print(f"[pearson] C={C} X={X.shape}", flush=True)

    # Pearson on columns, take |r|
    Xc = X - X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    Xn = Xc / std
    corr = (Xn.T @ Xn) / max(Xn.shape[0] - 1, 1)  # (C,C)
    A = np.abs(corr).astype(np.float32)
    np.nan_to_num(A, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    A = np.clip(A, 0.0, 1.0)
    np.fill_diagonal(A, 0.0)

    # hierarchical average-linkage clustering on (1 - |r|) distance in [0,1]
    G = args.max_groups
    if G <= 0:
        G = int(np.clip(round(np.sqrt(C)), 5, 40))
    dist = 1.0 - A
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, 1.0)
    cond = squareform(dist, checks=False)
    Z = linkage(cond, method="average")
    labels = fcluster(Z, t=G, criterion="maxclust")  # 1..G
    uniq = sorted(set(labels.tolist()))
    remap = {v: i for i, v in enumerate(uniq)}
    G = len(uniq)
    group_names = [f"grp_{i}" for i in range(G)]
    gidx = np.array([remap[l] for l in labels], dtype=np.int64)

    # P (C x G) one-hot of cluster assignment
    P = np.zeros((C, G), dtype=np.float32)
    P[np.arange(C), gidx] = 1.0
    # Consensus hypergraph structure (§4.3): inc = P (one-hot incidence), ω_g =
    # mean within-cluster |r| (j != l), α = inc ω (§4.4 L_struct weight).
    inc = P.copy()
    omega = np.zeros(G, dtype=np.float32)
    for gi in range(G):
        members = np.where(gidx == gi)[0]
        if len(members) > 1:
            sub = A[np.ix_(members, members)].copy()  # |r| block (A = |corr|)
            np.fill_diagonal(sub, 0.0)
            omega[gi] = sub.sum() / (len(members) * (len(members) - 1))
        else:
            omega[gi] = 0.0
    alpha = (inc * omega[np.newaxis, :]).sum(axis=1)

    # S = P P^T (columns in the same cluster affinity=1), zero diagonal, row-normalise
    S = P @ P.T
    np.fill_diagonal(S, 0.0)
    rs = S.sum(axis=1, keepdims=True); rs = np.maximum(rs, 1e-8)
    S = S / rs

    # g = mean within-cluster |r| (per-column stability of its correlation block)
    g = np.zeros(C, dtype=np.float32)
    for ci in range(G):
        members = np.where(gidx == ci)[0]
        if len(members) > 1:
            sub = A[np.ix_(members, members)]
            g[members] = sub.sum(axis=1) / max(len(members) - 1, 1)
        else:
            g[members] = 0.0
    g = np.clip(g, 0.0, 1.0)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save({"S": torch.from_numpy(S), "g": torch.from_numpy(g),
                "A": torch.from_numpy(inc), "omega": torch.from_numpy(omega),
                "alpha": torch.from_numpy(alpha),
                "col_names": list(feat_cols), "group_names": group_names,
                "method": "pearson", "n_groups": G}, args.output)
    print(f"[pearson] saved {args.output}: S={S.shape} g=[{g.min():.3f},{g.max():.3f}] mean={g.mean():.3f} "
          f"groups={G} (sizes {np.bincount(gidx).tolist()})", flush=True)


if __name__ == "__main__":
    main()
