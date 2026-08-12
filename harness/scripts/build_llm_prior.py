"""Rebuild LLM-driven column-structure priors for insurance, aligned to the
loader's exact feature columns, from the consensus grouping JSON.

Two modes (paper Table 5 hypergraph variants):
  --mode consensus  (default CoCoTab): g = per-column consensus stability from
                    the K-run agentic loop (n_runs consensus). This is the full
                    LLM-driven hypergraph prior.
  --mode single     (K=1, "single" ablation): removes the consensus design and
                    the agentic loop. g is set uniform 1.0 (a single run has no
                    cross-run stability to gate on); the column→group assignment
                    is the same consensus grouping so the variant isolates the
                    consensus-gating effect.

Priors produced this way are column-aligned with the loader (e.g. changqi=632,
yiliao=634, chongwu=417), so ConsensusGatedStructLoss no longer silently returns
zero on column-count mismatch.

Usage:
    python build_llm_prior.py --dataset changqi --mode consensus \
        --output /mnt/.../prior_talent/bx_changqi.pt
    python build_llm_prior.py --dataset changqi --mode single \
        --output /mnt/.../prior_talent/bx_changqi_single.pt
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

_LABEL = {"yiwai": "if_dead", "changqi": "cls_label", "yiliao": "cls_label", "chongwu": "is_valid_rpt"}
_FSLICE = {"changqi": (13, None)}
_FFILTER = {"yiliao": "_clean", "chongwu": "_clean"}
_DROP = {"yiwai": ["train_test_label", "if_dead"]}
_GROUPING = {
    "changqi": "/mnt/aifordata-p/common/aifordata/340109/my-model/grouping/changqi_grouping.json",
    "chongwu": "/mnt/aifordata-p/common/aifordata/340109/my-model/grouping/chongwu_grouping.json",
    "yiliao": "/mnt/aifordata-p/common/aifordata/340109/my-model/grouping/yiliao_grouping.json",
    "yiwai": "/mnt/aifordata-p/common/aifordata/340109/my-model/grouping/yiwai_grouping.json",
}


def _features(df, dataset):
    if dataset in _FFILTER:
        return [c for c in df.columns if c.endswith(_FFILTER[dataset])]
    if dataset in _FSLICE:
        s, e = _FSLICE[dataset]
        return list(df.columns)[s:e] if e is None else list(df.columns)[s:e]
    return [c for c in df.columns if c not in _DROP.get(dataset, [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(_LABEL.keys()))
    ap.add_argument("--mode", default="consensus", choices=["consensus", "single"])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    d = f"/mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/{args.dataset}"
    df = pd.read_csv(f"{d}/bx_{args.dataset}_data_train.csv", nrows=2)
    feat_cols = _features(df, args.dataset)
    C = len(feat_cols)
    print(f"[llm-prior] {args.dataset} mode={args.mode} C={C}", flush=True)

    gj = json.load(open(_GROUPING[args.dataset]))
    m = gj["matrix"]
    gn = m["group_names"]; G = len(gn)
    gi = {n: i for i, n in enumerate(gn)}
    col2a = {a["column"]: a for a in m["assignments"]}
    stab = gj.get("consensus", {}).get("per_column_stability", {})

    P = np.zeros((C, G), dtype=np.float32)
    gvec = np.zeros(C, dtype=np.float32)
    missing = []
    for i, c in enumerate(feat_cols):
        a = col2a.get(c)
        if a is None:
            missing.append(c); gvec[i] = 0.5; continue
        for grp, w in a["groups"].items():
            if grp in gi:
                P[i, gi[grp]] = w
        if args.mode == "single":
            gvec[i] = 1.0  # single run: no consensus gating → uniform trust
        else:
            gvec[i] = float(stab.get(c, a.get("confidence", 0.5)))
    if missing:
        print(f"[llm-prior] WARNING {len(missing)} loader cols not in grouping (g=0.5)", flush=True)

    # Consensus hypergraph structure (paper §4.3): incidence A (one-hot over
    # each column's primary consensus group) and per-hyperedge ω_g (group-wise
    # mean pairwise co-grouping); α = A ω feeds L_struct (§4.4).
    P_pair = P @ P.T
    has_assign = (P.sum(axis=1) > 0)
    primary = P.argmax(axis=1)
    A = np.zeros((C, G), dtype=np.float32)
    A[np.arange(C)[has_assign], primary[has_assign]] = 1.0
    omega = np.zeros(G, dtype=np.float32)
    for gi in range(G):
        members = np.where(A[:, gi] > 0)[0]
        if len(members) > 1:
            sub = P_pair[np.ix_(members, members)].copy()
            np.fill_diagonal(sub, 0.0)
            omega[gi] = sub.sum() / (len(members) * (len(members) - 1))
        else:
            omega[gi] = 0.0
    alpha = (A * omega[np.newaxis, :]).sum(axis=1)

    S = P @ P.T
    np.fill_diagonal(S, 0.0)
    rs = np.maximum(S.sum(axis=1, keepdims=True), 1e-8)
    S = (S / rs).astype(np.float32)
    gvec = np.clip(gvec, 0.0, 1.0).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    n_runs = gj.get("consensus", {}).get("n_runs", "?")
    torch.save({"S": torch.from_numpy(S), "g": torch.from_numpy(gvec),
                "A": torch.from_numpy(A), "omega": torch.from_numpy(omega),
                "alpha": torch.from_numpy(alpha),
                "col_names": list(feat_cols), "group_names": list(gn),
                "method": "llm", "mode": args.mode, "n_runs": n_runs, "n_groups": G}, args.output)
    sizes = np.bincount(P.argmax(1)).tolist() if (P.sum(1) > 0).any() else []
    print(f"[llm-prior] saved {args.output}: S={S.shape} g_mean={float(gvec.mean()):.3f} "
          f"n_groups={G} n_runs={n_runs} (sizes {sizes})", flush=True)


if __name__ == "__main__":
    main()
