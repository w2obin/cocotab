"""Build column-structure prior tensors from LLM consensus grouping.

Reads the consensus JSON and training CSV to produce a prior .pt file
containing the column-column affinity matrix S and per-column stability g,
aligned to the exact feature column order used by finetune_bx.py.

Usage:
    python scripts/build_prior.py \
        --consensus /path/to/yiwai_grouping_consensus.json \
        --train_csv /path/to/bx_yiwai_data_train.csv \
        --output prior_yiwai.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def parse_args():
    p = argparse.ArgumentParser(description="Build prior S and g from consensus grouping")
    p.add_argument("--consensus", type=str, required=True, help="Path to yiwai_grouping_consensus.json")
    p.add_argument("--train_csv", type=str, required=True, help="Path to bx_yiwai_data_train.csv")
    p.add_argument("--output", type=str, default="prior_yiwai.pt", help="Output .pt file path")
    return p.parse_args()


def main():
    args = parse_args()

    # 1. Extract feature column names (same logic as finetune_bx.py for yiwai)
    drop_cols = ["train_test_label", "if_dead"]
    df = pd.read_csv(args.train_csv, nrows=1)
    feat_cols = [c for c in df.columns if c not in drop_cols]
    C = len(feat_cols)
    print(f"[prior] Feature columns: {C}")

    # 2. Load consensus JSON
    with open(args.consensus, "r") as f:
        consensus = json.load(f)

    group_names = consensus["matrix"]["group_names"]
    G = len(group_names)
    group_to_idx = {name: i for i, name in enumerate(group_names)}
    print(f"[prior] Groups: {G} — {group_names}")

    # Build lookup: column_name -> assignment entry
    assignments = consensus["matrix"]["assignments"]
    col_to_assignment = {a["column"]: a for a in assignments}

    # 3. Build P (C x G) and g (C,)
    P = np.zeros((C, G), dtype=np.float32)
    g = np.zeros(C, dtype=np.float32)

    missing = []
    for i, col_name in enumerate(feat_cols):
        entry = col_to_assignment.get(col_name)
        if entry is None:
            missing.append(col_name)
            g[i] = 0.5  # low trust for unmatched columns
            continue
        for grp_name, weight in entry["groups"].items():
            if grp_name in group_to_idx:
                P[i, group_to_idx[grp_name]] = weight
        g[i] = entry.get("confidence", 0.5)

    if missing:
        print(f"[prior] WARNING: {len(missing)} columns not found in consensus (using g=0.5)")
        if len(missing) <= 10:
            print(f"        {missing}")

    # Consensus hypergraph structure (paper §4.3): incidence A (one-hot over
    # each column's primary consensus group) and per-hyperedge weight ω_g
    # (group-wise mean pairwise co-grouping ω_g = ⟨G_jl⟩ over j,l∈G_g, j≠l);
    # α = A ω feeds L_struct (§4.4).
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
            np.fill_diagonal(sub, 0.0)  # j != l
            omega[gi] = sub.sum() / (len(members) * (len(members) - 1))
        else:
            omega[gi] = 0.0
    alpha = (A * omega[np.newaxis, :]).sum(axis=1)

    # 4. Compute S = P @ P^T, zero diagonal, row-normalize
    S = P @ P.T  # (C, C)
    np.fill_diagonal(S, 0.0)

    row_sums = S.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-8)
    S = S / row_sums

    # Sanity checks
    zero_rows = (S.sum(axis=1) < 1e-6).sum()
    if zero_rows > 0:
        print(f"[prior] WARNING: {zero_rows} rows in S have near-zero sum (isolated columns)")

    S_tensor = torch.from_numpy(S)
    g_tensor = torch.from_numpy(g)
    A_tensor = torch.from_numpy(A)
    omega_tensor = torch.from_numpy(omega)
    alpha_tensor = torch.from_numpy(alpha)

    print(f"[prior] S shape: {S_tensor.shape}")
    print(f"[prior] A shape: {A_tensor.shape} omega=[{omega_tensor.min():.3f},{omega_tensor.max():.3f}] alpha_mean={alpha_tensor.mean():.4f}")
    print(f"[prior] g range: [{g_tensor.min():.4f}, {g_tensor.max():.4f}], mean={g_tensor.mean():.4f}")
    print(f"[prior] S row sums: min={S_tensor.sum(1).min():.6f}, max={S_tensor.sum(1).max():.6f}")

    # 5. Save
    output_path = Path(args.output)
    torch.save({
        "S": S_tensor,
        "g": g_tensor,
        "A": A_tensor,
        "omega": omega_tensor,
        "alpha": alpha_tensor,
        "col_names": feat_cols,
        "group_names": group_names,
    }, output_path)
    print(f"[prior] Saved to {output_path}")


if __name__ == "__main__":
    main()
