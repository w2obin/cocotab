#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stat_grouping_runner.py
=======================
对一份 CSV 的特征列做【纯统计聚类】, 不调用任何 LLM。

适用场景: 列名无语义(如 categorical_feature_N / continuous_feature_N),
          LLM 语义聚类既不稳定也无意义。此时改用列的真实统计画像聚类,
          产出可直接作为先验列结构消费的 JSON。

聚类维度(按优先级):
  1. 近零方差/常量列(std≈0 或 unique≤1)            -> "constant"
  2. 二值 flag(unique≤2 且取值在 {0,1} 或两点)     -> "binary_flag"
  3. 低基数类别(整数编码 + unique 偏小)             -> "low_card_categorical"
  4. 高基数连续(float, unique 多)                   -> "continuous"
  连续列内部再按【分布相似度】(|mean|/std 物理量级 + 值域)细分子组,
  避免 410 列全挤一组。

输出 schema 与 schema_grouping_runner 的共识结果兼容:
  {
    "reasoning": {"entities":[...], "groups":[...]},
    "matrix": {"group_names":[...], "assignments":[{column,groups,primary_group,confidence}]},
    "consensus": {"method":"statistical", "n_groups":..., "group_sizes":{...}, ...}
  }

用法:
  python stat_grouping_runner.py \
      --csv .../qwen_lijian_data_train.csv \
      --exclude label \
      --out .../qwen_lijian_grouping.json \
      [--nrows 5000] [--max-groups 12]
"""

import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


# --------------------------------------------------------------------------- #
# 1. 列画像 (与 schema_grouping_runner.profile_columns 字段兼容, 便于复用)
# --------------------------------------------------------------------------- #
def profile_columns(df: pd.DataFrame, feature_cols) -> dict:
    n = len(df)
    columns = []
    for c in feature_cols:
        s = df[c]
        null_cnt = int(s.isna().sum())
        nunique = int(s.nunique(dropna=True))
        obj = {
            "name": c,
            "dtype": str(s.dtype),
            "nullable": bool(null_cnt > 0),
            "null_rate": round(null_cnt / n, 4) if n else 0.0,
            "unique_count": nunique,
            "unique_rate": round(nunique / n, 4) if n else 0.0,
        }
        if pd.api.types.is_numeric_dtype(s.dtype):
            sd = s.dropna()
            if len(sd):
                obj["min"] = round(float(sd.min()), 6)
                obj["max"] = round(float(sd.max()), 6)
                obj["mean"] = round(float(sd.mean()), 6)
                obj["std"] = round(float(sd.std()), 6)
        columns.append(obj)
    return {"columns": columns}


# --------------------------------------------------------------------------- #
# 2. 分桶: 把每列归入一个【语义可解释的统计桶】
#    返回 {col: bucket}; bucket 可能再带 sub-label(连续列细分时用)
# --------------------------------------------------------------------------- #
def bucketize(df: pd.DataFrame, feature_cols):
    """
    返回 (col2bucket, buckets_meta)
      col2bucket:  {col_name: (bucket, meta_dict)}
      buckets_meta: {bucket: {"description": str}}
    """
    col2bucket = {}
    buckets_meta = {
        "constant": {"description": "近零方差/常量列: std≈0 或 unique≤1, 无判别信息"},
        "binary_flag": {"description": "二值标志列: unique≤2 且取值在 {0,1} 等两点"},
        "low_card_categorical": {"description": "低基数类别特征: 整数编码、基数偏低"},
        "continuous": {"description": "高基数连续特征: float, 取值丰富"},
        "other": {"description": "无法归入以上桶的列(非数值/异常)"},
    }

    n = len(df)
    for c in feature_cols:
        s = df[c]
        sd = s.dropna()
        nunique = int(s.nunique(dropna=True))
        is_num = pd.api.types.is_numeric_dtype(s.dtype)
        std = float(sd.std()) if (is_num and len(sd)) else float("nan")

        # 1) 常量 / 近零方差
        if nunique <= 1 or (is_num and not np.isnan(std) and std < 1e-9):
            col2bucket[c] = "constant"
            continue

        # 2) 二值 flag (unique<=2, 且数值两端)
        if is_num and nunique <= 2:
            vals = sorted([float(x) for x in sd.unique()])
            # 0/1 风格, 或任意两点
            col2bucket[c] = "binary_flag"
            continue

        # 3) 低基数类别: 整数编码 + 基数不太大
        if is_num and pd.api.types.is_integer_dtype(s.dtype):
            # categorical_feature_N 通常是 int 编码; 低基数阈值取 50
            col2bucket[c] = "low_card_categorical"
            continue
        if is_num and nunique <= 50 and pd.api.types.is_integer_dtype(s.dtype):
            col2bucket[c] = "low_card_categorical"
            continue

        # 4) 高基数连续
        if is_num and pd.api.types.is_float_dtype(s.dtype):
            col2bucket[c] = "continuous"
            continue

        # 5) 非数值 / 兜底: 若唯一值不多, 当低基类别; 否则 other
        if nunique <= 50:
            col2bucket[c] = "low_card_categorical"
        else:
            col2bucket[c] = "other"

    return col2bucket, buckets_meta


# --------------------------------------------------------------------------- #
# 3. 连续桶内部细分: 按分布画像(量级/离散度)做层次聚类, 拆成若干子组
#    避免 383 个 continuous_feature 全挤在一个组里、失去先验意义。
# --------------------------------------------------------------------------- #
def subcluster_continuous(df, cols, max_groups: int):
    """
    用列的标准化画像向量 [|mean|, std, log1p(unique), log1p(range)] 做层次聚类,
    切成 <= max_groups 个子组。返回 {col: sub_id(1-based)}。
    列名编号本身【不】作为特征——只看统计画像。
    """
    if len(cols) <= 1:
        return {c: 1 for c in cols}

    mat = []
    for c in cols:
        s = df[c].dropna()
        mean = float(abs(s.mean())) if len(s) else 0.0
        std = float(s.std()) if len(s) else 0.0
        rng = float(s.max() - s.min()) if len(s) else 0.0
        uniq = float(s.nunique())
        vec = np.array([np.log1p(mean), np.log1p(std + 1e-9),
                        np.log1p(uniq), np.log1p(rng + 1e-9)], dtype=float)
        mat.append(vec)
    X = np.vstack(mat)
    # 标准化, 避免某个维度量级压倒其它
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    # 距离矩阵 -> 层次聚类(average linkage, 确定性)
    from scipy.spatial.distance import pdist
    condensed = pdist(X, metric="euclidean")
    Z = linkage(condensed, method="average")
    k = max(2, min(max_groups, len(cols)))
    labels = fcluster(Z, t=k, criterion="maxclust")
    return {c: int(l) for c, l in zip(cols, labels)}


# --------------------------------------------------------------------------- #
# 4. 组装成兼容 schema_grouping_runner 的输出 schema
# --------------------------------------------------------------------------- #
def build_result(df, feature_cols, col2bucket, buckets_meta, max_groups):
    # 连续桶细分
    cont_cols = [c for c in feature_cols if col2bucket[c] == "continuous"]
    cont_sub = subcluster_continuous(df, cont_cols, max_groups=max(2, max_groups - 3)) \
        if cont_cols else {}

    # 构造最终组名
    # 规则: constant / binary_flag / low_card_categorical 各自一组;
    #       continuous -> "continuous_1", "continuous_2", ... (按子簇)
    members = defaultdict(list)
    for c in feature_cols:
        b = col2bucket[c]
        if b == "continuous":
            grp = f"continuous_{cont_sub.get(c, 1)}"
        else:
            grp = b
        members[grp].append(c)

    # 组描述
    group_names = sorted(members.keys())
    groups_meta_out = []
    for g in group_names:
        if g.startswith("continuous_"):
            desc = "高基数连续特征子组(按分布画像聚类: |mean|/std/unique/range 相近)"
        else:
            desc = buckets_meta[g]["description"]
        groups_meta_out.append({"name": g, "description": desc})

    # 每列 assignment (membership=1.0, 硬分桶; confidence 给一个反映桶稳定性的值)
    assignments = []
    for c in feature_cols:
        b = col2bucket[c]
        if b == "continuous":
            grp = f"continuous_{cont_sub.get(c, 1)}"
        else:
            grp = b
        # confidence: 常量列 0.5(信息少); 二值/低基类别 0.9(分桶明确); 连续子组 0.8
        conf = {"constant": 0.5, "binary_flag": 0.9,
                "low_card_categorical": 0.9, "continuous": 0.8, "other": 0.6}.get(b, 0.7)
        assignments.append({
            "column": c,
            "groups": {grp: 1.0},
            "primary_group": grp,
            "confidence": conf,
        })

    result = {
        "reasoning": {
            "profiling": {},
            "entities": [{"name": g, "columns": members[g]} for g in group_names],
            "affinities": [],
            "groups": groups_meta_out,
        },
        "matrix": {
            "group_names": group_names,
            "assignments": assignments,
        },
        "consensus": {
            "method": "statistical",
            "note": "非 LLM 聚类: 列名无语义, 改用真实统计画像分桶; "
                    "continuous 内部按 |mean|/std/unique/range 层次聚类细分。",
            "n_groups": len(group_names),
            "group_sizes": {g: len(members[g]) for g in group_names},
            "bucket_definition": {
                "constant": "std<1e-9 或 unique<=1",
                "binary_flag": "数值列 & unique<=2",
                "low_card_categorical": "整数编码(或 <=50 唯一值)的低基数列",
                "continuous": "float 高基数列, 再按分布聚类细分(continuous_K)",
                "other": "非数值 & 唯一值>50",
            },
        },
    }
    return result


def main():
    ap = argparse.ArgumentParser(description="对 CSV 特征列做纯统计聚类(不调 LLM)。")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=["label"],
                    help="要剔除的目标/标签列(默认: label)")
    ap.add_argument("--input-json-out", default=None,
                    help="可选: 列画像 JSON 落盘路径")
    ap.add_argument("--nrows", type=int, default=None,
                    help="只读前 N 行(大文件加速;统计基于样本)")
    ap.add_argument("--max-groups", type=int, default=12,
                    help="continuous 子组数的上限(默认 12)")
    args = ap.parse_args()

    print(f"[1/4] 读取 CSV: {args.csv}", flush=True)
    df = pd.read_csv(args.csv, nrows=args.nrows)
    print(f"      shape = {df.shape}", flush=True)

    exclude = set(args.exclude)
    feature_cols = [c for c in df.columns if c not in exclude]
    dropped = [c for c in df.columns if c in exclude]
    print(f"[2/4] 剔除目标列 {dropped} -> 保留特征列 {len(feature_cols)} 个", flush=True)

    profile = profile_columns(df, feature_cols)
    if args.input_json_out:
        with open(args.input_json_out, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
        print(f"      已保存列画像: {args.input_json_out}", flush=True)

    print(f"[3/4] 统计分桶聚类 ...", flush=True)
    col2bucket, buckets_meta = bucketize(df, feature_cols)
    # 分桶计数
    bucket_cnt = defaultdict(int)
    for c in feature_cols:
        bucket_cnt[col2bucket[c]] += 1
    for b, cnt in sorted(bucket_cnt.items()):
        print(f"      桶 {b:24s}: {cnt} 列", flush=True)

    result = build_result(df, feature_cols, col2bucket, buckets_meta, args.max_groups)

    print(f"[4/4] 写出 -> {args.out}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    cons = result["consensus"]
    print(f"\n完成 ✅  method={cons['method']}  分组数={cons['n_groups']}"
          f"  ->  {args.out}", flush=True)
    print("各组规模:", cons["group_sizes"], flush=True)


if __name__ == "__main__":
    main()
