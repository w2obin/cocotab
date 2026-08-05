#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
schema_grouping_runner.py
=========================
端到端运行 prompts.py 中的 SCHEMA_GROUPING_PROMPT,对一份 CSV 的特征列做自适应语义分组。

流程:
  1. 读取 CSV,剔除目标/标签列,只保留特征列
  2. 为每个特征列计算真实统计画像(严格符合 prompt 要求的 schema,绝不编造)
  3. 把 input_json 安全注入到 prompt(规避 r-string 中 JSON 大括号导致的 str.format KeyError)
  4. 调用 Claude(Anthropic Messages API,走环境里的 ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN)
  5. 解析模型返回的唯一 JSON 对象,做约束校验,落盘

用法:
  python schema_grouping_runner.py \
      --csv  /mnt/aifordata-p/common/aifordata/383047/tabpfn_test/data/bx_data/yiwai/bx_yiwai_data_train.csv \
      --exclude train_test_label if_dead \
      --out  /mnt/aifordata-p/common/aifordata/340109/my-model/yiwai_grouping.json

  # 只想生成输入画像、先不调模型(干跑):
  python schema_grouping_runner.py --csv ... --exclude ... --dry-run
"""

import os
import re
import sys
import json
import argparse

import numpy as np
import pandas as pd

# 复用同目录下 prompts.py 里的模板
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import SCHEMA_GROUPING_PROMPT


# --------------------------------------------------------------------------- #
# 1. 列画像:严格按 prompt 要求的字段生成,数值统计全部来自真实数据
# --------------------------------------------------------------------------- #
def profile_columns(df: pd.DataFrame, feature_cols, sample_n: int = 2) -> dict:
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
            "sample_values": [str(x) for x in s.dropna().unique()[:sample_n]],
        }
        if pd.api.types.is_numeric_dtype(s.dtype):
            sd = s.dropna()
            if len(sd):
                obj["min"] = round(float(sd.min()), 4)
                obj["max"] = round(float(sd.max()), 4)
                obj["mean"] = round(float(sd.mean()), 4)
                obj["std"] = round(float(sd.std()), 4)
        columns.append(obj)
    return {"columns": columns}


# --------------------------------------------------------------------------- #
# 2. 安全注入 input_json
#    prompts.py 用的是 r"""...""" 且正文里含有 JSON 示例的 { },
#    直接 .format() 会抛 KeyError/ValueError。这里只替换 {input_json} 占位符。
# --------------------------------------------------------------------------- #
def build_prompt(input_json_str: str, lean: bool = False) -> str:
    if "{input_json}" not in SCHEMA_GROUPING_PROMPT:
        raise ValueError("SCHEMA_GROUPING_PROMPT 中找不到 {input_json} 占位符")
    prompt = SCHEMA_GROUPING_PROMPT.replace("{input_json}", input_json_str)
    if lean:
        # 列数很多时,逐列的 reasoning.profiling 会撑爆输出预算。
        # 追加一条覆盖指令:省略 profiling,保留 entities/affinities/groups 与完整 matrix。
        prompt += (
            "\n\n# Output Override (HIGH PRIORITY)\n"
            "由于列数较多,请在输出 JSON 中【省略】reasoning.profiling 字段(置为 {} 即可),"
            "但必须完整保留 reasoning.entities / affinities / groups,以及 matrix 中"
            "对每一个输入列的 assignment。不要省略任何列的 assignment。"
        )
    return prompt


# --------------------------------------------------------------------------- #
# 3. 调用 Claude(Anthropic Messages API,raw requests,无需安装 anthropic SDK)
# --------------------------------------------------------------------------- #
def call_claude(prompt: str, model: str, max_tokens: int = 32000,
                temperature: float = 0.0, max_retries: int = 6) -> tuple:
    """返回 (text, stop_reason)。对 429 / 5xx 做指数退避重试。"""
    import time
    import requests

    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
    if not token:
        raise RuntimeError("未找到 ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY 环境变量")

    url = f"{base_url}/v1/messages"
    headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "x-api-key": token,
        "authorization": f"Bearer {token}",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=900)
            if resp.status_code in (429, 500, 502, 503, 504, 529):
                # 优先用服务端 Retry-After,否则指数退避
                ra = resp.headers.get("retry-after")
                wait = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else min(60, 2 ** attempt * 3)
                print(f"        ⏳ {resp.status_code},{wait:.0f}s 后重试 "
                      f"(第 {attempt+1}/{max_retries} 次)", flush=True)
                time.sleep(wait)
                last_err = requests.HTTPError(f"{resp.status_code}")
                continue
            resp.raise_for_status()
            data = resp.json()
            # Anthropic 返回 content: [{type:text, text:...}, ...]
            parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
            return "".join(parts).strip(), data.get("stop_reason")
        except requests.exceptions.RequestException as e:
            last_err = e
            wait = min(60, 2 ** attempt * 3)
            print(f"        ⏳ 网络异常 {type(e).__name__},{wait:.0f}s 后重试 "
                  f"(第 {attempt+1}/{max_retries} 次)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"调用模型失败,已重试 {max_retries} 次:{last_err}")


# --------------------------------------------------------------------------- #
# 4. 从模型输出里抽取唯一 JSON 对象
# --------------------------------------------------------------------------- #
def extract_json(text: str) -> dict:
    # 去掉 ```json ... ``` 围栏
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    # 截取第一个 { 到最后一个 }
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("模型输出中未找到 JSON 对象:\n" + text[:500])
    return json.loads(text[start:end + 1])


# --------------------------------------------------------------------------- #
# 5. 约束校验(对应 prompt 的 Constraints)
# --------------------------------------------------------------------------- #
def validate(result: dict, feature_cols):
    matrix = result.get("matrix", {})
    group_names = matrix.get("group_names", [])
    assignments = matrix.get("assignments", [])
    assigned = {a["column"] for a in assignments}

    issues = []
    missing = set(feature_cols) - assigned
    if missing:
        issues.append(f"{len(missing)} 个特征列未被分配,例如 {list(missing)[:5]}")
    # 每组至少 1 列 membership>=0.5
    for g in group_names:
        if not any(float(a.get("groups", {}).get(g, 0)) >= 0.5 for a in assignments):
            issues.append(f"组 '{g}' 没有任何 membership>=0.5 的列")
    # per-column sum <= 1 (留 1e-6 容差)
    for a in assignments:
        ssum = sum(float(v) for v in a.get("groups", {}).values())
        if ssum > 1.0 + 1e-6:
            issues.append(f"列 '{a['column']}' membership 之和 {ssum:.3f} > 1")
    return issues


# --------------------------------------------------------------------------- #
# 6. 方案 D —— 共识聚类(consensus clustering)
#    解决"多次运行不一致"问题。组名/组数每次都变,无法按组名计票,
#    因此改用"两列是否被分到一起"这种【与组名无关】的信号来投票。
# --------------------------------------------------------------------------- #
def primary_map(result: dict) -> dict:
    """从一次运行结果里抽出 {column: primary_group}。"""
    out = {}
    for a in result.get("matrix", {}).get("assignments", []):
        col = a.get("column")
        pg = a.get("primary_group")
        if pg is None:
            groups = a.get("groups", {})
            pg = max(groups, key=groups.get) if groups else None
        if col is not None and pg is not None:
            out[col] = pg
    return out


def consensus_cluster(cols, run_maps, k=None):
    """
    cols:     列名列表(以首次成功运行的覆盖为准)
    run_maps: list[dict]  每个元素是一次运行的 {col: primary_group}
    k:        目标簇数;None 则取各次运行组数的众数

    返回 (labels, coassoc, k)
      labels:  np.array,每列的共识簇编号
      coassoc: 共识(co-association)矩阵 ∈ [0,1]
    """
    from collections import Counter
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform

    n = len(cols)
    idx = {c: i for i, c in enumerate(cols)}
    same = np.zeros((n, n))     # 两列被分到同一组的次数
    both = np.zeros((n, n))     # 两列同时出现在某次运行里的次数

    for amap in run_maps:
        present = [c for c in cols if c in amap]
        for a in range(len(present)):
            ia = idx[present[a]]
            ga = amap[present[a]]
            for b in range(a + 1, len(present)):
                ib = idx[present[b]]
                both[ia, ib] += 1; both[ib, ia] += 1
                if ga == amap[present[b]]:
                    same[ia, ib] += 1; same[ib, ia] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        coassoc = np.where(both > 0, same / both, 0.0)
    np.fill_diagonal(coassoc, 1.0)

    # 距离 = 1 - 共识概率,层次聚类(average linkage,确定性)
    dist = 1.0 - coassoc
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0          # 强制对称,消除浮点误差
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")

    if k is None:
        ks = [len(set(m.values())) for m in run_maps if m]
        k = Counter(ks).most_common(1)[0][0] if ks else 2
    k = max(2, min(k, n))
    labels = fcluster(Z, t=k, criterion="maxclust")
    return labels, coassoc, int(k)


def build_consensus_result(cols, labels, coassoc, run_maps, run_results):
    """把共识簇组装回 prompt 规定的输出 schema,并附稳定性指标。"""
    from collections import Counter, defaultdict

    members = defaultdict(list)
    for c, l in zip(cols, labels):
        members[int(l)].append(c)

    # 组名:簇内成员在各次运行中获得最多的那个原始组名(众数)
    cluster_name = {}
    used = set()
    for l in sorted(members):
        votes = Counter()
        for amap in run_maps:
            for c in members[l]:
                if c in amap:
                    votes[amap[c]] += 1
        nm = votes.most_common(1)[0][0] if votes else f"group_{l}"
        if nm in used:                      # 避免重名
            nm = f"{nm}#{l}"
        used.add(nm)
        cluster_name[l] = nm

    # 沿用各次运行的组描述(取该组名第一次出现的 description)
    desc_lookup = {}
    for res in run_results:
        for g in res.get("reasoning", {}).get("groups", []):
            desc_lookup.setdefault(g.get("name", ""), g.get("description", ""))

    idx = {c: i for i, c in enumerate(cols)}

    # 每列稳定性 = 它与本簇其它成员的平均共识度
    assignments = []
    col_stability = {}
    for c, l in zip(cols, labels):
        l = int(l)
        peers = [p for p in members[l] if p != c]
        if peers:
            stab = float(np.mean([coassoc[idx[c], idx[p]] for p in peers]))
        else:
            stab = 1.0
        col_stability[c] = stab
        nm = cluster_name[l]
        assignments.append({
            "column": c,
            "groups": {nm: round(stab, 3)},
            "primary_group": nm,
            "confidence": round(stab, 3),     # 共识度即置信度
        })

    group_names = [cluster_name[l] for l in sorted(members)]
    groups_meta = [{"name": cluster_name[l],
                    "description": desc_lookup.get(cluster_name[l], "")}
                   for l in sorted(members)]

    # 整体稳定性:所有列稳定性均值
    overall = float(np.mean(list(col_stability.values()))) if col_stability else 0.0

    result = {
        "reasoning": {
            "profiling": {},
            "entities": [{"name": cluster_name[l], "columns": members[l]}
                         for l in sorted(members)],
            "affinities": [],
            "groups": groups_meta,
        },
        "matrix": {
            "group_names": group_names,
            "assignments": assignments,
        },
        "consensus": {
            "n_runs": len(run_maps),
            "n_groups": len(group_names),
            "overall_stability": round(overall, 4),
            "group_sizes": {cluster_name[l]: len(members[l]) for l in sorted(members)},
            "per_column_stability": {c: round(v, 3) for c, v in col_stability.items()},
        },
    }
    return result


def run_once(prompt, model, max_tokens, raw_path=None):
    """跑一次模型,返回 (result_dict, stop_reason)。失败抛异常。"""
    raw, stop_reason = call_claude(prompt, model=model, max_tokens=max_tokens)
    if raw_path:
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(raw)
    result = extract_json(raw)
    return result, stop_reason


def main():
    ap = argparse.ArgumentParser(description="Run SCHEMA_GROUPING_PROMPT on a CSV's feature columns.")
    ap.add_argument("--csv", required=True, help="输入 CSV 路径")
    ap.add_argument("--out", required=True, help="分组结果 JSON 输出路径")
    ap.add_argument("--exclude", nargs="*", default=["train_test_label", "if_dead"],
                    help="要剔除的目标/标签列(默认: train_test_label if_dead)")
    ap.add_argument("--input-json-out", default=None,
                    help="可选:把生成的列画像 input_json 也落盘到该路径")
    ap.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-8"),
                    help="模型 ID(默认取环境变量 ANTHROPIC_MODEL)")
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--lean-output", action="store_true",
                    help="列数多时建议开启:让模型省略逐列 reasoning.profiling,只产出分组与 matrix,"
                         "避免输出被 max_tokens 截断")
    ap.add_argument("--nrows", type=int, default=None,
                    help="只读前 N 行做画像(大文件加速;统计基于样本)")
    # ---- 方案 D:共识投票 ----
    ap.add_argument("--consensus-runs", type=int, default=1,
                    help="方案D:跑 K 次并对结果做共识聚类(consensus clustering),降低多次运行的不一致。"
                         "默认 1=单次运行(老行为)。建议 5~7。")
    ap.add_argument("--consensus-k", type=int, default=None,
                    help="共识聚类的目标组数;不指定则取 K 次运行组数的众数")
    ap.add_argument("--consensus-temperature", type=float, default=0.7,
                    help="共识投票时每次运行的 temperature(需要一定随机性才有投票意义,默认 0.7)")
    ap.add_argument("--consensus-delay", type=float, default=10.0,
                    help="共识投票时两次运行之间的间隔秒数,避免触发限流(默认 10s)")
    ap.add_argument("--dry-run", action="store_true",
                    help="只生成 input_json 与最终 prompt,不调用模型")
    args = ap.parse_args()

    print(f"[1/5] 读取 CSV: {args.csv}", flush=True)
    df = pd.read_csv(args.csv, nrows=args.nrows)
    print(f"      shape = {df.shape}", flush=True)

    exclude = set(args.exclude)
    feature_cols = [c for c in df.columns if c not in exclude]
    dropped = [c for c in df.columns if c in exclude]
    print(f"[2/5] 剔除目标列 {dropped} -> 保留特征列 {len(feature_cols)} 个", flush=True)

    profile = profile_columns(df, feature_cols)
    input_json_str = json.dumps(profile, ensure_ascii=False)
    if args.input_json_out:
        with open(args.input_json_out, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
        print(f"      已保存列画像: {args.input_json_out}", flush=True)

    print(f"[3/5] 构造 prompt(input_json 约 {len(input_json_str)/1024:.1f} KB"
          f"{', lean-output' if args.lean_output else ''})", flush=True)
    prompt = build_prompt(input_json_str, lean=args.lean_output)

    if args.dry_run:
        dry_path = args.out + ".prompt.txt"
        with open(dry_path, "w", encoding="utf-8") as f:
            f.write(prompt)
        print(f"[dry-run] 未调用模型。完整 prompt 已写入: {dry_path}", flush=True)
        return

    # ===================== 方案 D:共识投票路径 ===================== #
    if args.consensus_runs and args.consensus_runs > 1:
        K = args.consensus_runs
        print(f"[4/5] 方案D 共识投票:跑 {K} 次(temperature={args.consensus_temperature})", flush=True)
        import time
        run_results, run_maps = [], []
        for i in range(K):
            if i > 0 and args.consensus_delay > 0:
                time.sleep(args.consensus_delay)
            try:
                raw_path = f"{args.out}.run{i+1}.raw.txt"
                raw, stop_reason = call_claude(
                    prompt, model=args.model, max_tokens=args.max_tokens,
                    temperature=args.consensus_temperature)
                with open(raw_path, "w", encoding="utf-8") as f:
                    f.write(raw)
                res = extract_json(raw)
                pmap = primary_map(res)
                run_results.append(res)
                run_maps.append(pmap)
                ng = len(set(pmap.values()))
                flag = " ⚠截断" if stop_reason == "max_tokens" else ""
                print(f"      run {i+1}/{K}: {len(pmap)} 列, {ng} 组{flag}", flush=True)
            except Exception as e:
                print(f"      run {i+1}/{K}: ✗ 失败({type(e).__name__}: {str(e)[:120]})", flush=True)

        if len(run_maps) < 2:
            print("      ✗ 成功运行不足 2 次,无法做共识。请检查上面的报错。", flush=True)
            sys.exit(1)

        # 以"在多数次运行中出现"的列为准(取所有运行覆盖列的并集里、出现≥半数的)
        from collections import Counter
        col_freq = Counter()
        for m in run_maps:
            col_freq.update(m.keys())
        cols = [c for c in feature_cols if col_freq.get(c, 0) >= max(2, len(run_maps) // 2 + 1)]
        if not cols:
            cols = [c for c in feature_cols if c in col_freq]
        print(f"[5/5] 共识聚类:{len(cols)} 列 × {len(run_maps)} 次运行 ...", flush=True)

        labels, coassoc, k = consensus_cluster(cols, run_maps, k=args.consensus_k)
        result = build_consensus_result(cols, labels, coassoc, run_maps, run_results)

        issues = validate(result, cols)
        cons = result["consensus"]
        print(f"      共识组数={cons['n_groups']}  整体稳定性={cons['overall_stability']:.3f}", flush=True)
        if issues:
            print("      ⚠ 校验告警:", flush=True)
            for it in issues:
                print("        -", it, flush=True)
        else:
            print("      ✓ 全部约束通过", flush=True)

        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n完成 ✅  共识分组数={cons['n_groups']}  整体稳定性={cons['overall_stability']:.3f}"
              f"  ->  {args.out}", flush=True)
        print("各组规模:", cons["group_sizes"], flush=True)
        low = sorted((v, c) for c, v in cons["per_column_stability"].items())[:8]
        if low:
            print("稳定性最低的列(建议人工复核):", flush=True)
            for v, c in low:
                print(f"   {v:.2f}  {c}", flush=True)
        return

    # ===================== 单次运行路径(老行为) ===================== #
    print(f"[4/5] 调用模型: {args.model}  (max_tokens={args.max_tokens})", flush=True)
    raw, stop_reason = call_claude(prompt, model=args.model, max_tokens=args.max_tokens)
    # 始终保留原始输出,便于排查
    raw_path = args.out + ".raw.txt"
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(raw)
    print(f"      stop_reason={stop_reason}  原始输出已存: {raw_path}", flush=True)
    if stop_reason == "max_tokens":
        print("      ⚠ 输出被 max_tokens 截断,JSON 可能不完整。请加大 --max-tokens "
              "或加上 --lean-output 缩减输出。", flush=True)
    try:
        result = extract_json(raw)
    except json.JSONDecodeError as e:
        print(f"      ✗ JSON 解析失败({e});原始输出见 {raw_path}", flush=True)
        raise

    print("[5/5] 校验约束 ...", flush=True)
    issues = validate(result, feature_cols)
    if issues:
        print("      ⚠ 校验告警:", flush=True)
        for it in issues:
            print("        -", it, flush=True)
    else:
        print("      ✓ 全部约束通过", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    gn = result.get("matrix", {}).get("group_names", [])
    print(f"\n完成 ✅  分组数={len(gn)}  ->  {args.out}", flush=True)
    if gn:
        print("组名:", ", ".join(gn), flush=True)


if __name__ == "__main__":
    main()
