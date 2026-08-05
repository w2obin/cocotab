"""Generate LaTeX table-row bodies for cocotab.tex Tables 2/3/4/6 from the
authoritative + rerun-collected JSONs.

Column order (Tables 2 & 3), 16 numeric cells per row:
  TabICLv2: ZS.AUC ZS.ACC | Naive.AUC Naive.ACC | PEFT.AUC PEFT.ACC | CCT.AUC CCT.ACC
  TabPNv3 : same 8
Underline = max AUC within a backbone half; Bold = max AUC across all 8 of a row.
ACC underline/bold mirrors the AUC decision (kept simple: only AUC is marked).
"""
import json
P = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper"
T2 = json.load(open(f"{P}/tab2_authoritative.json"))
T3 = json.load(open(f"{P}/tab3_authoritative.json"))
C = json.load(open(f"{P}/_rerun/rerun_collected.json"))
BBS = ["tabicl_v2", "tabpfn_v3"]
MS = ["Zero-Shot", "Naive FT", "PEFT", "CoCoTab"]


def auc(v):
    if v is None: return None
    if isinstance(v, dict): v = v.get("auc")
    return round(v, 4) if v is not None else None

def acc(v):
    if v is None or not isinstance(v, dict): return None
    a = v.get("acc")
    return round(a, 4) if a is not None else None

def maxset(vals):
    v = [x for x in vals if x is not None]
    if not v: return set()
    mx = max(v); return {i for i, x in enumerate(vals) if x is not None and abs(x-mx) < 5e-5}

def cell(a, c, underline=False, bold=False, acc_dash=False):
    def w(x):
        if x is None:
            return "--" if acc_dash else "--"
        s = f"{x:.4f}"
        if bold: return r"\textbf{" + s + "}"
        if underline: return r"\underline{" + s + "}"
        return s
    # if acc_dash, force ACC = '--' (insurance rows)
    if a is None and not acc_dash:
        pass
    return w(a)

def build_row(half_blocks, acc_provider, acc_dash=False):
    """half_blocks: list (per backbone) of list of 4 auc (ZS/Naive/PEFT/CCT).
       acc_provider: (bb, method_idx) -> acc value or None.
       Returns 16 formatted cells joined by ' & '."""
    flat_aucs = [a for blk in half_blocks for a in blk]
    bo = maxset(flat_aucs)
    cells = []
    idx = 0
    for bb_i, blk in enumerate(half_blocks):
        bh = maxset(blk)
        for m_i, a in enumerate(blk):
            underline = (m_i in bh)
            bold = (idx in bo)
            a_s = cell(a, None, underline=underline, bold=bold)
            if acc_dash:
                c_s = "--"
            else:
                cv = acc_provider(bb_i, m_i)
                c_s = cell(cv, None)
            cells.append(a_s); cells.append(c_s)
            idx += 1
    return " & ".join(cells)


def open_4(label, first_extra=""):
    """multirow opener for a 4/5-row group."""
    return f"\\multirow{{4}}{{*}}{{{label}}}"


# ---------------- TABLE 2 ----------------
print("=" * 80)
print("TABLE 2 (binary)")
print("=" * 80)
BINS = ["<1K", "1K-10K", "10K-100K", "100K-1000K", "Overall"]
BIN_TEX = {"<1K": "{<}1K", "1K-10K": "1K--10K", "10K-100K": "10K--100K",
           "100K-1000K": "100K--1000K", "Overall": "Overall"}
for fam, label in [("talent", "TALENT"), ("tabarena", "TabArena")]:
    print(f"\\multirow{{5}}{{*}}{{{label}}}", end="")
    for b in BINS:
        d = T2.get(fam, {}).get(b, {})
        blk = [[auc(d.get(f"{bb}|{m}")) for m in MS] for bb in BBS]
        ap = lambda i, j: acc(d.get(f"{BBS[i]}|{MS[j]}"))
        row = build_row(blk, ap)
        print(f" & {BIN_TEX[b]} & {row} \\\\")
    print("\\midrule")
# insurance
# AUCs: ZS/Naive/CoCoTab from archive balanced-10k; PEFT from harness 50k-subset rerun.
# ACCs: ZS/Naive/CoCoTab from archive full-test; PEFT from harness (mixed protocol, see FILL_CONTEXT).
INS = [("Long-Term", {"Zero-Shot": 0.5913, "Naive FT": 0.5951, "PEFT": 0.4997, "CoCoTab": 0.5967},
                     {"Zero-Shot": 0.6965, "Naive FT": 0.6968, "PEFT": 0.5015, "CoCoTab": 0.7046}),
       ("Pet Health", {"Zero-Shot": 0.5747, "Naive FT": 0.6239, "PEFT": 0.5610, "CoCoTab": 0.6192},
                      {"Zero-Shot": 0.5363, "Naive FT": 0.5150, "PEFT": 0.5479, "CoCoTab": 0.5076}),
       ("Hospitalization", {"Zero-Shot": 0.4857, "Naive FT": 0.6021, "PEFT": 0.4449, "CoCoTab": 0.5994},
                           {"Zero-Shot": 0.8386, "Naive FT": 0.5864, "PEFT": 0.9602, "CoCoTab": 0.6117})]
print("\\multirow{3}{*}{Insurance}", end="")
for i, (biz, aucs_by, accs_by) in enumerate(INS):
    aucs_icl = [aucs_by.get(mm) for mm in MS]
    blk = [aucs_icl, [None] * 4]  # tabpfn_v3 all None (-- best calc excludes them)
    ap = lambda bb_i, m_i: accs_by.get(MS[m_i]) if bb_i == 0 else None  # TabICLv2 acc only
    row = build_row(blk, ap, acc_dash=False)
    print(f" & {biz} & {row} \\\\")


# ---------------- TABLE 3 ----------------
print("\n" + "=" * 80)
print("TABLE 3 (multiclass)")
print("=" * 80)
for fam, label, bins in [("talent", "TALENT", BINS), ("tabarena", "TabArena", ["<1K", "1K-10K", "10K-100K", "Overall"])]:
    if label == "TALENT":
        print("\\multirow{5}{*}{TALENT}", end="")
    else:
        print("\\multirow{4}{*}{TabArena}", end="")
    for b in bins:
        d = T3.get(fam, {}).get(b, {})
        blk = [[auc(d.get(f"{bb}|{m}")) for m in MS] for bb in BBS]
        ap = lambda i, j: acc(d.get(f"{BBS[i]}|{MS[j]}"))
        row = build_row(blk, ap)
        print(f" & {BIN_TEX[b]} & {row} \\\\")
    if label == "TALENT":
        print("\\midrule")


# ---------------- TABLE 4 ----------------
print("\n" + "=" * 80)
print("TABLE 4 (robustness, AUC only: Random{ZS,Naive,CCT} | Balanced{ZS,Naive,CCT})")
print("=" * 80)
T4 = C["tab4_robustness"]
T4AUTH = json.load(open(f"{P}/tab4_authoritative.json"))  # for ZS/Naive columns
def t4val(ds_label, strat, ctx, method):
    # CCT from rerun collection; ZS/Naive from tab4_authoritative keyed differently
    if method == "CoCoTab":
        block = T4[ds_label][strat].get(str(ctx), {})
        return block.get("auc") if isinstance(block, dict) else None
    else:
        # tab4_authoritative keys: "Hospi|ctx2000|random|Zero-Shot"
        biz = "Hospi" if ds_label == "hospi" else "Long-Term"
        k = f"{biz}|ctx{ctx}|{strat}|{method}"
        r = T4AUTH.get(k, {})
        return r.get("auc") if isinstance(r, dict) else None

for ds_label, tex_ds in [("long_term", "Long."), ("hospi", "Hospi.")]:
    print(f"\\multirow{{3}}{{*}}{{{tex_ds}}}", end="")
    T4MS = ["Zero-Shot", "Naive FT", "CoCoTab"]  # tab4 has no PEFT column
    for ctx in [2000, 5000, 10000]:
        ctx_tex = "2K" if ctx == 2000 else "5K" if ctx == 5000 else "10K"
        vals = []
        for strat in ["random", "balanced"]:
            for m in T4MS:  # Zero-Shot, Naive FT, CoCoTab
                vals.append(t4val(ds_label, strat, ctx, m))
        # best across the row (6 AUCs) for bold; underline per half (random vs balanced)
        flat = vals
        bo = maxset(flat)
        bh_r = maxset(vals[:3]); bh_b = maxset(vals[3:])
        cells = []
        for i, a in enumerate(vals):
            bh = (i < 3 and i in bh_r) or (i >= 3 and i in bh_b)
            cells.append(cell(a, None, underline=bh, bold=(i in bo)))
        print(f" & {ctx_tex} & {' & '.join(cells)} \\\\")


# ---------------- TABLE 6 ----------------
print("\n" + "=" * 80)
print("TABLE 6 (efficiency Long-Term ctx2k)")
print("=" * 80)
import json as _j
T6A = json.load(open(f"{P}/tab6_authoritative.json"))
T6C = C["tab6_cocotab"]
rows = [
    ("Zero-Shot", T6A["tabicl_v2|Zero-Shot"]),
    ("Naive FT", T6A["tabicl_v2|Naive FT"]),
    ("PEFT", T6A["tabicl_v2|PEFT"]),
    ("CoCoTab", T6C),
]
for name, d in rows:
    tt = d.get("train_time_s"); te = d.get("test_time_s")
    np_ = d.get("n_trainable_params"); gpu = d.get("peak_gpu_gb"); a = d.get("auc")
    def fmt_t(v):
        if v is None: return "--"
        return f"{v:.0f}" if v >= 100 else f"{v:.1f}"
    def fmt_g(v): return "--" if v is None or v == 0 else f"{v:.1f}"
    def fmt_a(v): return "--" if v is None else f"{v:.4f}"
    def fmt_p(v): return "--" if v is None else f"{v:,}"
    print(f"{name} & {fmt_t(tt)} & {fmt_t(te)} & {fmt_p(np_)} & {fmt_g(gpu)} & {fmt_a(a)} \\\\")
