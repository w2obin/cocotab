"""Independent best-markup cross-check for tables 2/3.

Convention (per cocotab.tex caption line 618):
  - For each row, within each backbone's 4-method half (TabICLv2 or TabPNv3),
    the max AUC among the 4 (ties count) is UNDERLINED.
  - Across both halves (8 methods), the max AUC (ties count) is BOLD.
  - ACC is NOT marked (AUC is the primary metric).
  - '--' cells (TabPNv3×insurance) excluded from best calc.

This script recomputes the underline/bold AUC positions independently from the
authoritative JSON and writes the marked-up data rows to stdout in the exact
16-cell format. It is the cross-check oracle: if generate_latex_tables.py and
this agree on every cell, the markup is correct.
"""
import json
P = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper"
T2 = json.load(open(f"{P}/tab2_authoritative.json"))
T3 = json.load(open(f"{P}/tab3_authoritative.json"))
BBS = ["tabicl_v2", "tabpfn_v3"]
MS = ["Zero-Shot", "Naive FT", "PEFT", "CoCoTab"]
RERUN = json.load(open(f"{P}/_rerun/rerun_collected.json"))
INS_AUC = RERUN["tab2_insurance_cocotab"]  # insurance CoCoTab archive values


def auc(v):
    if v is None: return None
    if isinstance(v, dict): v = v.get("auc")
    return round(v, 4) if v is not None else None

def acc(v):
    if v is None or not isinstance(v, dict): return None
    a = v.get("acc")
    return round(a, 4) if a is not None else None

def best_idx(vals):
    """indices of max among non-None; {} if all None."""
    valid = [(i, x) for i, x in enumerate(vals) if x is not None]
    if not valid: return set()
    mx = max(x for _, x in valid)
    return {i for i, x in valid if abs(x - mx) < 5e-5}

def mark(v, underline, bold):
    if v is None: return "--"
    s = f"{v:.4f}"
    if bold: return r"\textbf{" + s + "}"
    if underline: return r"\underline{" + s + "}"
    return s


def gen_talent_tabarena(T, fam, b):
    """One row from T[fam][b]. Returns 16 cells joined by ' & '."""
    d = T.get(fam, {}).get(b, {})
    # 8 aucs: bb(0/1) x method(0-3)
    aucs = [auc(d.get(f"{bb}|{m}")) for bb in BBS for m in MS]
    global_best = best_idx(aucs)
    cells = []
    for bb_i, bb in enumerate(BBS):
        half = aucs[bb_i*4:(bb_i+1)*4]
        hb = best_idx(half)
        for m_i, m in enumerate(MS):
            a = half[m_i]
            global_pos = bb_i*4 + m_i
            a_s = mark(a, underline=(m_i in hb), bold=(global_pos in global_best))
            cv = acc(d.get(f"{bb}|{m}"))
            c_s = mark(cv, False, False)  # ACC not marked
            cells.append(a_s)
            cells.append(c_s)
    return " & ".join(cells)


def gen_insurance(biz, vals_by_method):
    """Insurance row: TabICLv2 block has ZS/Naive/PEFT/CoCoTab aucs+accs;
    TabPNv3 block all '--'. vals_by_method: dict method->auc (PEFT may be None,
    CoCoTab from archive). Per the filled table2 insurance:
      ZS/Naive/CoCoTab from archive balanced_tabiclv2, PEFT from harness rerun."""
    # aucs for TabICLv2 half
    half = [vals_by_method.get(m) for m in MS]  # 4 values, PEFT may be None for some
    hb = best_idx(half)
    # global best: TabPNv3 all None → global = half's best (only non-None)
    global_best = best_idx(half)  # same as half since other half empty
    cells = []
    # also need acc for ZS/Naive/CoCoTab (archive) + PEFT (harness); tab6 says acc all '--'? NO —
    # the filled table2 insurance has acc for ZS/Naive/CoCoTab (0.6965 etc) + PEFT acc, NOT '--'.
    # (earlier decision: TabPNv3×insurance ACC = '--', but TabICLv2 ACC ARE reported)
    # But we need the actual acc values — pull from archive/harness
    ins_acc = {  # biz -> {method: acc}
        "Long-Term": {"Zero-Shot":0.6965,"Naive FT":0.6968,"PEFT":0.5015,"CoCoTab":0.7046},
        "Pet Health": {"Zero-Shot":0.5363,"Naive FT":0.5150,"PEFT":0.5479,"CoCoTab":0.5076},
        "Hospitalization": {"Zero-Shot":0.8386,"Naive FT":0.5864,"PEFT":0.9602,"CoCoTab":0.6117},
    }[biz]
    for m_i, m in enumerate(MS):
        a = half[m_i]
        a_s = mark(a, underline=(m_i in hb), bold=(m_i in global_best))
        c = ins_acc.get(m)
        c_s = mark(c, False, False)
        cells.append(a_s); cells.append(c_s)
    # TabPNv3: 8 cells all --
    for _ in range(4):
        cells.append("--"); cells.append("--")
    return " & ".join(cells)


# Table 2
print("TABLE 2 talent/tabarena:")
for fam, label in [("talent","TALENT"),("tabarena","TabArena")]:
    for i, b in enumerate(["<1K","1K-10K","10K--100K","100K--1000K","Overall"]):
        # map bin name (bin stored as "<1K" etc in T2, but Overall key)
        bk = b.replace("K--100K","100K").replace("1--10","1K-10K") if False else b
        # T2 uses keys "<1K","1K-10K","10K-100K","100K-1000K","Overall"
        row = gen_talent_tabarena(T2, fam, b if b!="10K--100K" else "10K-100K")
        print(f"  {label} {b}: {row}")

print("\nTABLE 2 insurance:")
ins_methods_auc = {
    "Long-Term": {"Zero-Shot":0.5913,"Naive FT":0.5951,"PEFT":0.4997,"CoCoTab":INS_AUC["Long-Term"]["auc"]},
    "Pet Health": {"Zero-Shot":0.5747,"Naive FT":0.6239,"PEFT":0.5610,"CoCoTab":INS_AUC["Pet-Health"]["auc"]},
    "Hospitalization": {"Zero-Shot":0.4857,"Naive FT":0.6021,"PEFT":0.4449,"CoCoTab":INS_AUC["Hospitalization"]["auc"]},
}
for biz in ["Long-Term","Pet Health","Hospitalization"]:
    print(f"  {biz}: {gen_insurance(biz, ins_methods_auc[biz])}")

# Table 3 (multiclass, same structure, no insurance)
print("\nTABLE 3:")
BINS3 = {"talent":["<1K","1K-10K","10K-100K","100K-1000K","Overall"],
         "tabarena":["<1K","1K-10K","10K-100K","Overall"]}
for fam, label in [("talent","TALENT"),("tabarena","TabArena")]:
    for b in BINS3[fam]:
        print(f"  {label} {b}: {gen_talent_tabarena(T3, fam, b)}")
