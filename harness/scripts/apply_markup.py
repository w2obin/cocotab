"""Apply scientific-paper best-markup to the ALREADY-FILLED cocotab.tex tables 2/3/4/6.
Reads current cell values (plain numbers, no markup), computes best sets, writes
                back with \\textbf (global best) / \\underline (backbone-half best) on AUC only.

Convention (cocotab.tex line 618 caption):
  - best in each backbone half (4 methods) → underline
  - best across both halves (8 methods) → bold  (bold supersedes underline)
  - AUC only (primary metric); ACC cells are left plain
  - '--' cells excluded from best calc
  - ties: all max values get the same mark

Tables handled:
  Table 2 (632-646): TALENT 5 + TabArena 5 + Insurance 3  (16 cells/row: 8 AUC + 8 ACC alt)
  Table 3 (716-727): TALENT 5 + TabArena 4 (no 100K-1000K for TabArena)
  Table 4 (756-762): Long/Hospi × {2K,5K,10K} × Random{ZS,Naive,CCT}+Balanced{...} (6 AUC/row)
  Table 6 (833-837): Zero-Shot/Naive/PEFT/CoCoTab (no markup — efficiency table; conventionally not best-marked)
"""
import re

TEX = "/mnt/aifordata2026-p/common/aifordata/340109/cocotab/cocotab.tex"
BAK = "/mnt/aifordata2026-p/common/aifordata/340109/cocotab/cocotab-bak.tex"


def cell_re():
    # a cell is a number like 0.5590 or '--', possibly already wrapped (skip if wrapped)
    return re.compile(r"(?<![A-Za-z{}])(-?0\.\d{4}|--)(?![\d])")


def parse_row_cells(line):
    """Return list of (start,end,raw) for each &-separated numeric/-- cell value,
    SKIPPING any already-wrapped (\\textbf{...}/\\underline{...}) values."""
    cells = []
    # split on ' & ' but track positions
    parts = []
    i = 0
    # find all cell tokens between ' & ' boundaries
    # A cell value is either -- or 0.xxxx, optionally wrapped
    for m in re.finditer(r"\\textbf\{(-?0\.\d{4})\}|\\underline\{(-?0\.\d{4})\}|(-?0\.\d{4})|--", line):
        val = m.group(1) or m.group(2) or m.group(3)
        is_wrapped = m.group(1) is not None or m.group(2) is not None
        if val is None:  # matched '--'
            val = "--"
        cells.append((m.start(), m.end(), val, is_wrapped))
    return cells


def best_idx(vals):
    """indices of max among non-None/non-'--'; {} if all '--'."""
    valid = [(i, v) for i, v in enumerate(vals) if v not in (None, "--")]
    if not valid:
        return set()
    mx = max(float(v) for _, v in valid)
    return {i for i, v in valid if abs(float(v) - mx) < 5e-5}


def mark_value(val, underline, bold):
    if val == "--":
        return "--"
    s = val
    if bold:
        return r"\textbf{" + s + "}"
    if underline:
        return r"\underline{" + s + "}"
    return s


def apply_marks_to_line(line, n_aucs_cells, halves_config):
    """For a row with `n_aucs_cells` numeric cells (AUCs interleaved with ACCs),
    compute best among halves and global, and wrap the AUC values in place.
    `halves_config`: list of (start_idx, count) for each backbone half's AUC positions
                     within the AUC list. For table2 (8 AUC): half1=indices0-3 (TabICLv2),
                     half2=4-7 (TabPNv3).
    Strategy: collect all numeric cells, separate into AUC positions (even offsets
    within each method block). This is table-specific; we handle table2/3 (interleaved
    AUC,ACC × 8 methods) and table4 (6 AUCs only).
    """
    cells = parse_row_cells(line)
    if not cells:
        return line
    vals = [c[2] for c in cells]  # raw string values
    n = len(cells)
    # Determine which cells are AUCs: for table2/3 it's 16 cells where AUC at even
    # offsets (0,2,4,...) and ACC at odd. For table4 it's 6 cells all AUC.
    # Heuristic: if n==16 → AUCs at even indices; if n==6 → all AUC; else skip.
    if n == 16:
        auc_positions = list(range(0, 16, 2))  # 8 AUCs
        halves = [(0, 4), (4, 8)]  # TabICLv2 0-3, TabPNv3 4-7 (in AUC-index space)
    elif n == 6:
        auc_positions = list(range(6))
        halves = [(0, 3), (3, 6)]  # Random ZS/Naive/CCT, Balanced ZS/Naive/CCT
    else:
        return line  # skip (insurance? no, insurance is 16 too)
    auc_vals = [vals[i] for i in auc_positions]  # 8 (or 6) AUC string values
    global_best = best_idx(auc_vals)
    # rebuild line, replacing AUC cells with marked versions (right-to-left to preserve indices)
    out = line
    for k in range(len(auc_positions) - 1, -1, -1):
        cell_idx = auc_positions[k]
        s, e, rawval, wrapped = cells[cell_idx]
        if wrapped:
            continue  # already marked, leave
        half_idx = 0
        for hi, (hstart, hcount) in enumerate(halves):
            if hstart <= k < hstart + hcount:
                half_idx = hi
                break
        half_aucs = auc_vals[hstart:hstart + hcount] if False else None
        # compute half best properly
        half_aucs = [auc_vals[j] for j in range(halves[half_idx][0], halves[half_idx][0] + halves[half_idx][1])]
        hbest = best_idx(half_aucs)
        local_k = k - halves[half_idx][0]
        underline = local_k in hbest
        bold = k in global_best
        new = mark_value(rawval, underline, bold)
        if new != rawval:
            out = out[:s] + new + out[e:]
    return out


# table2/3 rows: 632-646 (tab2), 716-727 (tab3)
TABLE2_RANGE = (632, 646)
TABLE3_RANGE = (716, 727)
TABLE4_RANGE = (756, 762)

for path, label in [(TEX, "tex"), (BAK, "bak")]:
    lines = open(path).read().split("\n")
    changed = 0
    for rng in [TABLE2_RANGE, TABLE3_RANGE, TABLE4_RANGE]:
        for i in range(rng[0] - 1, rng[1]):  # 0-indexed
            orig = lines[i]
            new = apply_marks_to_line(orig, 16, None)
            if new != orig:
                lines[i] = new
                changed += 1
    if label == "tex":
        # DRY-RUN: print first 2 table2 rows marked instead of writing
        print(f"[DRY-RUN {label}] {changed} rows would change. Sample marked rows:")
        for i in [631, 632, 643]:  # table2 <1K, 1K-10K, insurance Long-Term
            print(f"  L{i+1}: {lines[i]}")
        continue  # skip writing tex this pass
    open(path, "w").write("\n".join(lines))
    print(f"{label}: {changed} rows marked (written)")

