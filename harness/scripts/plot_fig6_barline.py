"""Render Fig. 6 (d_m + lambda sensitivity) in the style of
mofo_eval/plot_sensitivity_3ds_barline.py: 3-dataset x 2-axis grid, dual Y axis
(left bars = AUC, right line = ACC), metallic-gradient bars, gold star on the
best AUC, Times serif, large fonts, in-axes legend, dataset names rotated on
the left margin.

Data source: cocotab_harness/_paper/_fig6_results/fig6_{dm,lam}*_<ds>.json
Output:      cocotab/pic/mofo_fig_sensitivity_3ds_barline.pdf
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.ticker as mticker

FIG_DIR = "/mnt/aifordata2026-p/common/aifordata/340109/tfm-finetune-micotab/cocotab_harness/_paper/_fig6_results"
OUT_PDF = "/mnt/aifordata2026-p/common/aifordata/340109/cocotab/pic/mofo_fig_sensitivity_3ds_barline.pdf"

DATASETS = ["changqi", "yiliao", "chongwu"]
DS_NAME = {"changqi": "Long-Term", "yiliao": "Hospitalization", "chongwu": "Pet-Health"}
AXIS_ORDER = ["dm", "lam"]
AXIS_TITLES = {"dm": r"embedding dim $d_{\mathrm{m}}$", "lam": r"loss weight $\lambda$"}
DM_VALS = [8, 16, 32, 64]
LAM_VALS = [0.0, 0.003, 0.01, 0.03]

LINE_COLOR = '#D62728'
STAR_FACE = '#FFD700'
STAR_EDGE = '#8B0000'
DS_CMAP = {"changqi": "Blues", "yiliao": "Greens", "chongwu": "Oranges"}
DS_LINE = {"changqi": "#08519C", "yiliao": "#006D2C", "chongwu": "#B30000"}


def _mix(c1, c2, t):
    import matplotlib.colors as mc
    a = mc.to_rgba(c1); b = mc.to_rgba(c2)
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(4))


def _interp(c1, c2, t):
    return _mix(c1, c2, t)


def scan():
    """Return {(ds, axis): {value: {auc, acc}}}."""
    results = {}
    for ds in DATASETS:
        # d_m cells
        for dm in DM_VALS:
            f = os.path.join(FIG_DIR, f"fig6_dm{dm}_{ds}.json")
            if os.path.exists(f):
                j = json.load(open(f))
                if j.get("status") == "OK":
                    results.setdefault((ds, "dm"), {})[dm] = {"auc": j["auc"], "acc": j["acc"]}
        # lambda cells
        for lam in LAM_VALS:
            f = os.path.join(FIG_DIR, f"fig6_lam{lam}_{ds}.json")
            if os.path.exists(f):
                j = json.load(open(f))
                if j.get("status") == "OK":
                    results.setdefault((ds, "lam"), {})[lam] = {"auc": j["auc"], "acc": j["acc"]}
    return results


def tight_lim(vmin, vmax, pad_ratio=0.55):
    rng = vmax - vmin
    if rng < 1e-4:
        rng = max(0.003, 0.04 * abs(vmax))
    pad = pad_ratio * rng
    return vmin - pad, vmax + pad


def fixed_ticks(lo, hi, n=4):
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


class AUCAutoFormatter(mticker.ScalarFormatter):
    """AUC values ~0.55; keep 3-4 decimals without scientific offset."""
    def __call__(self, x, pos=None):
        return f"{x:.3f}"


def main():
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Liberation Serif', 'Times New Roman', 'Times', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['font.size'] = 30
    plt.rcParams['axes.linewidth'] = 3.2
    plt.rcParams['xtick.major.width'] = 3.2
    plt.rcParams['ytick.major.width'] = 3.2
    plt.rcParams['xtick.major.size'] = 11
    plt.rcParams['ytick.major.size'] = 11
    plt.rcParams['lines.linewidth'] = 4.5

    results = scan()
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)

    n_ds = len(DATASETS); n_ax = len(AXIS_ORDER)
    fig, axes = plt.subplots(n_ds, n_ax, figsize=(17, 21))

    for ri, ds in enumerate(DATASETS):
        for ci, axis in enumerate(AXIS_ORDER):
            ax1 = axes[ri, ci]
            vals = results.get((ds, axis))
            if not vals:
                ax1.set_visible(False)
                continue
            xs = sorted(vals.keys())
            auc = [vals[x]["auc"] for x in xs]
            acc = [vals[x]["acc"] for x in xs]
            n = len(xs)
            x_pos = list(range(n))

            cmap = getattr(plt.cm, DS_CMAP.get(ds, "Blues"))
            colors = [cmap(0.20 + 0.70 * (i / max(n - 1, 1))) for i in range(n)]

            bars = ax1.bar(x_pos, auc, color=colors, edgecolor='black',
                           linewidth=6, width=0.8, zorder=3)

            a_lo, a_hi = tight_lim(min(auc), max(auc))
            ax1.set_ylim(a_lo, a_hi)
            ax1.set_xlim(-0.6, n - 0.4)

            # metallic gradient overlay on each bar (light top -> dark bottom)
            for i in range(n):
                base = colors[i]
                light = _mix(base, (1, 1, 1, 1), 0.55)
                dark = _mix(base, (0, 0, 0, 1), 0.25)
                grad = np.linspace(0, 1, 256).reshape(-1, 1)
                rgba = np.zeros((256, 1, 4))
                for k in range(256):
                    rgba[k, 0, :] = _interp(light, dark, grad[k, 0])
                ax1.imshow(rgba, extent=(x_pos[i] - 0.38, x_pos[i] + 0.38, a_lo, auc[i]),
                           aspect='auto', origin='upper', interpolation='bilinear',
                           zorder=3.5, alpha=0.9)

            ax1.set_ylabel('AUC', fontsize=32, fontweight='bold', labelpad=15)
            ax1.set_yticks(fixed_ticks(a_lo, a_hi, n=4))
            ax1.yaxis.set_major_formatter(AUCAutoFormatter())
            ax1.tick_params(axis='y', labelsize=28, pad=4)
            for tl in ax1.get_yticklabels():
                tl.set_rotation(90); tl.set_verticalalignment('center')
            ax1.grid(True, axis='y', linestyle='--', alpha=0.4, zorder=0)

            # right axis: ACC line
            ax2 = ax1.twinx()
            line_c = DS_LINE.get(ds, LINE_COLOR)
            ax2.plot(x_pos, acc, color=line_c, marker='o', markersize=15,
                     linewidth=4.5, markerfacecolor=line_c,
                     markeredgecolor='white', markeredgewidth=2.5, alpha=0.95, zorder=4)
            c_lo, c_hi = tight_lim(min(acc), max(acc))
            ax2.set_ylim(c_lo, c_hi)
            ax2.set_yticks(fixed_ticks(c_lo, c_hi, n=4))
            ax2.yaxis.set_major_formatter(AUCAutoFormatter())
            ax2.set_ylabel('ACC', fontsize=32, fontweight='bold', rotation=90, labelpad=22)
            ax2.tick_params(axis='y', labelsize=28, pad=4)
            for tl in ax2.get_yticklabels():
                tl.set_rotation(90); tl.set_verticalalignment('center')

            for sp in ['top', 'bottom', 'left', 'right']:
                ax1.spines[sp].set_visible(True)
                ax1.spines[sp].set_linewidth(3.2)
                ax2.spines[sp].set_visible(False)
            ax2.spines['right'].set_visible(True)
            ax2.spines['right'].set_linewidth(3.2)

            # gold star on the best (max) AUC bar
            bi = max(range(n), key=lambda i: auc[i])
            star_y = auc[bi] + (a_hi - a_lo) * 0.04
            ax1.plot(x_pos[bi], star_y, marker='*', markersize=32,
                     markerfacecolor=STAR_FACE, markeredgecolor=STAR_EDGE,
                     markeredgewidth=2.6, clip_on=False, zorder=10)

            ax1.set_xticks(x_pos)
            x_labels = [str(x) for x in xs]
            ax1.set_xticklabels(x_labels, fontsize=34, rotation=0, ha='center')

            # in-axes legend
            _cmap = getattr(plt.cm, DS_CMAP.get(ds, "Blues"))
            auc_handle = mpatches.Patch(facecolor=_cmap(0.7), edgecolor='black', linewidth=3, label='AUC')
            acc_handle = mlines.Line2D([], [], color=DS_LINE.get(ds, LINE_COLOR), marker='o',
                                       markersize=13, linewidth=3.5, label='ACC')
            ax1.legend(handles=[auc_handle, acc_handle], loc='upper center', ncol=2,
                       frameon=True, fontsize=24, columnspacing=1.2, handletextpad=0.5,
                       edgecolor='black', facecolor='white', framealpha=0.9)

            if ri == 0:
                ax1.text(0.5, 1.30, AXIS_TITLES[axis], transform=ax1.transAxes,
                         ha='center', va='bottom', fontsize=36, fontweight='bold')

    plt.tight_layout()
    plt.subplots_adjust(left=0.14, right=0.88, wspace=0.52, hspace=0.40, top=0.86, bottom=0.08)

    for ri, ds in enumerate(DATASETS):
        ax_l = axes[ri, 0]
        if not ax_l.get_visible():
            continue
        bbox = ax_l.get_position()
        fig.text(0.035, 0.5 * (bbox.y0 + bbox.y1), DS_NAME.get(ds, ds),
                 ha='center', va='center', rotation=90,
                 fontsize=34, fontweight='bold')

    fig.savefig(OUT_PDF, bbox_inches='tight', dpi=300)
    fig.savefig(OUT_PDF.replace('.pdf', '.png'), bbox_inches='tight', dpi=110)
    print(f"Wrote {OUT_PDF}")
    plt.close(fig)


if __name__ == '__main__':
    main()
