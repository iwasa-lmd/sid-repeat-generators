import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
ROOT = Path(__file__).resolve().parents[1]
BLUE, AQUA, GRAY = ('#2a78d6', '#1baf7a', '#52514e')
ORANGE, PURPLE = ('#e07a1f', '#8e5ac8')
INK, MUTED, GRID = ('#0b0b0b', '#52514e', '#e6e5e1')
FIG_W_IN = 122 / 25.4
OFFSET = 0.5
DATASETS = {'Music4All-Onion': {'tag': 'music4all', 'tiger': ('out/tiger/music4all/seed42', (-16, 9, 'right')), 'baselines': {'SASRec': ('out/sasrec/music4all/seed42', (-6, -34, 'right')), 'FDSA': ('out/fdsa/music4all/seed42', (-40, 18, 'right')), 'HSTU': ('out/hstu/music4all/seed42', (-54, -1, 'right')), 'RPG': ('out/rpg/music4all/seed42', (-42, -20, 'right')), 'BERT4Rec': ('out/bert4rec/music4all/seed42', (-30, -26, 'right'))}}, 'Yambda': {'tag': 'yambda', 'tiger': ('out/tiger/yambda/seed42', (-14, 11, 'right')), 'baselines': {'SASRec': ('out/sasrec/yambda/seed42', (44, 4, 'left')), 'FDSA': ('out/fdsa/yambda/seed42', (40, 22, 'left')), 'HSTU': ('out/hstu/yambda/seed42', (48, -14, 'left')), 'BERT4Rec': ('out/bert4rec/yambda/seed42', (2, -26, 'center')), 'RPG': ('out/rpg/yambda/seed42', (20, -18, 'left'))}}}

def load(rel):
    with open(ROOT / rel) as f:
        return json.load(f)

def rep_exp(m):
    return (m['Recall^Rep@10'], m['Recall^Exp@10'])
LAMBDA_FILES = ['results/ablation/tiger_ablation_results_rerun_e3e4e7.json', 'results/ablation/e7_lambda_sweep/tiger_ablation_results.json']
SAMPLING_FILE = 'results/ablation/tiger_ablation_results.json'

def load_tiger_curve(files, section, skip_prefixes=()):
    pts = []
    for f in files:
        try:
            d = load(f)[section]
        except (FileNotFoundError, KeyError):
            continue
        for k, v in d.items():
            if not isinstance(v, dict) or 'Recall^Rep@10' not in v:
                continue
            if any((str(k).startswith(pre) for pre in skip_prefixes)):
                continue
            pts.append(rep_exp(v))
    return pts

def pareto(pts):
    out, best_y = ([], -1.0)
    for x, y in sorted(pts, key=lambda p: -p[0]):
        if y > best_y:
            out.append((x, y))
            best_y = y
    return sorted(out)
fig, axes = plt.subplots(1, 2, figsize=(FIG_W_IN, 2.15))
fig.patch.set_facecolor('white')
LEADER = dict(arrowstyle='-', color=MUTED, lw=0.4, shrinkA=0, shrinkB=2)
for ax, (name, cfg) in zip(axes, DATASETS.items()):
    t07 = load(f"results/audit/t07/{cfg['tag']}_fusion_ablation.json")
    fusion = t07['grids']['test']['gated_calib/tiger']
    sel = t07['summary']['gated_calib/tiger']['config_selected_on_valid']
    star = next((r for r in fusion if r['M0'] == sel['M0'] and r['beta'] == sel['beta']))
    ax.set_facecolor('white')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.6)
    ax.grid(True, color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    pts = [rep_exp(r) for r in fusion]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=3, color=BLUE, alpha=0.25, edgecolors='none', zorder=2)
    pf = pareto(pts)
    ax.plot([p[0] for p in pf], [p[1] for p in pf], color=BLUE, linewidth=1.1, marker='o', markersize=2, zorder=5)
    ymax = max((p[1] for p in pts))
    if cfg['tag'] == 'music4all':
        for pts_o, color, marker in ((load_tiger_curve(LAMBDA_FILES, 'E7'), ORANGE, 's'), (load_tiger_curve([SAMPLING_FILE], 'E2', skip_prefixes=('beam',)), PURPLE, '^')):
            po = pareto(pts_o)
            ax.plot([p[0] for p in po], [p[1] for p in po], color=color, linewidth=0.9, marker=marker, markersize=2.2, zorder=4, alpha=0.9)
            ymax = max(ymax, max((p[1] for p in po)))
    ax.scatter([star['Recall^Rep@10']], [star['Recall^Exp@10']], s=48, marker='*', color=BLUE, edgecolors='white', linewidths=0.5, zorder=7)
    for label, (run, (dx, dy, ha)) in cfg['baselines'].items():
        bx, by = rep_exp(load(f'{run}/test_metrics_pisa.json'))
        ax.scatter([bx], [by], s=16, marker='o', color=AQUA, edgecolors='white', linewidths=0.4, zorder=6)
        ax.annotate(label, (bx, by), textcoords='offset points', xytext=(dx * OFFSET, dy * OFFSET), fontsize=6.5, color=INK, ha=ha, va='center', arrowprops=LEADER, zorder=8)
        ymax = max(ymax, by)
    run, (dx, dy, ha) = cfg['tiger']
    tx, ty = rep_exp(load(f'{run}/test_metrics_pisa.json'))
    ax.scatter([tx], [ty], s=32, marker='X', color=GRAY, edgecolors='white', linewidths=0.5, zorder=7)
    ax.annotate('TIGER', (tx, ty), textcoords='offset points', xytext=(dx * OFFSET, dy * OFFSET), fontsize=6.5, color=INK, ha=ha, va='center', arrowprops=LEADER, zorder=8)
    ax.set_title(name, fontsize=8, color=INK, pad=3, fontweight='bold')
    ax.set_xlabel('Recall$^{Rep}$@10', fontsize=7, color=MUTED, labelpad=1.5)
    ax.tick_params(colors=MUTED, labelsize=6, width=0.5, length=2, pad=1.5)
    ax.set_ylim(bottom=-0.04 * ymax, top=ymax * 1.15)
axes[0].set_ylabel('Recall$^{Exp}$@10', fontsize=7, color=MUTED, labelpad=1.5)
handles = [Line2D([0], [0], color=BLUE, lw=1.1, marker='o', ms=2, label='Role separation'), Line2D([0], [0], color=ORANGE, lw=0.9, marker='s', ms=2.2, label='Decoding penalty'), Line2D([0], [0], color=PURPLE, lw=0.9, marker='^', ms=2.2, label='Sampling'), Line2D([0], [0], color=BLUE, lw=0, marker='*', ms=6, label='Selected on valid.'), Line2D([0], [0], color=AQUA, lw=0, marker='o', ms=3.5, label='Non-generative'), Line2D([0], [0], color=GRAY, lw=0, marker='X', ms=4.5, label='TIGER')]
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
label_bottom = min((ax.xaxis.label.get_window_extent(renderer).y0 for ax in axes))
fig.legend(handles=handles, frameon=False, fontsize=6.0, loc='upper center', ncol=6, bbox_to_anchor=(0.5, label_bottom / fig.bbox.height - 0.025), borderaxespad=0.0, borderpad=0.1, handlelength=1.3, columnspacing=0.8, handletextpad=0.3)
out = ROOT / 'results/figs/repexp_frontier'
fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight', pad_inches=0.01)
fig.savefig(out.with_suffix('.png'), dpi=300, bbox_inches='tight', pad_inches=0.01)
shutil.copyfile(out.with_suffix('.pdf'), ROOT / 'paper/ECIR/figs/repexp_frontier.pdf')
print('saved', out.with_suffix('.pdf'))
