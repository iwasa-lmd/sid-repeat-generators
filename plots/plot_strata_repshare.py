import json, shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = ('#0b0b0b', '#52514e', '#e6e5e1')
STYLE = {'TIGER': ('#2a78d6', '-', 'o'), 'LETTER': ('#5aa0e8', '-', 's'), 'DIGER': ('#2e9c9c', '-', '^'), 'FusID': ('#7ab648', '-', 'D'), 'SASRec': ('#e07a1f', '--', 'o'), 'BERT4Rec': ('#52514e', '--', 's'), 'RPG': ('#8e5ac8', '--', 'v')}
fig, ax = plt.subplots(1, 2, figsize=(122 / 25.4, 1.55), sharey=True)
for a, (title, tag) in zip(ax, (('Music4All-Onion', 'music4all'), ('Yambda', 'yambda'))):
    Q = json.load(open(ROOT / 'results/audit/strata_seeds.json'))[tag]
    truth = [q['truth'] for q in Q]
    a.plot([0.3, 1.0], [0.3, 1.0], ':', color=INK, lw=0.8, zorder=1)
    for m, (c, ls, mk) in STYLE.items():
        if m not in Q[0]:
            continue
        y = [q[m]['mean'] for q in Q]
        sd = [q[m]['sd'] for q in Q]
        a.fill_between(truth, [u - v for u, v in zip(y, sd)], [u + v for u, v in zip(y, sd)], color=c, alpha=0.18, lw=0)
        a.plot(truth, y, ls, marker=mk, ms=2.8, lw=1.1, color=c, label=m)
    a.set_title(title, fontsize=7, loc='left', color=INK)
    a.set_xlabel('ground-truth repeat rate of the stratum', fontsize=6.5)
    a.set_xlim(0.33, 0.9)
    a.set_ylim(0.25, 1.03)
    a.tick_params(labelsize=6.3, colors=MUTED)
    a.grid(color=GRID, lw=0.5)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
ax[0].set_ylabel('RepRatio$_{\\mathrm{pred}}$', fontsize=7)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=5.6, frameon=False, loc='lower center', ncol=7, handlelength=1.6, columnspacing=1.0)
fig.tight_layout(pad=0.4, rect=(0, 0.13, 1, 1))
for ext in ('pdf', 'png'):
    fig.savefig(ROOT / f'results/figs/strata_repshare.{ext}', dpi=220, bbox_inches='tight', pad_inches=0.01)
shutil.copy(ROOT / 'results/figs/strata_repshare.pdf', ROOT / 'paper/ECIR/figs/strata_repshare.pdf')
