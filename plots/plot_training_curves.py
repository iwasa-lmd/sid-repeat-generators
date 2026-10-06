import re, shutil, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
ROOT = Path(__file__).resolve().parents[1]
BLUE, AQUA, GRAY, ORANGE, PURPLE = ('#2a78d6', '#1baf7a', '#52514e', '#e07a1f', '#8e5ac8')
INK, MUTED, GRID = ('#0b0b0b', '#52514e', '#e6e5e1')
PAT = re.compile('Epoch (\\d+) Valid:.*?Recall@10=([\\d.]+).*?Recall\\^Rep@10=([\\d.]+).*?Recall\\^Exp@10=([\\d.]+).*?RepRatio_pred=([\\d.]+), RepRatio_truth=([\\d.]+)')

def curve(files):
    d = {}
    for f in files:
        for line in open(f, errors='ignore'):
            m = PAT.search(line)
            if m:
                d[int(m[1])] = tuple((float(m[i]) for i in range(2, 7)))
    ep = sorted(d)
    last = max(ep)
    best = max(ep, key=lambda e: d[e][0])
    return ([((e + 1) / (last + 1), *d[e]) for e in ep], (best, last))

def logs(p):
    return sorted((ROOT / p).glob('*.log'))
RUNS = {'TIGER': (logs('out/tiger/music4all/seed42'), BLUE, '-'), 'LETTER': (logs('out/letter/music4all/seed42'), '#5aa0e8', '-.'), 'DIGER': (logs('out/diger/music4all/seed42'), '#2e9c9c', '-.'), 'FusID': (logs('out/fusid/music4all/seed42'), '#7ab648', '-.'), 'Parallel heads': (logs('out/tiger_nar/music4all/e2_fullscore')[:1], '#d94a4a', ':'), 'SASRec': (logs('out/sasrec/music4all/seed42'), ORANGE, '-'), 'BERT4Rec': (logs('out/bert4rec/music4all/seed42'), GRAY, '-'), 'FDSA': (logs('out/fdsa/music4all/seed42'), '#a8a69f', '--'), 'HSTU': (logs('out/hstu/music4all/seed42'), '#c9a227', '--'), 'RPG': (logs('out/rpg/music4all/seed42'), PURPLE, '--')}
ALL = '--all' in sys.argv
if not ALL:
    for k in ('FDSA', 'HSTU', 'Parallel heads'):
        RUNS.pop(k)
data = {k: curve(v[0]) for k, v in RUNS.items()}
for k, (c, b) in data.items():
    print(f'{k:16s} best epoch {b[0]:3d} last epoch {b[1]:3d} evals {len(c)}')
fig, ax = plt.subplots(1, 3, figsize=(122 / 25.4, 1.8))
for k, (c, b) in data.items():
    col, ls = (RUNS[k][1], RUNS[k][2])
    x = [p[0] for p in c]
    ax[0].plot(x, [p[2] for p in c], ls, lw=1, color=col, label=k)
    bi = [p[0] for p in c].index((b[0] + 1) / (b[1] + 1))
    ax[0].plot(x[bi], c[bi][2], 'o', ms=3, color=col, zorder=5)
    ax[1].plot(x[bi], max(c[bi][3], 0.0001), 'o', ms=3, color=col, zorder=5)
    ax[1].plot(x, [max(p[3], 0.0001) for p in c], ls, lw=1, color=col)
    ax[2].plot(x, [p[4] for p in c], ls, lw=1, color=col)
    ax[2].plot(x[bi], c[bi][4], 'o', ms=3, color=col, zorder=5)
ax[0].set_ylabel('Recall$^{\\mathrm{Rep}}$@10', fontsize=7)
ax[1].set_ylabel('Recall$^{\\mathrm{Exp}}$@10', fontsize=7)
ax[1].set_yscale('log')
ax[2].set_ylabel('RepRatio$_{\\mathrm{pred}}$', fontsize=7)
ax[2].axhline(0.6555, color=INK, lw=0.6, ls=':')
for a, t in zip(ax, ('(a)', '(b)', '(c)')):
    a.set_xlabel('training progress', fontsize=6.5)
    a.set_xlim(-0.02, 1.02)
    a.tick_params(labelsize=6.2, colors=MUTED)
    a.grid(color=GRID, lw=0.5)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    a.set_title(t, fontsize=7, loc='left', color=INK)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=5.6, frameon=False, loc='lower center', ncol=5 if ALL else 4, handlelength=1.6, columnspacing=1.0)
fig.tight_layout(pad=0.4, w_pad=0.5, rect=(0, 0.22, 1, 1))
name = 'training_curves_all' if ALL else 'training_curves'
for ext in ('pdf', 'png'):
    fig.savefig(ROOT / f'results/figs/{name}.{ext}', dpi=220)
if not ALL:
    shutil.copy(ROOT / 'results/figs/training_curves.pdf', ROOT / 'paper/ECIR/figs/training_curves.pdf')
