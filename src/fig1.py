"""Figure 1: the coin flip between two equilibria, the lossy channel, and the optimal value against the loss rate (results/curve_*.json)."""
from style import *; from flow import Flow
f = plt.figure(figsize=(FULL, 1.72)); W = 1.72; d = Flow(FULL, W, f)
A = [[1, 1, 0], [0, 2, 1], [1, 2, 2]]; B = [[0, 0, 1], [1, 1, 1], [2, 1, 0]]; x0, y0, w, h = .24, 1.22, .46, .36
for x, l, t in ((0, 'a', 'A fair coin flip'), (1.88, 'b', 'Lossy recommendations'), (4.62, 'c', 'Smooth decline or a jump at zero')): d.text(x, W - .08, l, 9, ha='left', weight='bold'); d.text(x + .15, W - .08, t, 7.2, ha='left')
for i in range(3):
    d.text(.11, y0 - h * i - h / 2, f'$r_{i + 1}$', 7.2); d.text(x0 + w * (i + .5), y0 + .1, f'$c_{i + 1}$', 7.2)
    for j in range(3):
        c = (i, j) in ((1, 1), (2, 0)); d.box(x0 + w * j, y0 - h * (i + 1), w, h, fc=TINT['aqua'] if c else 'white', ec=EDGE, lw=.55); d.text(x0 + w * (j + .5), y0 - h * (i + .5) + (.055 if c else 0), f'{A[i][j]}, {B[i][j]}', 7.2)
        if c: d.text(x0 + w * (j + .5), y0 - h * (i + .5) - .085, 'prob. ½', 5.6, DARK['aqua'])
X = 1.92; d.icon('radio-tower', X + .16, .78, .28); d.text(X + .17, .55, 'mediator\n$a\\sim\\mu$', 6.3, va='top')
for i, y, c in ((1, 1.12, 'blue'), (2, .42, 'orange')):
    d.line(*([(X + .36, .78)] if i == 1 else []), (X + .5, .78), (X + .5, y), (X + .66, y), tee=i == 2); d.icon('mail', X + .8, y, .21); d.text(X + .8, y + .175, f'$a_{i}$', 6.6)
    d.line((X + .94, y), (X + 1.07, y), (X + 1.07, y + .165), (X + 1.26, y + .165), c=C[c], lw=1.1); d.line((X + 1.07, y), (X + 1.07, y - .165), (X + 1.26, y - .165), c=C[c], lw=1.1, ls=(0, (3, 2)), tee=True)
    d.text(X + 1.31, y + .165, f'arrives: plays $a_{i}$', 6.3, ha='left'); d.icon('delete-sign', X + 1.36, y - .165, .1); d.text(X + 1.45, y - .165, f'lost (prob. $q_{i}$):\nplays $d_{i}$', 6.3, ha='left')
p = d.check(); print(*p, sep='\n'); assert not p
a = f.add_axes([4.95 / FULL, .32 / W, 2.02 / FULL, 1.2 / W]); T = dict(small=('game in (a), worse-off player', 'aqua', 'D', (1.05, .53), 'right'), chicken=('chicken, total payoff', 'blue', 'o', (1.05, 1.05), 'right'), cycle=('six-cycle, total payoff', 'violet', 's', (6e-2, .82), 'right'), twins=('six-cycle with twins', 'orange', '^', (1.05, .12), 'right')); px = lambda q: 3e-5 if q == 0 else q
for k, (n, c, m, xy, ha) in T.items():
    v = json.load(open(os.path.join(R, f'curve_{k}.json'))); q = np.array([px(x[0]) for x in v]); v = np.array([x[1] for x in v]); v = v / v[0]; a.plot(q[1:], v[1:], '-', color=C[c], lw=1.2); a.plot(q[::2], v[::2], m, color=C[c], ms=3.9 if m != 'D' else 3.2, clip_on=False, zorder=4 if k != 'twins' else 5, **DOT); a.text(*xy, n, fontsize=6.2, color=DARK[c], ha=ha, va='bottom')
a.set_xscale('log'); a.set_xlim(2.2e-5, 1.1); a.set_xticks([3e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], ['0', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '1']); a.minorticks_off(); a.set_ylim(0, 1.17); a.set_yticks([0, .5, 1], ['0', '0.5', '1']); a.set_xlabel('loss probability $q_1=q_2$', labelpad=1); a.set_ylabel('optimum relative to no loss', labelpad=1)
save(f, 'fig1_example')
