"""Flow of Algorithm 1 on a real 2x2 game: every box, bound and value in the figure comes from a logged run of lossy.Two.solve."""
from style import *; from flow import Flow; from lossy import Two, ce, nash; import numpy as np
U = [np.array([[0., 4], [1, 2]]), np.array([[0., 2], [5, 3]])]; q = (.3, .3); EPS = 1e-3; log = []
class Logged(Two):
    def relax(s, lo, hi): x, v = super().relax(lo, hi); log.append(('box', lo.copy(), hi.copy(), v)); return x, v
    def primal(s, d): r = super().primal(d); log.append(('lp', d.copy(), None, r[0])); return r
v, ub, mu, d_, n = Logged(U, q, 'min').solve(gap=EPS, maxn=200); assert ub - v <= EPS + 1e-9
eb = lambda lo, hi: tuple(np.clip([max(lo[0], 1 - hi[1]), min(hi[0], 1 - lo[1]), max(lo[2], 1 - hi[3]), min(hi[2], 1 - lo[3])], 0, 1))
inc = max(r[3] for r in log[:4]); leaf = [(log[4][3], eb(*log[4][1:3]))]; B, I, D = [leaf[0][0]], [inc], []; k = 5
ins = lambda c, p: all((c[j] >= p[j] - 1e-9) if j % 2 == 0 else (c[j] <= p[j] + 1e-9) for j in range(4))
while k < len(log):
    inc = max(inc, log[k][3]); D.append((log[k][1][0], log[k][1][2], log[k][3])); k += 1; ch = []
    while k < len(log) and log[k][0] == 'box': ch.append((log[k][3], eb(*log[k][1:3]))); k += 1
    par = max((l for l in leaf if all(ins(c[1], l[1]) for c in ch)), key=lambda l: l[0]); leaf.remove(par); leaf += ch; B.append(max(max(l[0] for l in leaf), inc)); I.append(inc)
val = min(float(ce(U, 'min')[1]), 9); ne = max(min((np.outer(x, y) * u).sum() for u in U) for x, y in nash(U)); print('value', v, 'bound', ub, 'nodes', n, 'CE', val, 'best Nash', ne, 'd', d_, 'boxes', len(leaf)); print(np.round(B, 3), np.round(I, 3))
BL, OR, AQ = C['blue'], C['orange'], C['aqua']; d = Flow(FULL, 2.06); f = d.f; V = 2.06
# game and conditions
d.head(0, 1.6, 'a', 'Unknown: $\\mathbf{\\mu}$, $\\mathbf{d_1}$, $\\mathbf{d_2}$')
for i in range(2):
    d.text(.11, 1.44 - .27 * i, f'$r_{i + 1}$', 6.6); d.text(.41 + .42 * i, 1.67, f'$c_{i + 1}$', 6.6)
    for j in range(2): d.box(.2 + .42 * j, 1.305 - .27 * i, .42, .27, ec=EDGE, lw=.55); d.text(.41 + .42 * j, 1.44 - .27 * i, f'{U[0][i, j]:g}, {U[1][i, j]:g}', 6.6)
d.text(1.1, 1.305, f'both lose\n{q[0]:.0%} of the\nmessages', 6, SEC, 'left')
d.area(0, .04, 1.6, .82, PALE); d.text(.05, .75, '(O) $a_i$ is a best reply', 6.3, ha='left'); d.text(.05, .59, '(D) $d_i$ is a best reply', 6.3, ha='left'); d.text(.05, .27, 'both contain products of the\ndefaults with $\\mu$ and with\neach other', 6, SEC, 'left')
# loop
x, w, h = 2.0, 1.42, .38; y = [1.4, .84, .28]; d.head(1.78, 1.86, 'b', 'Search over boxes of defaults')
for yy, ec, fc, ic, t in ((y[0], OR, TINT['orange'], 'calculator', 'box: relax products,\nlinear program'), (y[1], BL, TINT['blue'], 'calculator', 'fix $d=\\hat d$: linear\nprogram in $\\mu$'), (y[2], EDGE, PALE, 'scissors', 'split the box with\nthe largest bound')): d.box(x, yy, w, h, fc=fc, ec=ec, lw=.8); d.icon(ic, x + .15, yy + h / 2, .19); d.text(x + .3, yy + h / 2, t, 6.1, ha='left')
d.line((x + .5, y[0]), (x + .5, y[1] + h)); d.text(x + .56, (y[0] + y[1] + h) / 2, 'its defaults $\\hat d$', 6, ha='left'); d.line((x + .5, y[1]), (x + .5, y[2] + h)); d.text(x + .56, (y[1] + y[2] + h) / 2, 'gap $>\\varepsilon$ (else stop)', 6, ha='left')
d.line((x, y[2] + h / 2), (x - .16, y[2] + h / 2), (x - .16, y[0] + h / 2), (x, y[0] + h / 2))
# bounds of the run
d.head(3.86, 1.36, 'c', 'Certified optimum'); a = f.add_axes([4.16 / FULL, .36 / V, 1.02 / FULL, 1.36 / V]); t = np.arange(len(B)); a.fill_between(t, I, B, step='post', color=TINT['orange'], lw=0); a.step(t, B, where='post', color=OR, lw=1.3); a.step(t, I, where='post', color=BL, lw=1.3); a.plot(t[-1], I[-1], '*', ms=8, color=AQ, clip_on=False, zorder=6, **DOT); a.set_xlim(0, n + .5); a.set_ylim(2.5, 3.04); a.set_yticks([2.6, 2.8, 3.0]); a.set_xticks([0, 10, 20]); a.set_xlabel('boxes split', fontsize=6.4, labelpad=1)
d.line((x + w, y[0] + h / 2), (3.80, y[0] + h / 2), c=OR, lw=1.1); d.line((x + w, y[1] + h / 2), (3.6, y[1] + h / 2), (3.6, .66), (3.80, .66), c=BL, lw=1.1)
a.text(6.2, 2.84, 'largest upper\nbound', fontsize=6, linespacing=1.1, color=DARK['orange']); a.text(1, 2.585, 'best equilibrium\nfound', fontsize=6, linespacing=1.1, va='center', color=DARK['blue'])
# boxes
d.head(5.42, 1.58, 'd', 'Final boxes'); b = f.add_axes([5.66 / FULL, .36 / V, 1.3 / FULL, 1.36 / V]); leaf0 = [l for l in leaf if np.isfinite(l[0])]; lo, hi = min(l[0] for l in leaf0), max(l[0] for l in leaf0); print(len(leaf0), sorted(round(l[0], 3) for l in leaf0)); cm = mpl.colors.LinearSegmentedColormap.from_list('b', ['#f4f7fb', '#c7dcf0', '#9dbde0'])
for u, (p, r, s, e) in leaf: b.add_patch(plt.Rectangle((s, p), e - s, r - p, fc=cm((u - lo) / (hi - lo)) if np.isfinite(u) else 'white', ec=EDGE, lw=.45)); (e - s > .3 and r - p > .2) and b.text((s + e) / 2 + (.03 if s else -.02), (p + r) / 2 - (.12 if p == 0 else 0), f'at most\n{u:.2f}', ha='center', va='center', fontsize=6, linespacing=1.15)
b.plot([z[1] for z in D], [z[0] for z in D], 'o', ms=3.2, color=BL, clip_on=False, zorder=5, mec=EDGE, mew=.35); b.plot(d_[1][0], d_[0][0], '*', ms=9, color=AQ, clip_on=False, zorder=6, **DOT)
b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_xticks([0, 1]); b.set_yticks([0, 1]); b.set_xlabel('$d_2(c_1)$', fontsize=6.6, labelpad=-4); b.set_ylabel('$d_1(r_1)$', fontsize=6.6, labelpad=-3)
p = d.check(); print(*p, sep='\n'); save(f, 'fig3_flow'); assert not p
