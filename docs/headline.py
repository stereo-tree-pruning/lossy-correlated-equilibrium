"""Share of the gain from correlation that is kept when messages get lost (Table 1, worse-off player). usage: python docs/headline.py"""
import os, re, json, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TH = dict(light=dict(bg='#ffffff', ink='#191919', sec='#666666', grid='#e7e7e7', blue='#3965bb', orange='#e0813c', aqua='#2fa08c'), dark=dict(bg='#0d1117', ink='#efefef', sec='#9c9c9c', grid='#303030', blue='#5b86dc', orange='#d9793a', aqua='#2fa08c'))
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'], 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True})
def num(s): return float(re.sub(r'\\$|\\^.*|\\\\%|,', '', s.replace('$-$', '-')).strip())
def table(name): return [[c.strip() for c in l.split('&')] for l in open(os.path.join(H, 'tables', name + '.tex'), encoding='utf8').read().replace('\\midrule', '').replace('\\\\', '\n').split('\n') if '&' in l]
def axes(a, t, axis='x'):
    a.tick_params(length=0, colors=t['sec']); a.grid(axis=axis, color=t['grid'], lw=.8); a.spines['bottom'].set_color(t['grid']); a.set_facecolor('none')
def legend(f, t, items, x, y):
    f.legend(handles=[plt.Line2D([], [], marker=m, color=t[c] if m == 'none' else 'none', lw=2, ls=ls, markerfacecolor=t[c], markeredgecolor='none', markersize=9, label=l) for l, c, m, ls in items], loc='upper left', bbox_to_anchor=(x, y), ncol=len(items), frameon=False, labelcolor=t['ink'], handletextpad=.4, columnspacing=1.8, borderaxespad=0, borderpad=0, handlelength=1.4)
def title(f, t, s, sub): f.text(.012, .985, s, ha='left', va='top', fontsize=14.5, fontweight='bold', color=t['ink']); f.text(.012, .9, sub, ha='left', va='top', fontsize=11, color=t['sec'])
def dot(a, t, x, y, c, s=95): a.scatter(x, y, s=s, color=t[c], edgecolor=t['bg'], lw=1.6, zorder=4, clip_on=False)
B = table('methods'); Q = [num(c) for c in next(r for r in B if r[0].startswith('method'))[1:7]]; g = lambda s: [num(c) for c in next(r for r in B if s in r[0])[1:7]]; L = [('optimal q-LCE', g('optimal'), 'blue', '-'), ('equilibrium with a safety margin', g('with margin'), 'orange', '-'), ('loss ignored, value if everyone still obeys', g('loss ignored'), 'sec', (0, (5, 3)))]
def draw(t):
    f, a = plt.subplots(figsize=(9.6, 4.1)); f.subplots_adjust(left=.07, right=.975, top=.7, bottom=.17); axes(a, t, 'y'); title(f, t, 'Designed for a loss of 10%, coordination keeps 63% of its gain', 'Share of the gain over the best Nash equilibrium (%), worse-off player, mean over 401 games')
    for n, v, c, ls in L:
        a.plot(Q, v, color=t[c], lw=2.2, ls=ls, zorder=3); ls == '-' and dot(a, t, Q, v, c, 85)
    [a.text(q, v + 6, f'{v:.0f}', ha='center', color=t['ink'], fontsize=10) for q, v in zip(Q, L[0][1]) if q >= .05]; a.axhline(0, color=t['sec'], lw=1)
    a.text(.012, -52, 'dashed: no equilibrium, in 49 to 84%\nof the games someone gains by disobeying', ha='left', va='center', color=t['sec'], fontsize=10); a.set_ylim(-75, 108); a.set_yticks([-50, 0, 50, 100], ['\u221250', '0', '50', '100']); a.set_xlim(0, .51); a.set_xticks([0, .1, .2, .3, .4, .5]); a.set_xlabel('probability that a message is lost', color=t['sec'])
    legend(f, t, [(n, c, 'none', ls) for n, _, c, ls in L], .012, .82); return f
for mode, t in TH.items(): f = draw(t); f.savefig(os.path.join(H, 'docs', f'headline-{mode}.png'), dpi=190, transparent=True); plt.close(f)
