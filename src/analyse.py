"""Tables, numbers and Figure 3 from results/main_*.jsonl, jump_*.json."""
from style import *
Q = [.01, .05, .1, .2, .3, .5]; T = os.path.join(H, '..', 'tables'); rows, cells, better = [], [], []
MORE = {tuple(r['game'][:5]): r for p in glob.glob(os.path.join(R, 'round2_gap*_[0-9].jsonl')) for r in map(json.loads, open(p))}; used = set()      # runs repeated with up to 4000 nodes (exp_round2.py gap)
for p in glob.glob(os.path.join(R, 'main_[0-9].jsonl')):
    for l in open(p):
        r = json.loads(l)
        if 'summary' in r: cells.append(r); continue
        g = r['ce'] - r['nash_ub']; s = lambda w: (w - r['nash_ub']) / g; o = r['opt']; first = o['ub'] - o['w'] < 2.1e-3; h = (r['obj'], r['cls'], r['m'], r['seed'], r['q']); x = MORE.get(h); x and used.add(h); x and x['w'] > o['w'] + 1e-6 and better.append((x['w'] - o['w']) / g); o = o | dict(w=max(o['w'], x['w']), ub=min(o['ub'], x['ub'])) if x else o; ne = s(r['nash']); num = lambda v: v if v is not None and np.isfinite(v) else r['nash']; mg = r['margin']; mok = mg['w'] is not None and mg.get('r', 1) < 1e-7
        rows.append(dict(obj=r['obj'], cls=r['cls'], m=r['m'], seed=r['seed'], q=r['q'], gap=g, opt=s(o['w']), ub=s(o['ub']), root=s(o['root']), closed=o['ub'] - o['w'] < 2.1e-3, first=first, nodes=o['nodes'], topt=o['t'], ropt=o['r'], mixed=o['mixed'], pure=max(ne, 0, s(num(r['pure']['w']))), tpure=r['pure']['t'], ign=s(r['ignore']['w']), rign=r['ignore']['r'], margin=max(ne, 0, s(mg['w'])) if mok else max(ne, 0), mfail=not mok))
d = pd.DataFrame(rows); d['bad'] = d.rign > 1e-6; c = pd.DataFrame(cells); c = c[c.columns.intersection(['obj', 'cls', 'm', 'tries', 'gap', 'got'])]; N = {}
assert used == set(MORE); N['more'] = dict(runs=len(MORE), unresolved=int((~d['first'] & (d.q > 0)).sum()), improved=len(better), improved_max=max(better, default=0), closed=int(sum(r['ub'] - r['w'] < 2.1e-3 for r in MORE.values())), minutes=float(sum(r['t'] for r in MORE.values()) / 60)); print(N['more'])
mean = lambda v, x: v.groupby(['cls', 'm'])[x].mean().mean()   # classes and sizes count equally
G = d[d.q == 0].groupby('obj').size().to_dict(); N['games'] = G; N['cells'] = d[d.q == 0].groupby('obj').apply(lambda x: x.groupby(['cls', 'm']).ngroups).to_dict(); print(N); assert d.ropt.max() < 1e-6, d.ropt.max(); assert (d.opt <= 1.003 / 1 + .1).all()
L = []
for ob, name in (('min', 'worse-off player'), ('sum', 'total payoff')):
    e = d[(d.obj == ob) & (d.q > 0)]; f = lambda x, k=1: ' & '.join(f'{mean(e[e.q == q], x) * k + 1e-9:.0f}'.replace('-0', '0') for q in Q)
    L += [r'\multicolumn{8}{l}{\emph{Objective: ' + name + f'}} ({G[ob]} games)}}' + r'\\', f'optimal $q$-LCE (Alg.~1) & {f("opt", 100)} & yes' + r'\\', f'best pure defaults & {f("pure", 100)} & yes' + r'\\', f'correlated equilibrium with margin $q$ & {f("margin", 100)} & yes' + r'\\', f'loss ignored, value if all obey & {f("ign", 100)} & no' + r'\\', f'\\quad games in which someone gains by disobeying (\\%) & {f("bad", 100)} & ' + r'\\'] + ([r'\midrule'] if ob == 'min' else [])
    for q in Q: x = e[e.q == q]; N[f'{ob}_{q}'] = {k: round(float(mean(x, k)), 4) for k in ('opt', 'ub', 'pure', 'margin', 'ign', 'bad', 'rign', 'mixed', 'closed', 'first', 'mfail', 'topt', 'nodes')} | dict(rmax=round(float(x.rign.max()), 4), pure_opt=round(float((x.opt - x.pure < .01).mean()), 4), ign_below_nash=round(float((x.ign < 0).mean()), 4))
open(f'{T}/methods.tex', 'w').write(r'\begin{tabular}{l' + 'r' * 6 + 'c}\n\\toprule\n& \\multicolumn{6}{c}{loss probability $q_1=q_2$} & \\\\\\cmidrule(lr){2-7}\nmethod & ' + ' & '.join(f'{q:g}' for q in Q) + ' & equilibrium\\\\\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n')
NM = dict(uniform='uniform', covariant_pos=r'covariant, $\rho=.5$', covariant_neg=r'covariant, $\rho=-.5$', integer='integers 0--3', chicken='chicken levels', hawkdove='restraint levels', battle='opposed tastes', dispersion='dispersion', congestion='congestion', cycle='best-response cycle', location='location', inspection='inspection'); L = []
for k, n in NM.items():
    s = n
    for ob in ('min', 'sum'):
        x = c[(c.cls == k) & (c.obj == ob)]; s += ' & ' + '/'.join(str(int(x[x.m == m].gap.iloc[0])) if len(x[x.m == m]) else '--' for m in (3, 4, 5)); e = d[(d.obj == ob) & (d.cls == k)]; s += ''.join(f' & {e[e.q == q].groupby("m").opt.mean().mean() * 100:.0f}' if len(e) else ' & --' for q in (.01, .1, .3))
    L.append(s + r'\\')
open(f'{T}/classes.tex', 'w').write(r'\begin{tabular}{lcrrrcrrr}' + '\n\\toprule\n& \\multicolumn{4}{c}{worse-off player} & \\multicolumn{4}{c}{total payoff}\\\\\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nclass & gain in \\% of games & $q=.01$ & $.1$ & $.3$ & gain in \\% of games & $q=.01$ & $.1$ & $.3$\\\\\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n')
sz = d[d.q > 0].groupby('m').agg(t=('topt', 'median'), t95=('topt', lambda v: v.quantile(.95)), closed=('closed', 'mean'), first=('first', 'mean'), nodes=('nodes', 'median'), tp=('tpure', 'median'), n=('q', 'size')); print(sz.round(3)); N['size'] = {str(k): v for k, v in sz.round(4).to_dict('index').items()}
J = [json.loads(l) for p in glob.glob(os.path.join(R, 'jump_*.jsonl')) for l in open(p)]
if J: J = pd.DataFrame(J); J['tot'] = J.jump * J.mean_loss; j = J.groupby(['kind', 'obj'])[['gap', 'jump', 'tot']].sum(); j['n'] = J.assign(n=J.b - J.a).groupby(['kind', 'obj']).n.sum(); j['share'] = j.jump / j.gap; j['loss'] = j.tot / j.jump; print(j); N['jump'] = {f'{a}_{b}': {k: float(v) for k, v in x.items()} for (a, b), x in j.to_dict('index').items()}
json.dump(N, open(os.path.join(R, 'numbers.json'), 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in N.items() if k[:3] in ('min', 'sum')}, indent=0)[:3500])
f, ax = plt.subplots(1, 3, figsize=(FULL, 1.95), gridspec_kw=dict(wspace=.3, left=.06, right=.995, bottom=.165, top=.91))
for a, ob, l, t in ((ax[0], 'min', 'a', 'Worse-off player'), (ax[1], 'sum', 'b', 'Total payoff')):
    e = d[d.obj == ob]; X = [0] + Q; ks = [k for k in NM if len(e[e.cls == k])]; a.axhline(0, color=SEC, lw=.6, zorder=0)
    for k in ks: a.plot(range(7), [e[(e.cls == k) & (e.q == q)].groupby('m').opt.mean().mean() * 100 for q in X], color='#c3d0ea', lw=.8, zorder=1)
    for x, col, mk, n, ls in (('margin', 'violet', 's', 'margin', '-'), ('ign', 'orange', '^', 'loss ignored', '-'), ('opt', 'blue', 'o', 'optimal', '-'), ('pure', 'aqua', 'D', 'pure defaults', (0, (3, 1.5)))): a.plot(range(7), [mean(e[e.q == q], x) * 100 for q in X], ls=ls, marker=mk, ms=4 if mk != 'D' else 3.2, color=C[col], label=n, zorder=3, **DOT)
    a.set_xticks(range(7), ['0', '1', '5', '10', '20', '30', '50']); a.set_yticks([-50, 0, 50, 100]); a.set_xlabel('loss probability (%)'); a.set_ylim(-60, 105); panel(a, l, t, -.36)
ax[0].set_ylabel('correlation gain kept (%)'); hd, lb = ax[0].get_legend_handles_labels(); o = [lb.index(n) for n in ('optimal', 'pure defaults', 'margin', 'loss ignored')]; ax[1].legend([hd[i] for i in o], [lb[i] for i in o], loc='lower left', labelspacing=.25, handlelength=1.8, borderaxespad=.1)
if len(J):
    a = ax[2]; K = [k for k in ('1', '2', '3', '5', '9', '20', '50', '200', 'real') if (k, 'min') in j.index]
    for ob, col, mk, n, w in (('min', 'blue', 'o', 'worse-off player', (4.35, 22.4)), ('sum', 'orange', '^', 'total\npayoff', (1.95, 9.2))):
        P = [(x, j.loc[(k, ob), 'share'] * 100) for x, k in zip([i + .4 * (k == 'real') for i, k in enumerate(K)], K) if (k, ob) in j.index and j.loc[(k, ob), 'gap'] >= 20]; X, Y = zip(*P); c = [i for i, x in enumerate(X) if x == int(x)]; a.fill_between([X[i] for i in c], 0, [Y[i] for i in c], color=TINT[col], alpha=.55, lw=0, zorder=0); a.plot([X[i] for i in c], [Y[i] for i in c], '-', color=C[col], lw=1.2); a.plot(X, Y, mk, color=C[col], ms=4.2, clip_on=False, **DOT); a.text(*w, n, fontsize=6.4, color=DARK[col])
    a.set_xticks([i + .4 * (k == 'real') for i, k in enumerate(K)], [k if k != 'real' else 'cont.' for k in K]); a.set_ylim(0, 28); a.set_xlabel('largest integer payoff in random $3\\times3$ games'); a.set_ylabel('share of games with a gain (%)'); panel(a, 'c', 'Games that jump at zero loss', -.34)
save(f, 'fig2_results')
