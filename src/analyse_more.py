"""Tables of the further experiments from results/more_*.jsonl (tables/{range,unequal,three,large,together}.tex) and results/numbers_more.json.
Kept gain = (value - best Nash) / (best correlated equilibrium - best Nash); classes and sizes count equally."""
import os, glob, json, numpy as np, pandas as pd
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.join(H, 'tables'); N = {}
def rd(n): return pd.DataFrame([json.loads(l) for f in sorted(glob.glob(f'{H}/results/more_{n}_*.jsonl')) for l in open(f)])
def put(n, head, body): open(f'{T}/{n}.tex', 'w', newline='\n').write(head + '\n' + '\n'.join(body) + '\n\\bottomrule\n\\end{tabular}\n')
def split(d): d[['obj', 'cls', 'm', 'seed', 'ce', 'nv']] = pd.DataFrame(d.game.tolist(), index=d.index); d['g'] = d.ce - d.nv; return d
eq = lambda d, x: 100 * d.groupby(['cls', 'm'])[x].mean().mean(); OB = (('min', 'worse-off player'), ('sum', 'total payoff')); nm = lambda x: f'{x:g}'.lstrip('0') or '0'; pc = lambda v: f'{v:.0f}'.replace('-0', '0')
d = split(rd('unknown')); d['at'] = (d.design - d.nv) / d.g; d['rob'] = (d.robust.fillna(-9) - d.nv).clip(lower=0) / d.g; d['rq'] = (d.robust_at_q.fillna(-9) - d.nv).clip(lower=0) / d.g; d['bad'] = d.regret > 1e-6; d['same'] = (d.robust >= d.design - 1e-6); d['none'] = d.robust.isna(); L = []
assert d.robust_regret.dropna().max() < 1e-6, d.robust_regret.max()
for ob, t in OB:
    L.append(r'\multicolumn{6}{l}{\emph{' + t + f' ({d[d.obj == ob].game.astype(str).nunique()} games)}}' + '}\\\\')
    for (lo, hi, q), e in d[d.obj == ob].groupby(['lo', 'hi', 'q'], sort=False): v = [eq(e, 'at'), eq(e, 'bad'), eq(e, 'rq'), eq(e, 'rob')]; L.append(f'$[{nm(lo)},{nm(hi)}]$ & {nm(q)} & ' + ' & '.join(map(pc, v)) + r'\\'); N[f'range_{ob}_{lo}_{hi}'] = dict(zip(('at', 'bad', 'robust_at_q', 'robust_worst'), v)) | dict(regret_max=float(e.regret.max()), none=float(e.none.mean()))
    if ob == 'min': L.append(r'\midrule')
put('range', r'\begin{tabular}{lrrrrr}\toprule & & \multicolumn{2}{c}{designed for $q$} & \multicolumn{2}{c}{designed for the range}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6} range & $q$ & at $q$ & broken (\%) & at $q$ & worst rate\\\midrule', L)
d = split(rd('unequal')); d['k'] = (d.opt - d.nv) / d.g; d['p'] = d.q.map(lambda q: (max(q), min(q))); QQ = [(.2, 0.), (.15, .05), (.1, .1), (.2, .2)]; L = []
for ob, t in OB: v = [eq(d[(d.obj == ob) & (d.p == p)], 'k') for p in QQ]; L.append(f'{t} ({d[d.obj == ob].game.astype(str).nunique()}) & ' + ' & '.join(map(pc, v)) + r'\\'); N[f'unequal_{ob}'] = dict(zip(map(str, QQ), v))
put('unequal', r'\begin{tabular}{lrrrr}\toprule objective (games) & ' + ' & '.join(f'$({nm(a)},{nm(b)})$' for a, b in QQ) + r'\\\midrule', L)
d = rd('three'); d[['cls', 'seed']] = pd.DataFrame(d.game.tolist(), index=d.index); L = []; CN = dict(uniform='uniform', integer='integers 0--3', covariant=r'covariant, $\rho=.5$', opposed=r'covariant, $\rho=-.4$'); g3 = d[d.gap == True].copy(); g3['k'] = (g3.w - g3.nash) / (g3.ce - g3.nash)
for c, t in CN.items():
    s = t
    for ob, _ in OB:
        e = g3[(g3.cls == c) & (g3.obj == ob)]; n = e.seed.nunique(); a = d[(d.cls == c) & (d.obj == ob)]; pn = a[(a.gap == True) | (a.pure == True)].seed.nunique(); v = [100 * e[e.q == q].k.mean() for q in (.01, .1, .3)]; s += f' & {n}/{pn} & ' + ' & '.join(map(pc, v)); N[f'three_{c}_{ob}'] = dict(gain=n, pure=pn, kept=v)
    L.append(s + r'\\')
put('three', r'\begin{tabular}{lcrrrcrrr}\toprule & \multicolumn{4}{c}{worst-off player} & \multicolumn{4}{c}{total payoff}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9} class & gain & $q=.01$ & $.1$ & $.3$ & gain & $q=.01$ & $.1$ & $.3$\\\midrule', L)
d = rd('large'); d[['cls', 'm', 'seed']] = pd.DataFrame(d.game.tolist(), index=d.index); g = d[d.gap == True].copy(); g['k'] = (g.w - g.nash) / (g.ce - g.nash); L = []
for m, e in g.groupby('m'):
    r = f'${m}\\times{m}$'
    for c in ('chicken', 'hawkdove'): x = e[e.cls == c]; v = [100 * x[x.q == q].k.mean() for q in (.05, .1, .2)]; r += f' & {x.seed.nunique()} & ' + ' & '.join(map(pc, v)); N[f'large_{m}_{c}'] = dict(games=int(x.seed.nunique()), kept=v)
    x = e[e.cls == 'uniform']; N[f'large_{m}_uniform'] = dict(games=int(x.seed.nunique()), kept=[100 * float(x[x.q == q].k.mean()) for q in (.05, .1, .2)] if len(x) else None); N[f'large_{m}'] = dict(t=float(e.t.median()), tmax=float(e.t.max())); L.append(r + f' & {e.t.median():.1f}' + r'\\')
put('large', r'\begin{tabular}{lrrrrrrrrr}\toprule & \multicolumn{4}{c}{chicken levels} & \multicolumn{4}{c}{restraint levels} & \\\cmidrule(lr){2-5}\cmidrule(lr){6-9} size & games & $q=.05$ & $.1$ & $.2$ & games & $q=.05$ & $.1$ & $.2$ & seconds\\\midrule', L)
if glob.glob(f'{H}/results/more_together_*.jsonl'):
    d = split(rd('together')); d['k'] = (d.w - d.nv) / d.g; L = []
    for ob, t in OB:
        for q in (.1, .3): v = [eq(d[(d.obj == ob) & (d.q == q) & (d.rho == r)], 'k') for r in (0, .25, .5, .75, 1)]; L.append((f'{t} ({d[d.obj == ob].game.astype(str).nunique()})' if q == .1 else '') + f' & {nm(q)} & ' + ' & '.join(map(pc, v)) + r'\\'); N[f'together_{ob}_{q}'] = v
    p = d.pivot_table(index=['obj', 'cls', 'm', 'seed', 'q'], columns='rho', values='w'); N['together_monotone'] = float((p.diff(axis=1).iloc[:, 1:].min(axis=1) > -1e-6).mean())
    put('together', r'\begin{tabular}{lrrrrrr}\toprule & & \multicolumn{5}{c}{correlation $\rho$ of the two losses}\\\cmidrule(lr){3-7} objective (games) & $q$ & 0 & .25 & .5 & .75 & 1\\\midrule', L)
json.dump(N, open(f'{H}/results/numbers_more.json', 'w'), indent=1, default=float); print(json.dumps(N, default=lambda x: round(float(x), 3))[:6000])
