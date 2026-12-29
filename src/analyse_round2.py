"""Tables of the experiments added later, results/round2_*.jsonl -> tables/{together,three}.tex, results/numbers_round2.json. Run after analyse_more.py: replaces two of its tables.
Kept gain as in analyse_more.py; for three players the reference is the best Nash equilibrium found, pure or mixed. usage: analyse_round2.py [partial]"""
import sys; from analyse_more import *
S = N; N = {}; part = len(sys.argv) > 1
def r2(n): return pd.DataFrame([json.loads(l) for f in sorted(glob.glob(f'{H}/results/round2_{n}_*.jsonl')) for l in open(f)])
d = split(r2('joint')); L = []; d['k'] = (d.w - d.nv) / d.g; d['u'] = (d.ub - d.nv) / d.g; d['s'] = (d.simple - d.nv) / d.g; RH = (0, .25, .5, .75, 1); key = ['obj', 'cls', 'm', 'seed', 'q']; ng = d.groupby('obj').game.apply(lambda x: x.astype(str).nunique()); N['joint'] = dict(games=ng.to_dict(), closed=float((d.ub - d.w < 2.1e-3).mean()), maxgap=float((d.ub - d.w).max()), nodes=float(d.nodes.median())); assert part or ng.sum() == 174
W, B, SI = (d.pivot(index=key, columns='rho', values=v) for v in ('w', 'ub', 's')); G = d.groupby(key).g.first(); O = W.index.get_level_values('obj')
for ob, t in OB:
    for q in (.1, .3):
        e = d[(d.obj == ob) & (d.q == q)]; v, u, s = ([eq(e[e.rho == r], x) for r in RH] for x in ('k', 'u', 's')); i = (O == ob) & (W.index.get_level_values('q') == q); lo = lambda r: B.loc[i, r] < W.loc[i, 0.] - .01 * G[i]; hi = lambda r: W.loc[i, r] > B.loc[i, 0.] + .01 * G[i]; w = [100 * float(lo(r).mean()) for r in (.25, .5, .75)]; b = [100 * float(hi(r).mean()) for r in (.25, .5, .75)]
        L.append((f'{t} ({ng[ob]})' if q == .1 else '') + f' & {nm(q)} & ' + ' & '.join(map(pc, v)) + ' & ' + ' & '.join(map(pc, w)) + r'\\'); N[f'joint_{ob}_{q}'] = dict(kept=v, upper=u, simple=s, worse=w, better=b, any_worse=100 * float(np.any([lo(r) for r in (.25, .5, .75)], 0).mean()), n=int(i.sum()))
    if ob == 'min': L.append(r'\midrule')
put('together', r'\begin{tabular}{lrrrrrrrrr}\toprule & & \multicolumn{5}{c}{share kept, by $\rho$} & \multicolumn{3}{c}{worse}\\\cmidrule(lr){3-7}\cmidrule(lr){8-10} objective (games) & $q$ & 0 & .25 & .5 & .75 & 1 & .25 & .5 & .75\\\midrule', L)
d = pd.concat([r2('mixed').query('game.str[0] != "integer"', engine='python'), r2('mixedint')]); d.index = range(len(d)); d[['cls', 'seed']] = pd.DataFrame(d.game.tolist(), index=d.index); L = []; one = d.drop_duplicates(['obj', 'cls', 'seed']); g = d[d.gap].copy(); g['k'] = (g.w - g.nash) / (g.ce - g.nash); assert part or len(one) == 1600
for c, t in CN.items():
    s = t
    for ob, _ in OB: e, a = g[(g.cls == c) & (g.obj == ob)], one[(one.cls == c) & (one.obj == ob)]; v = [100 * e[e.q == q].k.mean() for q in (.01, .1, .3)]; s += f' & {e.seed.nunique()} & ' + ' & '.join(map(pc, v)); m = a[a.pure.notna()]; N[f'three_{c}_{ob}'] = dict(games=len(a), pure=len(m), gain=int(e.seed.nunique()), kept=v, mixed_better=int((m.nash > m.pure + 1e-6).sum()), odd=float((a['count'] % 2 == 1).mean()), gain_pure_ref=int((m.ce - m.pure >= .02).sum()), gain_no_pure=int(a[a.pure.isna()].gap.sum()))
    # the integer class has continua of equilibria: see exp_round2.py mixedint
    L.append(s + r'\\')
put('three', r'\begin{tabular}{lrrrrrrrr}\toprule & \multicolumn{4}{c}{worst-off player} & \multicolumn{4}{c}{total payoff}\\\cmidrule(lr){2-5}\cmidrule(lr){6-9} class & gain & $q=.01$ & $.1$ & $.3$ & gain & $q=.01$ & $.1$ & $.3$\\\midrule', L)
json.dump(N, open(f'{H}/results/numbers_round2.json', 'w'), indent=1, default=float); print('\n'.join(f'{k}: {json.dumps(v, default=lambda x: round(float(x), 3))}' for k, v in N.items()))
