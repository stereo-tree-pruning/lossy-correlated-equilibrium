"""A mediator that learns which channels are down before it sends (Proposition "Informed mediator"), on the games of the main experiment, and checks of the statements about acknowledgements and tightness.
usage: informed.py run PART PARTS | sum | table
run: for fixed defaults the problem is a linear program in mu_0 (nobody lost), mu_1 (player 1 lost, action of player 2) and mu_2; best value over all pure defaults and the construction of the proposition, which keeps the share (1-q)^2 of the gain"""
import sys, os, glob, json, itertools, numpy as np, lossy as L; from games import CLASSES, scale
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); QS = (.01, .05, .1, .2, .3, .5)
def informed(U, q, d1, d2, w):
    m, n = U[0].shape; N = m * n; nv = N + n + m; p0, p1, p2, p3 = (1 - q) ** 2, q * (1 - q), q * (1 - q), q * q; k = np.arange(N).reshape(m, n); A = []   # p1: only player 1 lost, p2: only player 2 lost
    for b in range(m):
        for a in range(m):
            if a != b:
                g = U[0][b] - U[0][a]; r = np.zeros(nv); r[k[a]] = p0 * g; r[N + n + a] = p2 * g[d2]; A.append(r)
        if b != d1: g = U[0][b] - U[0][d1]; r = np.zeros(nv); r[N:N + n] = p1 * g; r[-1] += 0; A.append((r, p3 * g[d2]))
    for b in range(n):
        for a in range(n):
            if a != b: g = U[1][:, b] - U[1][:, a]; r = np.zeros(nv); r[k[:, a]] = p0 * g; r[N + a] = p1 * g[d1]; A.append(r)
        if b != d2: g = U[1][:, b] - U[1][:, d2]; r = np.zeros(nv); r[N + n:] = p2 * g; A.append((r, p3 * g[d1]))
    M = np.array([x[0] if isinstance(x, tuple) else x for x in A]); h = np.array([-x[1] if isinstance(x, tuple) else 0. for x in A]); E = np.zeros((3, nv)); E[0, :N] = 1; E[1, N:N + n] = 1; E[2, N + n:] = 1
    rows = [np.concatenate([p0 * o.ravel(), p1 * o[d1], p2 * o[:, d2]]) for o in L.objective(U, w)]; c = [p3 * o[d1, d2] for o in L.objective(U, w)]
    if len(rows) > 1 and abs(c[0] - c[1]) > 0: rows = [np.append(r, x) for r, x in zip(rows, c)]; M = np.column_stack([M, np.zeros(len(M))]); E = np.column_stack([E, np.zeros(3)]); E = np.vstack([E, np.eye(nv + 1)[-1]]); x, v = L.maxmin(rows, M, h, E, [1, 1, 1, 1], (0, None)); return v
    x, v = L.maxmin(rows, M, h, E, [1, 1, 1], (0, None)); return v + c[0]
def games():
    """the games of the main experiment with their values"""
    D = {}
    for f in glob.glob(f'{R}/results/main_[0-9].jsonl'):
        for r in map(json.loads, open(f)):
            if not r.get('summary') and 'opt' in r: k = (r['obj'], r['cls'], r['m'], r['seed']); D.setdefault(k, {}); o = D[k].get(r['q']); D[k][r['q']] = r if o is None or r['opt']['w'] >= o['opt']['w'] else o
    return D
if __name__ == '__main__' and sys.argv[1] == 'run':
    p, P = map(int, sys.argv[2:4]); D = games(); K = sorted(D)[p::P]; f = open(f'{R}/results/informed_{p}.jsonl', 'w')
    for obj, c, m, s in K:
        U = scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), m, s]), m)); w = None if obj == 'sum' else 'min'; r = D[obj, c, m, s][.1]; assert abs(L.ce(U, w)[1] - r['ce']) < 1e-6
        for q in QS: b = max(informed(U, q, i, j, w) for i in range(m) for j in range(m)); f.write(json.dumps(dict(obj=obj, cls=c, m=m, seed=s, q=q, ce=r['ce'], nash=r['nash'], pure=float(b), built=(1 - q) ** 2 * r['ce'] + (1 - (1 - q) ** 2) * r['nash'], opt=D[obj, c, m, s][q]['opt']['w'])) + '\n')
    print(p, len(K), 'games')
if __name__ == '__main__' and sys.argv[1] == 'sum':
    import pandas as pd; d = pd.DataFrame([json.loads(l) for f in glob.glob(f'{R}/results/informed_*.jsonl') for l in open(f)]); g = d.ce - d.nash; sh = lambda v: 100 * (v - d.nash) / g; d['optimum'] = sh(d.opt); d['construction'] = sh(d.built); d['informed'] = sh(np.maximum(d.pure, d.built)); d['pure_better'] = d.pure > d.built + 1e-6; d['informed_below'] = np.maximum(d.pure, d.built) < d.opt - 2e-3
    print(d.groupby('obj').apply(lambda x: x.groupby(['cls', 'm', 'seed']).ngroups)); c = d.groupby(['obj', 'q', 'cls', 'm'])[['optimum', 'construction', 'informed', 'pure_better', 'informed_below']].mean().groupby(['obj', 'q']).mean(); print(c.round(3).to_string()); json.dump({f'{o}|{q}': {k: round(float(v), 3) for k, v in r.items()} for (o, q), r in c.iterrows()}, open(f'{R}/results/numbers_informed.json', 'w'), indent=1)
if __name__ == '__main__' and sys.argv[1] == 'table':
    # shares of the gain as in analyse.py: reference is the upper bound of the best Nash equilibrium, classes and sizes count equally
    import pandas as pd; d = pd.DataFrame([json.loads(l) for f in glob.glob(f'{R}/results/informed_*.jsonl') for l in open(f)]); G = games(); X = {}
    for (o, c, m, s), D in G.items(): X[o, c, m, s] = max(D[.1]['nash_ub'], D[.1]['nash'])
    ref = np.array([X[r.obj, r.cls, r.m, r.seed] for r in d.itertuples()]); g = d.ce - ref; v = np.maximum(d.pure, d.built); d['informed'] = 100 * np.minimum(1, (v - ref) / g); d['floor'] = 100 * (1 - d.q) ** 2; d['full'] = 100. * (v > d.ce - 1e-6)
    big = []
    for (o, c, m, s) in G: mu = L.ce(scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), m, s]), m)), None if o == 'sum' else 'min')[0]; big.append((o, c, m, s, float(mu.max())))
    b = pd.DataFrame(big, columns=['obj', 'cls', 'm', 'seed', 'cell']); d = d.merge(b, on=['obj', 'cls', 'm', 'seed']); d['covered'] = 100. * (2 * d.q <= d.cell + 1e-9); a = d.groupby(['obj', 'q', 'cls', 'm'])[['informed', 'floor', 'full', 'covered']].mean().groupby(['obj', 'q']).mean(); lo = d.groupby(['obj', 'q']).informed.min(); print(a.round(1).to_string()); print(lo.round(1).to_string()); assert ((d.covered == 0) | (d.full == 100)).all()
    json.dump({f'{o}|{q}': {k: round(float(x), 2) for k, x in r.items()} | dict(lowest=round(float(lo[o, q]), 2)) for (o, q), r in a.iterrows()}, open(f'{R}/results/numbers_informed.json', 'w'), indent=1)
