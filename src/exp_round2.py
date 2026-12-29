"""Experiments added later (settings fixed before the first run). usage: exp_round2.py gap|joint|mixed|mixedint|test PART PARTS     (results/round2_<name>_<part>.jsonl)
gap  : every run of the main experiment that stopped at 400 nodes with a gap above EPS, again with up to 4000 nodes
joint: losses that occur together (both messages are lost with probability q^2 + rho q (1-q)), now by branch and bound, so that every value has an upper bound; games of exp_more.py together
mixed: the three-player games of exp_more.py with the best Nash equilibrium, pure or mixed, as reference. Mixed equilibria are searched on every support by Newton's method from 40 starts;
       by Wilson's theorem the number of equilibria of a generic game is odd, which checks the search. Defaults: pure actions and the equilibria found"""
import sys, json, glob, time, itertools, numpy as np, lossy as L
from games import CLASSES, scale
from exp_t3 import R, EPS, equilibria
from exp_more import games, joint as jointlp, pures, three_games, sc, pure_nash
class Joint(L.Two):
    """Branch and bound for correlated losses: a player with a message meets an opponent without one with probability r1, a player without a message with probability r0."""
    def __init__(s, U, q, rho, w=None):
        super().__init__(U, (q, q), w); s.par = (q, rho); b = q * q + rho * q * (1 - q); r1, r0 = (q - b) / (1 - q), b / q; m, n, N, k = s.m, s.n, s.N, s.k; A = []
        for i, size, ix, xo, xd in ((0, m, lambda a: k[a], N, 2 * N), (1, n, lambda a: k[:, a], 2 * N, N)):      # xo: own message, opponent's default; xd: own default, opponent's message
            for a in range(size):
                for c in range(size):
                    if a == c: continue
                    g = np.take(U[i], c, i) - np.take(U[i], a, i); r = np.zeros(s.nv); r[ix(a)] = (1 - r1) * g; r[xo + ix(a)] = r1 * g; A.append(r); r = np.zeros(s.nv); r[xd + ix(a)] = (1 - r0) * g; r[3 * N + ix(a)] = r0 * g; A.append(r)
        s.A = np.array(A); s.c = [np.concatenate([(1 - 2 * q + b) * W, (q - b) * W, (q - b) * W, b * W, np.zeros(m + n)]) for W in (o.ravel() for o in L.objective(U, w))]
    def primal(s, d):
        best = (-np.inf, None, None)
        for t in (0., .02, .1):
            e = [np.where(x > t, x, 0) for x in (d[:s.m], d[s.m:])]
            if min(x.sum() for x in e) <= 0: continue
            e = [x / x.sum() for x in e]; mu, v = jointlp(s.U, *s.par, e, s.w)
            if mu is not None and v > best[0]: best = (v, mu, e)
        return best
def game(c, m, s): return scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), m, s]), m))
def start(U, w): return max(((L.value(np.outer(x, y), U, w), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0])
def gap_jobs(): return [(r['obj'], r['cls'], r['m'], r['seed'], r['q'], r['opt']['w'], r['opt']['ub']) for p in sorted(glob.glob(f'{R}/results/main_[0-9].jsonl')) for r in map(json.loads, open(p)) if 'summary' not in r and r['q'] > 0 and r['opt']['ub'] - r['opt']['w'] > EPS + 1e-9]
def gap(j):
    o, c, m, s, q, w0, ub0 = j; U = game(c, m, s); w = None if o == 'sum' else 'min'; t = time.time(); v, ub, mu, d, k = L.Two(U, (q, q), w).solve(EPS, 4000, start=start(U, w)); assert v >= w0 - 1e-7 and ub <= ub0 + 1e-7, (j, v, ub); return [dict(w=v, ub=ub, nodes=k, t=time.time() - t)]
def joint_jobs(): return [g for _, G in itertools.groupby([g for g in games() if g[2] <= 4], key=lambda g: g[:3]) for g in list(G)[:6]]
def joint(g):
    o, c, m, s, ce, ne = g; U = game(c, m, s); w = None if o == 'sum' else 'min'; E = [list(e) for e in equilibria(*U)]; out = []
    for q in (.1, .3):
        for rho in (0., .25, .5, .75, 1.):
            t = time.time(); D = list(pures(U)) + E; v0, d0 = max(((jointlp(U, q, rho, d, w)[1], d) for d in D), key=lambda z: z[0]); mu0 = jointlp(U, q, rho, d0, w)[0]; v, ub, mu, d, k = Joint(U, q, rho, w).solve(EPS, 1000, start=(v0, mu0, d0)); out.append(dict(q=q, rho=rho, simple=v0, w=v, ub=ub, nodes=k, t=time.time() - t))
        if o == 'sum': assert out[-1]['w'] <= (1 - q) * ce + q * ne + 3e-3 and out[-1]['ub'] >= (1 - q) * ce + q * ne - 1e-6, (g, q, out[-1])      # closed form for common losses (ne itself is known up to EPS)
    return out
def nash3(U, starts=40, seed=0):
    """equilibria of a game with three players: Newton's method on the indifference conditions of every support"""
    k = U[0].shape; g = np.random.default_rng(seed); W = [U[0], np.moveaxis(U[1], 1, 0), np.moveaxis(U[2], 2, 0)]; oth = [(1, 2), (0, 2), (0, 1)]; out = []
    def pay(i, x, y): return np.einsum('abc,...b,...c->...a', W[i], x, y)
    def add(X):
        if max((pay(i, X[oth[i][0]], X[oth[i][1]]) - (X[i] * pay(i, X[oth[i][0]], X[oth[i][1]])).sum()).max() for i in range(3)) < 1e-8 and all(max(np.abs(a - b).max() for a, b in zip(X, Y)) > 1e-6 for Y in out): out.append(X)
    sub = lambda n: [c for r in range(1, n + 1) for c in itertools.combinations(range(n), r)]
    for S in itertools.product(*map(sub, k)):
        z = [len(c) for c in S]
        if sum(z) == 3: add([np.eye(k[i])[S[i][0]] for i in range(3)]); continue
        of = np.cumsum([0] + z); n = of[3]; B = starts; X = np.concatenate([g.dirichlet(np.ones(c), B) for c in z], 1); V = [W[i][np.ix_(S[i], S[oth[i][0]], S[oth[i][1]])] for i in range(3)]; v = np.stack([np.einsum('abc,nb,nc->na', V[i], X[:, of[oth[i][0]]:of[oth[i][0] + 1]], X[:, of[oth[i][1]]:of[oth[i][1] + 1]]).mean(1) for i in range(3)], 1); Z = np.concatenate([X, v], 1)
        for it in range(30):
            J = np.zeros((B, n + 3, n + 3)); F = np.zeros((B, n + 3))
            for i in range(3):
                a, b = oth[i]; p, r = Z[:, of[a]:of[a + 1]], Z[:, of[b]:of[b + 1]]; s = slice(of[i], of[i + 1]); F[:, s] = np.einsum('abc,nb,nc->na', V[i], p, r) - Z[:, n + i:n + i + 1]; J[:, s, of[a]:of[a + 1]] = np.einsum('abc,nc->nab', V[i], r); J[:, s, of[b]:of[b + 1]] = np.einsum('abc,nb->nac', V[i], p); J[:, s, n + i] = -1; F[:, n + i] = Z[:, s].sum(1) - 1; J[:, n + i, s] = 1
            if it == 29 or np.abs(F).max() < 1e-13: break
            J += 1e-13 * np.eye(n + 3)
            try: Z = Z - np.clip(np.nan_to_num(np.linalg.solve(J, F[..., None])[..., 0]), -5, 5)
            except np.linalg.LinAlgError: Z = Z - np.stack([np.linalg.lstsq(j, f, rcond=None)[0] for j, f in zip(J, F)])
        ok = (np.abs(F).max(1) < 1e-9) & (Z[:, :n].min(1) > 1e-7)
        for x in Z[ok]:
            Y = [np.zeros(c) for c in k]
            for i in range(3): Y[i][list(S[i])] = x[of[i]:of[i + 1]]
            add([y / y.sum() for y in Y])
    return out
prod3 = lambda X: np.einsum('a,b,c->abc', *X)
def mixed(k):
    c, s = k; g = np.random.default_rng([77, s]); U = sc(three_games(g)[c]()); N = nash3(U); out = []; assert N, k
    for o, w in (('sum', None), ('min', 'min')):
        pn = pure_nash(U, w); X = max(N, key=lambda X: L.value(prod3(X), U, w)); ne = L.value(prod3(X), U, w); ce = L.ce(U, w)[1]; h = dict(obj=o, count=len(N), pure=pn, nash=ne, ce=ce, gap=bool(ce - ne >= .02)); assert pn is None or ne >= pn - 1e-9; assert ce >= ne - 1e-7
        if not h['gap']: out.append(h); continue
        D = list(pures(U)) + [Y for Y in N if max(1 - y.max() for y in Y) > 1e-6]
        for q in (.01, .1, .3): out.append(dict(h, q=q, w=max(ne, *(L.fixed(U, (q,) * 3, d, w)[1] for d in D)), w_pure=max(ne, *(L.fixed(U, (q,) * 3, d, w)[1] for d in pures(U)))))
    return out
def polish(U, X, w):
    """climb from an equilibrium along a continuum of equilibria (games with small integer payoffs have them): maximise the objective subject to the equilibrium conditions"""
    from scipy.optimize import minimize
    k = U[0].shape; c = np.cumsum([0, *k]); W = [U[0], np.moveaxis(U[1], 1, 0), np.moveaxis(U[2], 2, 0)]; oth = [(1, 2), (0, 2), (0, 1)]; cut = lambda z: [z[c[i]:c[i + 1]] for i in range(3)]
    def pays(z): Y = cut(z); P = [np.einsum('abc,b,c->a', W[i], Y[oth[i][0]], Y[oth[i][1]]) for i in range(3)]; return P, np.array([Y[i] @ P[i] for i in range(3)])
    def ineq(z): P, v = pays(z); r = np.concatenate([v[i] - P[i] for i in range(3)]); return r if w is None else np.append(r, v - z[-1])
    z0 = np.concatenate(X); z0 = z0 if w is None else np.append(z0, pays(z0)[1].min()); f = (lambda z: -pays(z)[1].sum()) if w is None else (lambda z: -z[-1])
    r = minimize(f, z0, method='SLSQP', bounds=[(0, 1)] * c[3] + ([] if w is None else [(None, None)]), constraints=[dict(type='ineq', fun=ineq), dict(type='eq', fun=lambda z: np.array([y.sum() - 1 for y in cut(z)]))], options=dict(maxiter=200, ftol=1e-12)); Y = [np.clip(y, 0, None) for y in cut(r.x)]; Y = [y / y.sum() for y in Y]; P, v = pays(np.concatenate(Y))
    return Y if max((P[i] - v[i]).max() for i in range(3)) < 1e-8 else None
def mixedint(s):
    """class of integer payoffs again with a stronger search for the best Nash equilibrium: 160 further starts, and climbing from the best 20 points and 20 others"""
    U = sc(three_games(np.random.default_rng([77, s]))['integer']()); N = nash3(U) + nash3(U, 160, 1); out = []; g = np.random.default_rng(s)
    for o, w in (('sum', None), ('min', 'min')):
        val = lambda X: L.value(prod3(X), U, w); T = sorted(N, key=val, reverse=True); T = T[:20] + [T[i] for i in g.permutation(np.arange(20, len(T)))[:20]]; Q = [Y for Y in (polish(U, X, w) for X in T) if Y is not None]; pn = pure_nash(U, w); ne = max(map(val, T[:1] + Q)); ce = L.ce(U, w)[1]; h = dict(obj=o, count=len(N), pure=pn, nash=ne, search=val(T[0]), ce=ce, gap=bool(ce - ne >= .02)); assert pn is None or ne >= pn - 1e-9; assert ce >= ne - 1e-7
        if not h['gap']: out.append(h); continue
        D = list(pures(U)) + T + sorted(Q, key=val, reverse=True)[:20]
        for q in (.01, .1, .3): out.append(dict(h, q=q, w=max(ne, *(L.fixed(U, (q,) * 3, d, w)[1] for d in D))))
    return [dict(r, cls='integer', seed=s) for r in out]
def test():
    g = np.random.default_rng(5); odd = []
    for s in range(12): U = [g.random((3, 3, 3)) for _ in range(3)]; odd.append(len(nash3(U)))
    print('equilibria per random game', odd)
    # two-player games embedded with an idle third player: same equilibria as support enumeration
    for s in range(5):
        A = g.random((2, 3, 3)); U = [np.repeat(A[0][:, :, None], 1, 2), np.repeat(A[1][:, :, None], 1, 2), np.zeros((3, 3, 1))]; a = nash3(U); b = equilibria(A[0], A[1]); assert len(a) == len(b) and all(min(max(np.abs(x[0] - y[0]).max(), np.abs(x[1] - y[1]).max()) for x in a) < 1e-6 for y in b)
    for s in range(3):      # rho = 0 is the model of the paper
        U = game('cycle', 3, s); a = L.Two(U, (.2, .2), 'min').solve(EPS, 400); b = Joint(U, .2, 0., 'min').solve(EPS, 400); print([round(x, 4) for x in (*a[:2], *b[:2])]); assert a[0] <= b[1] + 1e-9 and b[0] <= a[1] + 1e-9
if __name__ == '__main__':
    if sys.argv[1] == 'test': test(); sys.exit()
    nm, p, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); J = dict(gap=gap_jobs, joint=joint_jobs, mixed=lambda: [(c, s) for s in range(200) for c in ('uniform', 'integer', 'covariant', 'opposed')], mixedint=lambda: list(range(200)))[nm](); J = [J[i] for i in np.random.default_rng(0).permutation(len(J))][p::P]; t0 = time.time()
    with open(f'{R}/results/round2_{nm}_{p}.jsonl', 'w') as f:
        for j in J:
            for r in globals()[nm](j): f.write(json.dumps(dict(game=['integer', j] if nm == 'mixedint' else list(j), **r)) + '\n')
            f.flush()
    print(nm, p, len(J), 'jobs', round(time.time() - t0), 's', flush=True)
