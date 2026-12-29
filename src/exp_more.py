"""Further experiments. usage: exp_more.py unknown|unequal|three|large|together PART PARTS      (one JSON line per game and setting in results/more_<name>_<part>.jsonl)
unknown: the loss rate is only known to lie in [lo, hi]. Every condition is linear in the loss rate of each opponent, so for two players it is enough to impose it at both ends;
         compared with a design for one rate that turns out to be wrong
unequal: loss rates that differ between the players (exact algorithm), games of the main experiment
three  : three players with three actions, best pure defaults; the baseline is the best pure Nash equilibrium
large  : two players with up to 15 actions, best pure defaults; the baseline is the best pure Nash equilibrium
together: the two losses are correlated; both messages are lost with probability q^2+rho*q*(1-q). Best defaults among pure actions and Nash equilibria"""
import sys, os, json, glob, time, itertools, numpy as np, lossy as L
from games import CLASSES, scale
from exp_t3 import R, EPS, equilibria
def robust(U, lo, hi, d, w):
    """best mu for fixed defaults d such that (mu, d) is an equilibrium for all loss rates in [lo, hi]^2; maximises the worst case of the objective"""
    n = len(U); sh = U[0].shape; A = []; V = list(itertools.product((lo, hi), repeat=n)) if hi > lo else [(lo,) * n]
    for q in V:
        for i in range(n):
            for a in range(sh[i]):
                for b in range(sh[i]):
                    if a == b: continue
                    G = L.eff(np.repeat(np.expand_dims(np.take(U[i], b, i) - np.take(U[i], a, i), i), sh[i], i), q, d, keep=(i,)); M = np.zeros(sh); ix = [slice(None)] * n; ix[i] = a; M[tuple(ix)] = G[tuple(ix)]; A.append(M.ravel())
                    if d[i][a] > 1e-7: A.append(G.ravel())
    x, v = L.maxmin([L.eff(o, q, d).ravel() for q in V for o in L.objective(U, w)], np.array(A), np.zeros(len(A)), np.ones((1, U[0].size)), [1], (0, None)); return (None if x is None else x.reshape(sh)), v
def pures(U): return itertools.product(*[[np.eye(k)[a] for a in range(k)] for k in U[0].shape])
def best(U, lo, hi, w, f=robust):
    o = (-np.inf, None, None)
    for d in pures(U):
        mu, v = f(U, lo, hi, d, w)
        if mu is not None and v > o[0] + 1e-9: o = (v, mu, d)
    return o
def games(obj=None):
    S = set()
    for p in glob.glob(f'{R}/results/main_[0-9].jsonl'):
        for l in open(p):
            r = json.loads(l)
            if 'summary' not in r and r['q'] == 0: S.add((r['obj'], r['cls'], r['m'], r['seed'], r['ce'], r['nash']))
    return sorted(S)
def pure_nash(U, w):
    n = len(U); ok = np.ones(U[0].shape, bool)
    for i in range(n): ok &= U[i] >= U[i].max(i, keepdims=True) - 1e-9
    v = np.minimum.reduce([o for o in L.objective(U, w)]); return float(v[ok].max()) if ok.any() else None
def unknown(g):
    o, c, m, s, ce, ne = g; U = scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), m, s]), m)); w = None if o == 'sum' else 'min'; out = []
    for lo, hi, q in ((.05, .2, .1), (0., .2, .1), (.1, .3, .2), (0., .5, .2)):
        v, mu, d = best(U, q, q, w); vr, mr, dr = best(U, lo, hi, w); T = np.linspace(lo, hi, 7); reg = max(L.regret(U, (a, b), mu, d) for a in T for b in T); rr = max(L.regret(U, (a, b), mr, dr) for a in T for b in T) if mr is not None else None
        out.append(dict(lo=lo, hi=hi, q=q, design=v, worst_nominal=min(L.value(L.outcome(mu, (a, b), d), U, w) for a in T for b in T), regret=float(reg), robust=vr if mr is not None else None, robust_at_q=L.value(L.outcome(mr, (q, q), dr), U, w) if mr is not None else None, robust_regret=rr))
    return out
def unequal(g):
    o, c, m, s, ce, ne = g; U = scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), m, s]), m)); w = None if o == 'sum' else 'min'; E = max(((L.value(np.outer(x, y), U, w), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0]); out = []
    for q in ((.2, 0.), (0., .2), (.1, .1), (.15, .05), (.05, .15), (.2, .2)): v, ub, mu, d, k = L.Two(U, q, w).solve(EPS, 300, start=E); out.append(dict(q=q, opt=v, ub=ub))
    return out
def three_games(g): r = g.integers; return dict(uniform=lambda: [g.random((3, 3, 3)) for _ in range(3)], integer=lambda: [r(0, 4, (3, 3, 3)).astype(float) for _ in range(3)], covariant=lambda: list(np.moveaxis(g.multivariate_normal(np.zeros(3), .5 * np.eye(3) + .5, (3, 3, 3)), -1, 0)), opposed=lambda: list(np.moveaxis(g.multivariate_normal(np.zeros(3), 1.4 * np.eye(3) - .4, (3, 3, 3)), -1, 0)))
sc = lambda U: [(u - u.min()) / (u.max() - u.min()) for u in U]
def three(k):
    c, s = k; g = np.random.default_rng([77, s]); U = sc(three_games(g)[c]()); out = []
    for o, w in (('sum', None), ('min', 'min')):
        ne = pure_nash(U, w); ce = L.ce(U, w)[1] if ne is not None else None
        if ne is None or ce - ne < .02: out.append(dict(obj=o, gap=False, pure=ne is not None)); continue
        for q in (.01, .05, .1, .2, .3): v, mu, d = best(U, q, q, w, f=lambda U, a, b, d, w: L.fixed(U, (a,) * 3, d, w)); out.append(dict(obj=o, gap=True, q=q, ce=ce, nash=ne, w=max(v, ne)))
    return out
def large(k):
    c, m, s = k; U = scale(CLASSES[c](np.random.default_rng([99, m, s]), m)); ne = pure_nash(U, 'min'); ce = L.ce(U, 'min')[1] if ne is not None else None
    if ne is None or ce - ne < .02: return [dict(gap=False, pure=ne is not None)]
    out = []
    for q in (.05, .1, .2): t = time.time(); v, mu, d = best(U, q, q, 'min', f=lambda U, a, b, d, w: L.fixed(U, (a, b), d, w)); out.append(dict(gap=True, q=q, ce=ce, nash=ne, w=max(v, ne), t=time.time() - t))
    return out
def joint(U, q, rho, d, w):
    """best mu for fixed defaults when the losses are correlated. A player who has a message meets an opponent without one with probability r1, a player without a message with probability r0"""
    b = q * q + rho * q * (1 - q); r1, r0 = (q - b) / (1 - q), b / q; sh = U[0].shape; A = []
    for i in range(2):
        for a in range(sh[i]):
            for c in range(sh[i]):
                if a == c: continue
                G = np.repeat(np.expand_dims(np.take(U[i], c, i) - np.take(U[i], a, i), i), sh[i], i); M = np.zeros(sh); ix = [slice(None)] * 2; ix[i] = a; M[tuple(ix)] = L.eff(G, (r1, r1), d, keep=(i,))[tuple(ix)]; A.append(M.ravel())
                if d[i][a] > 1e-7: A.append(L.eff(G, (r0, r0), d, keep=(i,)).ravel())
    x, v = L.maxmin([((1 - 2 * q + b) * o + (q - b) * (L.eff(o, (1, 0), d) + L.eff(o, (0, 1), d)) + b * L.eff(o, (1, 1), d)).ravel() for o in L.objective(U, w)], np.array(A), np.zeros(len(A)), np.ones((1, U[0].size)), [1], (0, None)); return (None if x is None else x.reshape(sh)), v
def together(g):
    o, c, m, s, ce, ne = g; U = scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), m, s]), m)); w = None if o == 'sum' else 'min'; D = list(pures(U)) + [list(e) for e in equilibria(*U) if max(e[0].max(), e[1].max()) < 1 - 1e-6 or min(e[0].max(), e[1].max()) < 1 - 1e-6]; out = []
    for q in (.1, .3):
        for rho in (0., .25, .5, .75, 1.): v = max(joint(U, q, rho, d, w)[1] for d in D); out.append(dict(q=q, rho=rho, w=float(v)))
        assert abs(max(L.fixed(U, (q, q), d, w)[1] for d in D) - out[-5]['w']) < 1e-7 and out[-1]['w'] >= (1 - q) * ce + q * ne - 1e-6      # independent case agrees with the other program; lower bound for common losses
        if o == 'sum': assert abs(out[-1]['w'] - (1 - q) * ce - q * ne) < 1e-6
    return out
if __name__ == '__main__':
    nm, p, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); J = dict(unknown=games, unequal=lambda: [g for _, G in itertools.groupby([g for g in games() if g[2] <= 4], key=lambda g: g[:3]) for g in list(G)[:6]], together=lambda: [g for _, G in itertools.groupby([g for g in games() if g[2] <= 4], key=lambda g: g[:3]) for g in list(G)[:6]], three=lambda: [(c, s) for s in range(200) for c in ('uniform', 'integer', 'covariant', 'opposed')], large=lambda: [(c, m, s) for m in (5, 8, 10, 12, 15) for c in ('uniform', 'chicken', 'hawkdove') for s in range(12 if m <= 10 else 6)])[nm]()[p::P]; t0 = time.time()
    with open(f'{R}/results/more_{nm}_{p}.jsonl', 'w') as f:
        for j in J:
            for r in globals()[nm](j): f.write(json.dumps(dict(game=list(j), **r)) + '\n')
            f.flush()
    print(nm, p, len(J), 'games', round(time.time() - t0), 's', flush=True)
