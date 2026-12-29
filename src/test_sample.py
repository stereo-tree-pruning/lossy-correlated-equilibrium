"""the proposition on the approximation scheme: replace optimal mixed defaults by the empirical distribution of k draws and solve the LP with slack eps. usage: test_sample.py SEED GAMES Q; the stored check used 1 6 .6"""
import sys, numpy as np, lossy as L
from games import CLASSES, scale
q = (float(sys.argv[3]),) * 2; rows = []; g = np.random.default_rng(int(sys.argv[1]))
for s in range(int(sys.argv[2])):
    U = scale(CLASSES['cycle'](np.random.default_rng([7, int(sys.argv[1]), s]), 4)); v, ub, mu, d, _ = L.Two(U, q).solve(2e-3, 120)
    if d is None: print('game', s, 'left out: no equilibrium found in 120 nodes'); continue
    if min(x.max() for x in d) > .98: continue
    for k in (5, 20, 80):
        for e in (.05, .1):
            ok = []
            for _ in range(8):
                dd = [g.multinomial(k, x / x.sum()) / k for x in d]; V = L.outcome(mu, q, dd); gain = 0
                for i in range(2):
                    for a in range(4):
                        for b in range(4):
                            t = np.repeat(np.expand_dims(np.take(U[i], b, i) - np.take(U[i], a, i), i), 4, i); t = L.eff(t, q, dd, keep=(i,)); P = np.take(mu, a, i).sum()
                            if P > 1e-9: gain = max(gain, (np.take(mu, a, i) * np.take(t, a, i)).sum() / P)
                            if dd[i][a] > 0: gain = max(gain, (mu * t).sum())
                ok.append(gain <= e and (V * sum(U)).sum() >= v - 2 * e)
            rows.append((k, e, np.mean(ok) > 0, np.mean(ok)))
for k in (5, 20, 80):
    for e in (.05, .1): r = [x for x in rows if x[0] == k and x[1] == e]; r and print('k', k, 'eps', e, 'games', len(r), 'some sample works', sum(x[2] for x in r), 'share of samples', round(float(np.mean([x[3] for x in r])), 2))
