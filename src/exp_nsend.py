"""n senders share one channel: go or wait. A sender who goes alone gets 1, waiting gives 0, and if two or more go each of them gets -L. The mediator picks one sender uniformly and tells the others to wait; every message is lost with probability q.
wait by default: equilibrium iff q <= 1 - n / ((n - 1)(1 + L)), each sender then gets (1 - q) / n. go by default: equilibrium iff (1 + L)(1 - (1 - q)^(n - 1) / n) <= 1. In every Nash equilibrium the worst-off sender gets at most 0.
usage: exp_nsend.py      (all incentive conditions of random settings against the two formulas; the best pure defaults for small n against the wait design)"""
import itertools, json, os, numpy as np, lossy as Lo
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
def game(n, L):
    U = [np.zeros((2,) * n) for _ in range(n)]      # action 0 goes, action 1 waits
    for a in itertools.product((0, 1), repeat=n):
        k = a.count(0)
        for i in range(n):
            if a[i] == 0: U[i][a] = 1. if k == 1 else -L
    return U
def pick(n):
    M = np.zeros((2,) * n)
    for i in range(n): M[tuple(0 if j == i else 1 for j in range(n))] = 1 / n
    return M
wait = lambda n, L, q: q <= 1 - n / ((n - 1) * (1 + L)) + 1e-12
go = lambda n, L, q: (1 + L) * (1 - (1 - q) ** (n - 1) / n) <= 1 + 1e-12
if __name__ == '__main__':
    g = np.random.default_rng(0); bad = {n: 0 for n in range(2, 7)}; hit = {n: [0, 0] for n in bad}; val = 0.; N = 2000
    for n in bad:
        for _ in range(N):
            L, q = 10 ** g.uniform(-1.5, 1), g.uniform(.001, .999); U = game(n, L); M = pick(n)
            for z, (d, f) in enumerate(((np.array([0., 1]), wait), (np.array([1., 0]), go))):
                e = Lo.regret(U, (q,) * n, M, [d] * n) <= 1e-9; bad[n] += int(e != f(n, L, q)); hit[n][z] += int(e)
                if e and z == 0: val = max(val, abs(Lo.value(Lo.outcome(M, (q,) * n, [d] * n), U, 'min') - (1 - q) / n))
    print('settings per n', N, 'disagreements', bad, 'equilibria (wait, go)', hit, 'largest error of (1-q)/n', val)
    out = []
    for n in (3, 4):
        for L in (.3, .5, 1, 2, 5):
            for q in (.01, .1, .3, .5):
                U = game(n, L); b = max(((Lo.fixed(U, (q,) * n, d, 'min')[1], [int(x[0]) for x in d]) for d in itertools.product(*[[np.array([1., 0]), np.array([0., 1])]] * n)), key=lambda t: t[0]); w = bool(wait(n, L, q)); out.append(dict(n=n, L=L, q=q, best_pure=float(b[0]), defaults=b[1], wait=w, value=(1 - q) / n if w else None)); assert not w or b[0] >= (1 - q) / n - 1e-7
                print(out[-1], flush=True)
    s = [o for o in out if o['wait']]; print('settings with the wait equilibrium', len(s), 'of', len(out), '; best pure defaults better by at most', max(o['best_pure'] - o['value'] for o in s)); json.dump(dict(checked=N, disagreements=sum(bad.values()), equilibria=hit, grid=out), open(os.path.join(R, 'nsend.json'), 'w'), indent=1)
