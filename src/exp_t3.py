"""Main experiment: optimal welfare against the loss rate and comparison of the methods. One JSON line per game and loss rate."""
import sys, os, json, time, itertools, numpy as np, lossy as L
from games import CLASSES, scale
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); Q = (0., .01, .05, .1, .2, .3, .5); EPS = 2e-3
def equilibria(A, B, tol=1e-9):
    """equilibria with equal-size supports; support enumeration by LP if there is none"""
    m, n = A.shape; out = []
    for k in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                M = np.zeros((k + 1, k + 1)); M[:k, :k] = A[np.ix_(I, J)]; M[:k, k] = -1; M[k, :k] = 1; r = np.zeros(k + 1); r[k] = 1; N = np.zeros((k + 1, k + 1)); N[:k, :k] = B[np.ix_(I, J)].T; N[:k, k] = -1; N[k, :k] = 1
                try: y = np.linalg.solve(M, r); x = np.linalg.solve(N, r)
                except np.linalg.LinAlgError: continue
                if y[:k].min() < -tol or x[:k].min() < -tol: continue
                X = np.zeros(m); X[list(I)] = np.maximum(x[:k], 0); Y = np.zeros(n); Y[list(J)] = np.maximum(y[:k], 0)
                if (A @ Y).max() <= y[k] + 1e-7 and (X @ B).max() <= x[k] + 1e-7: out.append((X / X.sum(), Y / Y.sum()))
    return out or L.nash([A, B])
def lost_equilibrium(U, q, mu, w):
    """mutual best responses of the players without a message for fixed mu; the best one for the objective"""
    p, r = mu.sum(1), mu.sum(0); A = (1 - q[1]) * (U[0] @ r)[:, None] + q[1] * U[0]; B = (1 - q[0]) * (p @ U[1])[None] + q[0] * U[1]; N = equilibria(A, B); return max(N, key=lambda n: L.value(L.outcome(mu, q, n), U, w))
def slack(U, g, w):
    """best CE whose recommended actions beat every deviation by g (conditional on the message)"""
    V = [u.copy() for u in U]; m, n = U[0].shape; A = []
    for i in range(2):
        for a in range((m, n)[i]):
            for b in range((m, n)[i]):
                if a != b: M = np.zeros((m, n)); ix = (a, slice(None)) if i == 0 else (slice(None), a); jx = (b, slice(None)) if i == 0 else (slice(None), b); M[ix] = U[i][jx] - U[i][ix] + g; A.append(M.ravel())
    x, v = L.maxmin([o.ravel() for o in L.objective(U, w)], np.array(A), np.zeros(len(A)), np.ones((1, m * n)), [1], (0, None)); return None if x is None else x.reshape(m, n)
def play(U, q, mu, d, w): return L.value(L.outcome(mu, q, d), U, w), float(L.regret(U, q, mu, d))
def methods(U, q, budget, obj, ne):
    o = {}; Qv = (q, q); t = time.time(); B = L.Two(U, Qv, obj); v, ub, mu, d, k = B.solve(EPS, budget, start=ne); o['opt'] = dict(w=v, ub=ub, nodes=k, root=B.root, t=time.time() - t, r=play(U, Qv, mu, d, obj)[1], mixed=bool(max(x.max() for x in d) < 1 - 1e-6 or min(x.max() for x in d) < 1 - 1e-6))
    m, n = U[0].shape; t = time.time(); b = max((L.fixed(U, Qv, [np.eye(m)[i], np.eye(n)[j]], obj)[1] for i in range(m) for j in range(n))); o['pure'] = dict(w=float(b), t=time.time() - t)
    t = time.time(); mu, _ = L.ce(U, obj); d = lost_equilibrium(U, Qv, mu, obj); w, r = play(U, Qv, mu, d, obj); o['ignore'] = dict(w=w, r=r, t=time.time() - t)
    t = time.time(); mu = slack(U, q, obj); o['margin'] = dict(w=None, t=time.time() - t)
    if mu is not None: d = lost_equilibrium(U, Qv, mu, obj); w, r = play(U, Qv, mu, d, obj); o['margin'].update(w=w, r=r)
    return o
if __name__ == '__main__':
    out, part, parts, sizes, per = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(',')], int(sys.argv[5]); J = [(o, c, m) for m in sizes for c in CLASSES for o in ('sum', 'min')][part::parts]
    with open(f'{R}/results/{out}_{part}.jsonl', 'w') as f:
        for o, c, m in J:
            obj = None if o == 'sum' else 'min'; got = gap = 0; t0 = time.time(); T = 100
            for s in range(T):
                g = np.random.default_rng([list(CLASSES).index(c), m, s]); U = scale(CLASSES[c](g, m)); w0 = L.ce(U, obj)[1]; pn = [min(W[i, j] for W in L.objective(U, obj)) for i in range(m) for j in range(m) if U[0][i, j] >= U[0][:, j].max() - 1e-9 and U[1][i, j] >= U[1][i].max() - 1e-9]
                if pn and max(pn) > w0 - .02: continue
                ne = max(((L.value(np.outer(x, y), U, obj), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0])
                if ne[0] > w0 - .02: continue
                b = L.Two(U, (1., 1.), obj).solve(EPS, 150, start=ne)
                if w0 - b[1] < .02: continue
                gap += 1
                if got == per: continue
                got += 1
                for q in Q: f.write(json.dumps(dict(obj=o, cls=c, m=m, seed=s, q=q, ce=w0, nash=b[0], nash_ub=b[1], **methods(U, q, 400, obj, ne))) + '\n'); f.flush()
            f.write(json.dumps(dict(obj=o, cls=c, m=m, tries=T, gap=gap, got=got, summary=1)) + '\n'); f.flush(); print(o, c, m, 'gap', gap, 'of', T, round(time.time() - t0), 's', flush=True)
