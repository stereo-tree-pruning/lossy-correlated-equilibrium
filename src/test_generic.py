"""the theorem on almost all games. (1) Condition (O) equals the incentive constraints of the perturbed game U^{q,d}: direct expectation over losses, 2 and 3 players.
(2) Random games with continuous payoffs and a gain from correlation: share of the gain that is lost at small loss rates."""
import sys, itertools, numpy as np, lossy as L
from exp_t3 import equilibria
def perturbed(U, q, d, i):
    n = U.ndim; V = np.zeros_like(U); ot = [j for j in range(n) if j != i]
    for S in itertools.product((0, 1), repeat=n - 1):
        T, p = U, 1.
        for j, l in zip(ot, S):
            p *= q[j] if l else 1 - q[j]
            if l: T = np.broadcast_to(np.expand_dims(np.tensordot(T, d[j], (j, 0)), j), U.shape)
        V = V + p * T
    return V
def one(g, m):
    n = len(m); U = [g.random(m) for _ in range(n)]; q = g.random(n); d = [g.dirichlet(np.ones(k)) for k in m]; mu = g.dirichlet(np.ones(int(np.prod(m)))).reshape(m); worst = 0
    for i in range(n):
        V = perturbed(U[i], q, d, i); ot = [j for j in range(n) if j != i]
        for a, b in itertools.product(range(m[i]), repeat=2):
            x = ((np.take(V, b, i) - np.take(V, a, i)) * np.take(mu, a, i)).sum(); y = 0.
            for c in itertools.product(*(range(m[j]) for j in ot)):      # recommended actions of the others
                for e in itertools.product(*(range(m[j]) for j in ot)):  # actions that they play
                    p = np.prod([(1 - q[j]) * (e[k] == c[k]) + q[j] * d[j][e[k]] for k, j in enumerate(ot)]); f = lambda z, h: tuple(np.insert(np.array(h), i, z)); y += mu[f(a, c)] * p * (U[i][f(b, e)] - U[i][f(a, e)])
            worst = max(worst, abs(x - y))
        assert abs(V - U[i]).max() <= sum(q[j] for j in ot) * (U[i].max() - U[i].min()) + 1e-12
    return worst
if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2]); w = max(one(np.random.default_rng(s), (3, 4) if s % 2 else (2, 3, 2)) for s in range(a, b)); print('condition (O) against the perturbed game,', b - a, 'games, largest difference', w); assert w < 1e-12
    R = {1e-2: [], 1e-3: [], 1e-4: []}
    for s in range(a, b):
        U = list(np.random.default_rng([99, s]).random((2, 3, 3)) * 3); w0 = L.ce(U, 'min')[1]; ne = max(((L.value(np.outer(x, y), U, 'min'), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0])
        if ne[0] > w0 - .1: continue
        for q in R: R[q].append((w0 - L.Two(U, (q, q), 'min').solve(1e-5, 60, start=ne)[0]) / (w0 - ne[0]))
    print({q: (len(v), 'median lost %.5f' % np.median(v), 'largest %.4f' % max(v)) for q, v in R.items() if v})
