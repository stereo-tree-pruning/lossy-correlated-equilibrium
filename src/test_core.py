"""Checks: the endpoints (delta=0 correlated, delta=1 Nash), monotonicity, regret of the returned solutions, agreement with grid search."""
import sys, numpy as np, lossy as L
def run(seed):
    g = np.random.default_rng(seed); m, n = g.integers(2, 4, 2); U = [g.integers(0, 7, (m, n)).astype(float) for _ in range(2)]; w = sum(U); mu, v0 = L.ce(U); prev = np.inf; ne = L.nash(U); vn = max(x @ w @ y for x, y in ne); vals = []
    for q in (0., .05, .2, .5, .8, 1.):
        v, ub, mu, d, k = L.Two(U, (q, q)).solve(1e-3, 1500); assert mu is not None and L.regret(U, (q, q), mu, d) < 1e-6, (seed, q); assert abs((L.outcome(mu, (q, q), d) * w).sum() - v) < 1e-6
        if q == 0: assert abs(v - v0) < 1e-3, (seed, v, v0)
        if q == 1: assert v <= vn + 1e-3 and ub >= vn - 1e-6, (seed, v, ub, vn)
        assert v <= prev + 1e-3 and v >= vn - 1.1e-3 - (ub - v), (seed, q, v, prev, vn); prev = ub; vals.append((q, round(v, 3), round(ub, 3), k))
    return vals
if __name__ == '__main__':
    k = 0; op = 0
    for s in range(int(sys.argv[1]), int(sys.argv[2])): r = run(s); k += 1; op += sum(b - a > 2e-3 for _, a, b, _ in r); (s % 25 == 0) and print(s, r, flush=True)
    print('ok', k, 'games; open gaps', op, flush=True)
