"""The clique reduction on small graphs: omega >= H gives welfare 2; welfare 2 implies omega >= q (H - 1)."""
import sys, itertools, numpy as np, lossy as L
def game(N, E, H, beta=None):
    beta = N + 1. if beta is None else beta; adj = np.zeros((N, N), bool)
    for u, v in E: adj[u, v] = adj[v, u] = True
    U1 = np.zeros((N, 2 * N)); U2 = np.zeros((N, 2 * N)); h = beta * (H - 2) + H
    for u in range(N):
        for v in range(N):
            if u == v: U1[u, v], U2[u, v] = 1 + beta, 1 - beta
            elif adj[u, v]: U1[u, v] = U2[u, v] = 1
            else: U1[u, v], U2[u, v] = 0, -beta
            U1[u, N + v], U2[u, N + v] = (-h, h) if u == v else (0, -beta)
    return [U1, U2]
def cliques(N, E):
    S = {frozenset(e) for e in E}; return [c for k in range(1, N + 1) for c in itertools.combinations(range(N), k) if all(frozenset(p) in S for p in itertools.combinations(c, 2))]
def run(seed):
    g = np.random.default_rng(seed); N = 4; E = [e for e in itertools.combinations(range(N), 2) if g.random() < .6]; C = cliques(N, E); om = max(map(len, C)); out = []
    for H in (3, 4):
        U = game(N, E, H); q = float(g.choice([.3, .6, .9, 1.])); one = bool(g.integers(2)); Q = (q, 0. if one else q); top = L.ce(U)[1]; assert top <= 2 + 1e-7
        if om >= H:
            c = max((c for c in C if len(c) >= H and not any(set(c) < set(b) for b in C)), key=len); x = np.zeros(N); x[list(c)] = 1 / len(c); y = np.append(x, np.zeros(N)); mu = np.outer(x, y)
            assert L.regret(U, Q, mu, [x, y]) < 1e-9 and abs((L.outcome(mu, Q, [x, y]) * sum(U)).sum() - 2) < 1e-9; out.append('yes')
        else:
            v, ub, mu, d, k = L.Two(U, Q).solve(1e-3, 400)
            if om < q * (H - 1): assert ub < 2 - 1e-4, (seed, H, Q, om, v, ub); out.append('no')
            else: out.append('gap')
    return out
if __name__ == '__main__':
    from collections import Counter
    c = Counter(); [c.update(run(s)) for s in range(int(sys.argv[1]), int(sys.argv[2]))]; print('hard', dict(c))
