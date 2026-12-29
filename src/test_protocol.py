"""Machine checks of the statements on what the mediator knows and on acknowledgements.   usage: test_protocol.py know | chain | bounded SEED | tight
know   : the coupling of the theorem reproduces the best correlated equilibrium exactly and is an equilibrium (random games with 2 and 3 players); the program of informed.py is checked by explicit enumeration of what every player knows
chain  : the automatic exchange of messages is an equilibrium with total payoff 3 in the game with twins for q <= (1-b)/(2-b), and not beyond
bounded: random protocols with a bounded number of messages, each lost with a positive probability: exhaustive search for an equilibrium in which some original action is played
tight  : the 2x2 game whose value falls by a constant at a loss rate proportional to its slack"""
import sys, itertools, numpy as np, lossy as L
def twins(b):
    A = np.array([[2., 1, 0], [0, 2, 1], [1, 0, 2]]); B = np.array([[1., 2, 0], [0, 1, 2], [2, 0, 1]]); S = A > 0; U = [np.zeros((6, 6)), np.zeros((6, 6))]
    for i in range(3):
        for j in range(3):
            U[0][i, j], U[1][i, j] = A[i, j], B[i, j]; U[0][i + 3, j] = A[i, j] + b * (not S[i, j]); U[1][i, j + 3] = B[i, j] + b * (not S[i, j]); U[0][i + 3, j + 3] = U[1][i + 3, j + 3] = b
    return U
def know():
    g = np.random.default_rng(0); used = 0
    for t in range(600):
        n = 2 + t % 2; sh = tuple(g.integers(2, 4, n)); U = [g.random(sh) if t % 3 else g.integers(0, 4, sh).astype(float) for _ in range(n)]; mu, v = L.ce(U, [None, 'min'][t % 2 if t % 5 else 0]); mu = np.maximum(mu, 0); mu /= mu.sum(); a0 = np.unravel_index(mu.argmax(), sh); p = mu.max(); q = g.dirichlet(np.ones(n)) * p * g.uniform(.2, 1); T = {}   # T[K] = joint law of (K, a)
        pr = lambda K: np.prod([q[i] if i in K else 1 - q[i] for i in range(n)])
        for i in range(n):
            ix = [slice(None)] * n; ix[i] = a0[i]; m = np.zeros(sh); m[tuple(ix)] = q[i] * mu[tuple(ix)] / mu[tuple(ix)].sum(); m[a0] -= q[i] - pr({i}); T[frozenset([i])] = m
        for r in range(2, n + 1):
            for K in itertools.combinations(range(n), r): m = np.zeros(sh); m[a0] = pr(K); T[frozenset(K)] = m
        T[frozenset()] = mu - sum(T.values())
        for K, m in T.items(): assert m.min() > -1e-9 and abs(m.sum() - pr(K)) < 1e-9
        assert np.allclose(sum(T.values()), mu)
        for i in range(n):       # information of player i: nothing (i in K), or the recommendation
            for own in (True, False):
                J = sum(m for K, m in T.items() if (i in K) == own)
                for a in range(sh[i]):
                    x = np.take(J, a, i); assert not own or a == a0[i] or x.sum() < 1e-12
                    for b in range(sh[i]): assert (x * (np.take(U[i], b, i) - np.take(U[i], a, i))).sum() < 1e-7
        used += 1
    from informed import informed; from games import CLASSES, scale; k = 0
    for c in ('uniform', 'chicken', 'cycle', 'integer'):      # lower bound of the program against the theorem: whenever 2q <= largest cell, the value is that of the best correlated equilibrium
        for s in range(12):
            U = scale(CLASSES[c](np.random.default_rng([99, s]), 3)); mu, v = L.ce(U, 'min'); q = float(mu.max()) / 2; w = max(informed(U, q, i, j, 'min') for i in range(3) for j in range(3)); assert abs(w - v) < 1e-6, (w, v); k += 1
    print('coupling exact in', used, 'random games; program agrees with the theorem in', k, 'games')
def chain():
    for b in (.01, .2, .49):
        U = twins(b); lim = (1 - b) / (2 - b)
        for q, ok in ((.001, 1), (.1, 1), (1 / 3, 1), (lim - 1e-6, 1), (lim + 1e-3, 0), (.5, 0)):
            K = 40000 if q < .01 else 3000; P = q * (1 - q) ** np.arange(K); rows = lambda k: (-((k + 0) // 2)) % 3; cols = lambda k: (1 - (k + 1) // 2) % 3   # player 1 has received k // 2 messages, player 2 (k + 1) // 2
            r = rows(np.arange(K)); c = cols(np.arange(K)); good = True; assert min((U[0] + U[1])[r[k], c[k]] for k in range(12)) == 3
            for i, typ in ((0, np.arange(K) // 2), (1, (np.arange(K) + 1) // 2)):
                for t in range(min(60, K // 2 - 2)):
                    ks = np.flatnonzero(typ == t); pay = [sum(P[k] * (U[0][a, c[k]] if i == 0 else U[1][r[k], a]) for k in ks) for a in range(6)]; own = (r if i == 0 else c)[ks[0]]; good &= pay[own] >= max(pay) - 1e-15
            assert good == bool(ok), (b, q)
    print('automatic exchange: equilibrium with total payoff 3 exactly up to q = (1-b)/(2-b)')
def bounded(seed):
    """slots with a fixed sender and receiver among mediator 0, players 1 and 2; contents are random functions of what the sender knows; the mediator also draws a random number"""
    g = np.random.default_rng(seed); b = .2; U = twins(b); S = U[0][:3, :3] > 0; done = big = skip = 0
    for _ in range(400):
        R = int(g.integers(2, 5)); T = int(g.integers(2, 6)); pr = g.dirichlet(np.ones(R)); q = g.uniform(.02, .6, T); slots = [tuple(g.permutation(3)[:2]) if g.random() < .6 else (0, int(g.integers(1, 3))) for _ in range(T)]; f = {}; states = {}
        for r in range(R):
            for D in itertools.product((0, 1), repeat=T):
                h = [(r,), (), ()]; p = pr[r]
                for s, (u, v) in enumerate(slots):
                    p *= 1 - q[s] if D[s] else q[s]
                    if D[s]: x = f.setdefault((s, h[u]), int(g.integers(0, 3))); h[v] = h[v] + ((s, x),)
                states[h[1], h[2]] = states.get((h[1], h[2]), 0) + p
        X = sorted({a for a, _ in states}); Y = sorted({a for _, a in states}); P = np.zeros((len(X), len(Y)))
        for (a, c), p in states.items(): P[X.index(a), Y.index(c)] += p
        if len(X) + len(Y) > 18: skip += 1; continue
        big = max(big, len(X) + len(Y)); nb = [[np.flatnonzero(P[i]) for i in range(len(X))], [np.flatnonzero(P[:, j]) for j in range(len(Y))]]; order = [(0, 0)]; seen = {(0, 0)}
        for (s, i) in order:
            for j in nb[s][i]:
                if (1 - s, j) not in seen: seen.add((1 - s, j)); order.append((1 - s, j))
        assert len(order) == len(X) + len(Y)          # the graph of types is connected
        act = [np.full(len(X), -1), np.full(len(Y), -1)]; found = [0]; count = [0]; st = sys.getrecursionlimit(); sys.setrecursionlimit(max(st, 5000))
        def best(s, i):
            p = P[i] if s == 0 else P[:, i]; o = act[1 - s]; js = nb[s][i]
            if (o[js] < 0).any(): return True
            pay = [sum(p[j] * (U[0][a, o[j]] if s == 0 else U[1][o[j], a]) for j in js) for a in range(6)]; return pay[act[s][i]] >= max(pay) - 1e-12
        def go(k):       # by Step 1 every type plays an original and all pairs of types that can meet play cells of the cycle
            count[0] += 1
            if k == len(order): found[0] += 1; return
            s, i = order[k]
            for a in range(3):
                if all(act[1 - s][j] < 0 or (S[a, act[1 - s][j]] if s == 0 else S[act[1 - s][j], a]) for j in nb[s][i]):
                    act[s][i] = a
                    if best(s, i) and all(best(1 - s, j) for j in nb[s][i]): go(k + 1)
                    act[s][i] = -1
        go(0); assert not found[0]; done += 1
    print('seed', seed, done, 'random protocols, up to', big, 'types: no equilibrium with an original action; not searched because of more than 18 types:', skip)
def tight():
    for e in (.2, .1, .05, .02, .01):
        U = [np.array([[1., 1], [0, 2]]), np.array([[2., 1], [0, e]])]; w0 = L.ce(U, 'min')[1]; assert abs(w0 - (4 - e) / (3 - e)) < 1e-9; th = e / (1 + e); o = []
        for q in (th * .98, th * 1.02): v, ub, *_ = L.Two(U, (q, 0.), 'min').solve(1e-4, 4000); o += [v, ub]
        assert o[3] <= 1 + 2 * e + 1e-3; print(f'slack {e}: value without loss {w0:.4f}; just below q1 = {th:.4f}: {o[0]:.4f} (bound {o[1]:.4f}), just above: {o[2]:.4f} (bound {o[3]:.4f})')
if __name__ == '__main__': a = sys.argv[1:]; dict(know=know, chain=chain, bounded=lambda: bounded(int(a[1])), tight=tight)[a[0]]()
