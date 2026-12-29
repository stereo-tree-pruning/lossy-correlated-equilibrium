"""Complete enumeration of small games with integer payoffs 0..R: which of them jump at zero loss?
Every two-player game of size m x n with payoffs 0..R, one representative per class under renaming the actions (and, if m = n, the players), weighted by the size of its class. Payoffs are scaled to 0..3 and gain and jump are
defined as in find_jump.py: the best correlated equilibrium beats the best Nash equilibrium by at least .03, and a loss probability of 1e-4 costs more than 5% of the gain (upper bound of Algorithm 1).
usage: exp_enum.py m n R sum|min part parts   -> one JSON line with counts; the games that jump go to results/enum_*.json"""
import sys, os, json, itertools, numpy as np, lossy as L
m, n, R, ob, part, parts = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]); obj = None if ob == 'sum' else 'min'; N = 2 * m * n; B = R + 1
def classes():
    """representatives (as digit arrays) and class sizes, computed on codes in base R + 1"""
    c = np.arange(B ** N, dtype=np.int64); D = np.stack([(c // B ** k % B).astype(np.int8) for k in range(N)], 1); I = np.arange(N).reshape(2, m, n); P = B ** np.arange(N, dtype=np.int64); best = c.copy(); S = []
    for r in itertools.permutations(range(m)):
        for k in itertools.permutations(range(n)):
            J = I[:, r][:, :, k]; S.append(J.ravel())
            if m == n: S.append(np.stack([J[1].T, J[0].T]).ravel())
    for s in S: np.minimum(best, D[:, s] @ P, out=best)
    u, w = np.unique(best, return_counts=True); return D[u].reshape(-1, 2, m, n), w
def ties(U): return bool((np.diff(np.sort(U[0], 0), axis=0) == 0).any() or (np.diff(np.sort(U[1], 1), axis=1) == 0).any())
G, w = classes(); tot = dict(classes=0, games=0, gain=0, gain_c=0, jump=0, jump_c=0, noties=0, noties_gain=0, noties_jump=0, open=0); J = []; assert w.sum() == B ** N
for g, k in list(zip(G, w.tolist()))[part::parts]:
    U = [x.astype(float) * 3 / R for x in g]; t = not ties(g); tot['classes'] += 1; tot['games'] += k; tot['noties'] += k * t; w0 = L.ce(U, obj)[1]
    pure = [min(W[i, j] for W in L.objective(U, obj)) for i in range(m) for j in range(n) if U[0][i, j] >= U[0][:, j].max() - 1e-9 and U[1][i, j] >= U[1][i].max() - 1e-9]
    if pure and max(pure) > w0 - .03: continue
    ne = max(((L.value(np.outer(x, y), U, obj), np.outer(x, y), [x, y]) for x, y in L.nash(U)), key=lambda z: z[0], default=None)
    if ne is None: tot['open'] += k; continue
    if ne[0] > w0 - .03: continue
    tot['gain'] += k; tot['gain_c'] += 1; tot['noties_gain'] += k * t; v, ub, *_ = L.Two(U, (1e-4, 1e-4), obj).solve(2e-3, 60, start=ne); d = (w0 - ub) / (w0 - ne[0])
    if d > .05: tot['jump'] += k; tot['jump_c'] += 1; tot['noties_jump'] += k * t; J.append(dict(U=g.tolist(), size=k, lost=round(d, 3), ce=round(w0, 4), ub=round(ub, 4), ne=round(ne[0], 4)))
    elif (w0 - v) / (w0 - ne[0]) > .05: tot['open'] += k
print(json.dumps(tot)); json.dump(dict(tot=tot, jump=J), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', f'enum_{m}{n}{R}_{ob}_{part}.json'), 'w'))
