"""Correlated equilibria whose recommendations can be lost.

The mediator draws a ~ mu and sends a_i to player i; the message of player i is lost with probability q[i], independently.
A player without a message plays the default d_i. (mu, d) is a lossy CE if obeying and playing the default are both best responses.
"""
import itertools, heapq, numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
TOL = 1e-9
LP_LOG = {}       # outcomes of all linear programs of this process: (attempt, status) -> count
def lp(c, A, b, Ae, be, bounds):
    """x, maximum; None, -inf only if the program is infeasible. If the solver stops for another reason (time limit, numerical trouble) it is called again with other settings; if none works, an error is raised, so that no box is discarded by mistake."""
    for i, (m, tol, limit, pre) in enumerate((('highs', 1e-10, 5., True), ('highs-ds', 1e-9, 5., True), ('highs-ipm', 1e-9, 20., True), ('highs', 1e-7, 60., True), ('highs', 1e-9, 60., False))):
        r = linprog(c, A_ub=A, b_ub=b, A_eq=Ae, b_eq=be, bounds=bounds, method=m, options=dict(presolve=pre, primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol, time_limit=limit)); LP_LOG[i, r.status] = LP_LOG.get((i, r.status), 0) + 1
        if r.status == 0: return r.x, -r.fun
        if r.status == 2: return None, -np.inf
    raise RuntimeError(f'linear program not solved: {r.message}')
def objective(U, w):
    """w: None = welfare, 'min' = payoff of the worse-off player, or an array; returns the list whose minimum expectation is maximised"""
    return [sum(U)] if w is None else list(U) if isinstance(w, str) else [w]
def value(P, U, w=None): return min(float((P * o).sum()) for o in objective(U, w))
def maxmin(rows, A, b, Ae, be, bounds):
    """maximise min_k rows[k] x; returns x, value"""
    n = Ae.shape[1]
    if len(rows) == 1: return lp(-rows[0], A, b, Ae, be, bounds)
    M = np.column_stack([-np.array(rows), np.ones(len(rows))]); A2 = np.vstack([np.column_stack([A, np.zeros(len(A))]), M]) if A is not None else M; b2 = np.concatenate([b if b is not None else [], np.zeros(len(rows))]); c = np.zeros(n + 1); c[-1] = -1
    bd = ([bounds] * n if isinstance(bounds, tuple) else list(bounds)) + [(None, None)]; x, v = lp(c, A2, b2, np.column_stack([Ae, np.zeros(len(Ae))]), be, bd); return (None if x is None else x[:-1]), v
def ce(U, w=None):
    """Optimal correlated equilibrium. U: list of payoff arrays."""
    n = len(U); sh = U[0].shape; N = U[0].size; A = []
    for i in range(n):
        for a in range(sh[i]):
            for b in range(sh[i]):
                if a == b: continue
                M = np.zeros(sh); ix = [slice(None)] * n; ix[i] = a; jx = list(ix); jx[i] = b; M[tuple(ix)] = U[i][tuple(jx)] - U[i][tuple(ix)]; A.append(M.ravel())
    x, v = maxmin([o.ravel() for o in objective(U, w)], np.array(A), np.zeros(len(A)), np.ones((1, N)), [1], (0, None)); return (None if x is None else x.reshape(sh)), v
def strict_slack(U):
    """Largest g such that some mu satisfies every obedience constraint with slack g (0 if the CE polytope has no strict point)."""
    n = len(U); sh = U[0].shape; N = U[0].size; A = []
    for i in range(n):
        for a in range(sh[i]):
            for b in range(sh[i]):
                if a == b: continue
                M = np.zeros(sh); ix = [slice(None)] * n; ix[i] = a; jx = list(ix); jx[i] = b; M[tuple(ix)] = U[i][tuple(jx)] - U[i][tuple(ix)]; A.append(np.append(M.ravel(), 1.))
    c = np.zeros(N + 1); c[-1] = -1; x, v = lp(c, np.array(A), np.zeros(len(A)), np.append(np.ones(N), 0)[None], [1], [(0, None)] * N + [(None, None)]); return v, x[:-1].reshape(sh)
def mix(T, d, axis):
    """replace the action of player `axis` in payoff tensor T by an independent draw from d; keeps the axis (constant along it)"""
    M = np.tensordot(T, d, axes=(axis, 0)); return np.repeat(np.expand_dims(M, axis), T.shape[axis], axis)
def eff(T, q, d, keep=()):
    """expected tensor when every player j not in keep loses the message with probability q[j] and then draws from d[j]"""
    for j in range(T.ndim):
        if j not in keep and q[j] > 0: T = (1 - q[j]) * T + q[j] * mix(T, d[j], j)
    return T
def fixed(U, q, d, w=None, eps=0.):
    """Optimal lossy CE for fixed defaults d (a linear program in mu)."""
    n = len(U); sh = U[0].shape; A = []; b0 = []
    for i in range(n):
        for a in range(sh[i]):
            for b in range(sh[i]):
                if a == b: continue
                g = np.take(U[i], b, i) - np.take(U[i], a, i); G = np.repeat(np.expand_dims(g, i), sh[i], i); G = eff(G, q, d, keep=(i,))
                if q[i] < 1: M = np.zeros(sh); ix = [slice(None)] * n; ix[i] = a; M[tuple(ix)] = G[tuple(ix)]; A.append(M.ravel()); b0.append(eps)
                if q[i] > 0 and d[i][a] > 1e-7: A.append(G.ravel()); b0.append(eps)
    x, v = maxmin([eff(o, q, d).ravel() for o in objective(U, w)], np.array(A), np.array(b0), np.ones((1, U[0].size)), [1], (0, None)); return (None if x is None else x.reshape(sh)), v
def outcome(mu, q, d):
    """distribution of the played profile"""
    n = mu.ndim; P = mu
    for j in range(n): m = P.sum(j, keepdims=True); P = (1 - q[j]) * P + q[j] * m * d[j].reshape([-1 if k == j else 1 for k in range(n)])
    return P
def regret(U, q, mu, d):
    """largest gain of any player in any information set, weighted by its probability; 0 for a lossy CE"""
    n = mu.ndim; sh = mu.shape; r = 0.
    for i in range(n):
        for a in range(sh[i]):
            for b in range(sh[i]):
                g = np.take(U[i], b, i) - np.take(U[i], a, i); G = eff(np.repeat(np.expand_dims(g, i), sh[i], i), q, d, keep=(i,)); ix = [slice(None)] * n; ix[i] = a
                r = max(r, (1 - q[i]) * (mu[tuple(ix)] * G[tuple(ix)]).sum(), q[i] * d[i][a] * (mu * G).sum())
    return r
class Two:
    """Spatial branch and bound for two players: global optimum over mu and mixed defaults."""
    def __init__(s, U, q, w=None):
        s.U, s.q = U, q; m, n = s.m, s.n = U[0].shape; s.w = w; q1, q2 = q; N = m * n; s.N = N; k = np.arange(N).reshape(m, n); s.k = k
        # variables: mu, x1 = mu1 x d2, x2 = d1 x mu2, z = d1 x d2, d1, d2
        s.o = dict(mu=0, x1=N, x2=2 * N, z=3 * N, d1=4 * N, d2=4 * N + m); s.nv = 4 * N + m + n; A = []
        def row(): return np.zeros(s.nv)
        for a in range(m):
            for b in range(m):
                if a == b: continue
                g = U[0][b] - U[0][a]; r = row(); r[k[a]] += (1 - q2) * g; r[N + k[a]] += q2 * g; A.append(r); r = row(); r[2 * N + k[a]] += (1 - q2) * g; r[3 * N + k[a]] += q2 * g; A.append(r)
        for a in range(n):
            for b in range(n):
                if a == b: continue
                g = U[1][:, b] - U[1][:, a]; r = row(); r[k[:, a]] += (1 - q1) * g; r[2 * N + k[:, a]] += q1 * g; A.append(r); r = row(); r[N + k[:, a]] += (1 - q1) * g; r[3 * N + k[:, a]] += q1 * g; A.append(r)
        s.A = np.array(A); E = []; e = []
        r = row(); r[:N] = 1; E.append(r); e.append(1); r = row(); r[s.o['d1']:s.o['d1'] + m] = 1; E.append(r); e.append(1); r = row(); r[s.o['d2']:] = 1; E.append(r); e.append(1)
        for a in range(m):
            r = row(); r[N + k[a]] = 1; r[k[a]] -= 1; E.append(r); e.append(0)
            r = row(); r[2 * N + k[a]] = 1; r[s.o['d1'] + a] = -1; E.append(r); e.append(0); r = row(); r[3 * N + k[a]] = 1; r[s.o['d1'] + a] = -1; E.append(r); e.append(0)
        for a in range(n):
            r = row(); r[2 * N + k[:, a]] = 1; r[k[:, a]] -= 1; E.append(r); e.append(0)
            r = row(); r[N + k[:, a]] = 1; r[s.o['d2'] + a] = -1; E.append(r); e.append(0); r = row(); r[3 * N + k[:, a]] = 1; r[s.o['d2'] + a] = -1; E.append(r); e.append(0)
        s.E, s.e = np.array(E), np.array(e, float); s.c = [np.concatenate([(1 - q1) * (1 - q2) * W, (1 - q1) * q2 * W, q1 * (1 - q2) * W, q1 * q2 * W, np.zeros(m + n)]) for W in (o.ravel() for o in objective(U, w))]
    def relax(s, lo, hi):
        m, n, N, k = s.m, s.n, s.N, s.k; B = []
        for a in range(m):
            for b in range(n):
                i = k[a, b]
                for sg, bd in ((1, hi), (-1, lo)):
                    if sg == 1 and bd[m + b] < 1 or sg == -1 and bd[m + b] > 0:
                        r = np.zeros(s.nv); r[N + i] = sg; r[k[a]] -= sg * bd[m + b]; B.append(r); r = np.zeros(s.nv); r[3 * N + i] = sg; r[s.o['d1'] + a] -= sg * bd[m + b]; B.append(r)
                    if sg == 1 and bd[a] < 1 or sg == -1 and bd[a] > 0:
                        r = np.zeros(s.nv); r[2 * N + i] = sg; r[k[:, b]] -= sg * bd[a]; B.append(r); r = np.zeros(s.nv); r[3 * N + i] = sg; r[s.o['d2'] + b] -= sg * bd[a]; B.append(r)
        A = np.vstack([s.A] + B) if B else s.A; return maxmin(s.c, A, np.zeros(len(A)), s.E, s.e, [(0, 1)] * (4 * N) + list(zip(lo, hi)))
    def primal(s, d):
        best = (-np.inf, None, None)
        for t in (0., .02, .1):
            e = [np.where(x > t, x, 0) for x in (d[:s.m], d[s.m:])]
            if min(x.sum() for x in e) <= 0: continue
            e = [x / x.sum() for x in e]; mu, v = fixed(s.U, s.q, e, s.w)
            if mu is not None and v > best[0]: best = (v, mu, e)
        return best
    def solve(s, gap=1e-3, maxn=4000, start=None):
        """returns value, upper bound, mu, d, nodes"""
        best = start or (-np.inf, None, None); m, n = s.m, s.n
        for a in range(m):
            for b in range(n):
                p = s.primal(np.concatenate([np.eye(m)[a], np.eye(n)[b]])); best = max(best, p, key=lambda t: t[0])
        lo, hi = np.zeros(m + n), np.ones(m + n); x, v = s.relax(lo, hi); H = [(-v, 0, lo, hi, x)] if x is not None else []; c = 1; s.root = v; done = 0
        while H and done < maxn:
            v, _, lo, hi, x = heapq.heappop(H); v = -v; done += 1
            if v <= best[0] + gap: heapq.heappush(H, (-v, 0, lo, hi, x)); break
            d = x[4 * s.N:]; p = s.primal(d); best = max(best, p, key=lambda t: t[0]); mu = x[:s.N].reshape(m, n); N = s.N
            # branch on the default probability with the largest product violation
            v1 = np.abs(x[N:2 * N].reshape(m, n) - np.outer(mu.sum(1), d[m:])).sum(0); v2 = np.abs(x[2 * N:3 * N].reshape(m, n) - np.outer(d[:m], mu.sum(0))).sum(1); vz = np.abs(x[3 * N:4 * N].reshape(m, n) - np.outer(d[:m], d[m:]))
            sc = np.concatenate([v2 + vz.sum(1), v1 + vz.sum(0)]) * (hi - lo > 1e-6); j = int(sc.argmax())
            if sc[j] < 1e-9: j = int((hi - lo).argmax())
            t = d[j]; t = t if lo[j] + .15 * (hi[j] - lo[j]) < t < hi[j] - .15 * (hi[j] - lo[j]) else (lo[j] + hi[j]) / 2
            for side in (0, 1):
                l, h = lo.copy(), hi.copy()
                if side == 0: h[j] = t
                else: l[j] = t
                if l[:m].sum() > 1 or l[m:].sum() > 1 or h[:m].sum() < 1 or h[m:].sum() < 1: continue
                y, u = s.relax(l, h); c += 1
                if y is not None and u > best[0] + gap: heapq.heappush(H, (-u, c, l, h, y))
        ub = max([best[0]] + [-H[0][0]]) if H else best[0]; return best[0], ub, best[1], best[2], done
def nash(U):
    """all Nash equilibria of a small two-player game by support enumeration"""
    A, B = U; m, n = A.shape; out = []
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            for I in itertools.combinations(range(m), i):
                for J in itertools.combinations(range(n), j):
                    # y on J makes I optimal, x on I makes J optimal
                    def side(M, R, C, k):   # M[r, c] payoff of the row player
                        c = np.zeros(k + 1); c[-1] = 0; Ae = [np.append(M[r], -1.) for r in R] + [np.append(np.ones(k), 0)]; be = [0.] * len(R) + [1.]; Au = [np.append(M[r], -1.) for r in range(M.shape[0]) if r not in R]
                        bd = [(0, None) if c_ in C else (0, 0) for c_ in range(k)] + [(None, None)]; r = linprog(c, A_ub=np.array(Au) if Au else None, b_ub=np.zeros(len(Au)) if Au else None, A_eq=np.array(Ae), b_eq=be, bounds=bd, method='highs'); return r.x[:-1] if r.status == 0 else None
                    y = side(A, I, J, n)
                    if y is None: continue
                    x = side(B.T, J, I, m)
                    if x is not None: out.append((x, y))
    return out
