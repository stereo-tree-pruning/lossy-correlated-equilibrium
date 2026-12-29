"""Three players with two actions: the optimal lossy equilibrium over all mixed defaults, with a certified gap, against the best pure defaults.
For every set K of players without a message, y_K(a) = mu_-K(a_-K) prod_{k in K} d_k(a_k) is a variable. The conditions and the objective are linear in the eight tensors y_K; y_K = d_k y_{K-k} is relaxed to bounds of d_k on a box, and the box (three numbers) is branched.
run : games in which the best correlated equilibrium beats the best pure Nash equilibrium by at least .02.
nash: the best Nash equilibrium, pure or mixed, of these games and of those without a pure one (loss probability 1, Proposition "Basic properties"b); the latter games are then run as well.
sum : games whose gain over the best Nash equilibrium is at least .02. usage: exp_three_exact.py run|nash PART PARTS | sum"""
import sys, os, json, glob, time, heapq, itertools, numpy as np, lossy as L
from exp_more import three_games, sc, pure_nash
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'); P = [K for r in range(4) for K in itertools.combinations(range(3), r)]; IX = np.arange(8).reshape(2, 2, 2); GAP = 1e-3
def games2(g, c): G = three_games(g)[c](); return sc([u[:2, :2, :2] for u in G])
class Three:
    def __init__(s, U, q, w):
        s.U, s.q, s.w = U, (q,) * 3, w; s.off = {K: 8 * i for i, K in enumerate(P)}; s.nv = 67; pr = lambda K, T: np.prod([q if j in K else 1 - q for j in T]); A = []
        for i in range(3):      # variable 64 + i is the probability of action 1 in the default of player i
            oth = [j for j in range(3) if j != i]
            for a in (0, 1):
                g = np.take(U[i], 1 - a, i) - np.take(U[i], a, i)
                for lost in (0, 1):
                    r = np.zeros(s.nv)
                    for K in P:
                        if i in K: continue
                        r[s.off[tuple(sorted(K + (i,))) if lost else K] + np.take(IX, a, i).ravel()] += pr(K, oth) * g.ravel()
                    A.append(r)
        s.A = np.array(A); s.c = []
        for W in L.objective(U, w):
            r = np.zeros(s.nv)
            for K in P: r[s.off[K]:s.off[K] + 8] = pr(K, range(3)) * W.ravel()
            s.c.append(r)
        E, e = [], []
        for K in P: r = np.zeros(s.nv); r[s.off[K]:s.off[K] + 8] = 1; E.append(r); e.append(1.)
        for K in P[1:]:
            for k in K:
                K0 = tuple(j for j in K if j != k)
                for b in itertools.product((0, 1), repeat=2): ix = list(b); ix.insert(k, slice(None)); c = IX[tuple(ix)]; r = np.zeros(s.nv); r[s.off[K] + c] = 1; r[s.off[K0] + c] -= 1; E.append(r); e.append(0.)
                r = np.zeros(s.nv); r[s.off[K] + np.take(IX, 1, k).ravel()] = 1; r[64 + k] = -1; E.append(r); e.append(0.)
        s.E, s.e = np.array(E), np.array(e)
    def relax(s, lo, hi):
        B = []
        for K in P[1:]:
            for k in K:
                K0 = tuple(j for j in K if j != k)
                for b in itertools.product((0, 1), repeat=2):
                    ix = list(b); ix.insert(k, slice(None)); c = IX[tuple(ix)]      # c[1]: player k plays action 1, whose probability lies in [lo, hi]
                    if hi[k] < 1: r = np.zeros(s.nv); r[s.off[K] + c[1]] = 1; r[s.off[K0] + c] -= hi[k]; B.append(r)
                    if lo[k] > 0: r = np.zeros(s.nv); r[s.off[K] + c[1]] = -1; r[s.off[K0] + c] += lo[k]; B.append(r)
        A = np.vstack([s.A] + B) if B else s.A; return L.maxmin(s.c, A, np.zeros(len(A)), s.E, s.e, [(0, 1)] * 64 + list(zip(lo, hi)))
    def primal(s, d): e = [np.array([1 - x, x]) for x in d]; mu, v = L.fixed(s.U, s.q, e, s.w); return (v, mu, e) if mu is not None else (-np.inf, None, None)
    def solve(s, maxn=3000):
        """best pure value, best value, upper bound, mu, d, nodes"""
        best = max((s.primal(d) for d in itertools.product((0., 1.), repeat=3)), key=lambda t: t[0]); pure = best[0]; x, v = s.relax(np.zeros(3), np.ones(3)); H = [(-v, 0, np.zeros(3), np.ones(3), x)] if x is not None else []; n = 0; c = 1
        while H and n < maxn and -H[0][0] > best[0] + GAP:
            v, _, lo, hi, x = heapq.heappop(H); n += 1; d = np.clip(x[64:], lo, hi)
            for z in (d, np.where(d < .02, 0, np.where(d > .98, 1, d))): best = max(best, s.primal(z), key=lambda t: t[0])
            viol = [sum(np.abs(x[s.off[K] + np.take(IX, 1, k).ravel()] - d[k] * x[s.off[tuple(j for j in K if j != k)]:][:8].reshape(2, 2, 2).sum(k).ravel()).sum() for K in P[1:] if k in K) if hi[k] - lo[k] > 1e-7 else -1. for k in range(3)]; k = int(np.argmax(viol)); k = int(np.argmax(hi - lo)) if viol[k] < 1e-9 else k
            t = d[k]; t = t if lo[k] + .2 * (hi[k] - lo[k]) < t < hi[k] - .2 * (hi[k] - lo[k]) else (lo[k] + hi[k]) / 2
            for side in (0, 1):
                l, h = lo.copy(), hi.copy(); (h if side == 0 else l)[k] = t; y, u = s.relax(l, h); c += 1
                if y is not None and u > best[0] + GAP: heapq.heappush(H, (-u, c, l, h, y))
        ub = max(best[0], -H[0][0]) if H else best[0] + (GAP if n else 0); return pure, best[0], ub, best[1], best[2], n
def run(p, m):
    J = [(c, s) for s in range(100) for c in ('uniform', 'integer', 'covariant', 'opposed')][p::m]; t0 = time.time()
    with open(f'{R}/three_exact_{p}.jsonl', 'w') as f:
        for c, s in J:
            U = games2(np.random.default_rng([55, s]), c)
            for o, w in (('sum', None), ('min', 'min')):
                ne = pure_nash(U, w); ce = L.ce(U, w)[1] if ne is not None else None
                if ne is None or ce - ne < .02: f.write(json.dumps(dict(cls=c, s=s, obj=o, gap=False, pure_nash=ne is not None)) + '\n'); continue
                for q in (.1, .3):
                    t = time.time(); pu, v, ub, mu, d, n = Three(U, q, w).solve(); r = L.regret(U, (q,) * 3, mu, d); assert r < 1e-7 and abs(L.value(L.outcome(mu, (q,) * 3, d), U, w) - v) < 1e-7; f.write(json.dumps(dict(cls=c, s=s, obj=o, gap=True, q=q, ce=ce, nash=ne, pure=pu, best=v, ub=ub, nodes=n, d=[float(x[1]) for x in d], t=round(time.time() - t, 2))) + '\n'); f.flush()
    print('part', p, len(J), 'games', round(time.time() - t0), 's', L.LP_LOG, flush=True)
def nash(p, m):
    Z = [json.loads(l) for f in glob.glob(f'{R}/three_exact_[0-9].jsonl') for l in open(f)]; J = sorted({(z['s'], z['cls'], z['obj'], z['gap']) for z in Z if z['gap'] or not z['pure_nash']})[p::m]; t0 = time.time()
    with open(f'{R}/three_nash_{p}.jsonl', 'w') as f:
        for s, c, o, gap in J:
            U = games2(np.random.default_rng([55, s]), c); w = None if o == 'sum' else 'min'; ce = L.ce(U, w)[1]; pu, v, ub, mu, d, n = Three(U, 1., w).solve(); assert mu is None or L.regret(U, (1.,) * 3, mu, d) < 1e-7; f.write(json.dumps(dict(cls=c, s=s, obj=o, ce=ce, nash=v if mu is not None else None, nash_ub=ub, nodes=n)) + '\n')
            if not gap and mu is not None and ce - v >= .02:
                for q in (.1, .3): pu, v2, ub, mu, d, n = Three(U, q, w).solve(); assert L.regret(U, (q,) * 3, mu, d) < 1e-7; f.write(json.dumps(dict(cls=c, s=s, obj=o, gap=True, q=q, ce=ce, pure=pu, best=v2, ub=ub, nodes=n, d=[float(x[1]) for x in d])) + '\n')
            f.flush()
    print('nash part', p, len(J), round(time.time() - t0), 's', L.LP_LOG, flush=True)
def summary():
    rd = lambda pat: [json.loads(l) for f in glob.glob(f'{R}/{pat}_[0-9].jsonl') for l in open(f)]; Z, N = rd('three_exact'), rd('three_nash'); key = lambda z: (z['cls'], z['s'], z['obj']); B = {key(z): z for z in N if 'q' not in z}; K = [z for z in Z + N if z.get('gap')]; none = [k for k, z in B.items() if z['nash'] is None]
    K = [dict(z, nash=B[key(z)]['nash'], nash_ub=B[key(z)]['nash_ub']) for z in K if B[key(z)]['nash'] is not None and z['ce'] - B[key(z)]['nash'] >= .02]; out = dict(games=len({(z['cls'], z['s']) for z in Z}), nash_not_found=len(none), nash_widest=max(z['nash_ub'] - z['nash'] for z in K), kept={o: len({key(z) for z in K if z['obj'] == o}) for o in ('sum', 'min')}); print(out)
    for o in ('sum', 'min'):
        for q in (.1, .3):
            S = [z for z in K if z['obj'] == o and z['q'] == q]; kept = lambda v, z: (max(v, z['nash']) - z['nash']) / (z['ce'] - z['nash']); r = dict(n=len(S), certified=int(sum(z['ub'] - z['best'] <= GAP + 1e-9 for z in S)), widest=max(z['ub'] - z['best'] for z in S), pure_opt=int(sum(z['ub'] - max(z['pure'], z['nash']) <= 2 * GAP for z in S)), pure_kept=float(np.mean([kept(z['pure'], z) for z in S])), best_kept=float(np.mean([kept(z['best'], z) for z in S])), upper_kept=float(np.mean([kept(z['ub'], z) for z in S])), largest_loss=max(kept(z['best'], z) - kept(z['pure'], z) for z in S), nodes=float(np.median([z['nodes'] for z in S])), nodes_max=max(z['nodes'] for z in S)); r |= {'time_median': float(np.median([z['t'] for z in S if 't' in z])), 'time_max': max(z['t'] for z in S if 't' in z)}; out[f'{o} {q}'] = r; print(o, q, {k: round(v, 4) for k, v in r.items()})
    json.dump(out, open(f'{R}/three_exact.json', 'w'), indent=1)
if __name__ == '__main__': dict(run=run, nash=nash)[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] in ('run', 'nash') else summary()
