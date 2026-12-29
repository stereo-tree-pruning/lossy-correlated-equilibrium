"""Two stations share one channel (or two cars one crossing): go or wait. Alone a player who goes gets 1, waiting gives 0, two that go together get -L each. Every recommendation is lost with probability q.
theory(L, q): closed forms for the balanced recommendation (one goes, one waits, 1/2 each). grid: Algorithm 1 on 54 settings against them (results/channel.jsonl). usage: exp_channel.py theory | grid
W0: both wait by default, an equilibrium iff q <= (L-1)/(L+1), value (1-q)/2 for each. G0: both go by default, iff q <= (1-L)/(1+L), value (1-q)/2 - qL. No correlation: the worse-off player gets 0 in every Nash equilibrium."""
import sys, os, json, numpy as np, lossy as Lo; from concurrent.futures import ProcessPoolExecutor
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'); LS = [.1, .2, .5, .8, 1, 1.25, 2, 5, 10]; Q = [.01, .05, .1, .2, .3, .5]
def game(L): return [np.array([[-L, 1.], [0, 0]]), np.array([[-L, 0.], [1, 0]])]      # action 0 goes, action 1 waits
def closed(L, q): return dict(wait=(1 - q) / 2 if q <= (L - 1) / (L + 1) + 1e-12 else None, go=(1 - q) / 2 - q * L if q <= (1 - L) / (1 + L) + 1e-12 else None)
def one(job):
    L, q = job; U = game(L); ne = max(Lo.value(np.outer(x, y), U, 'min') for x, y in Lo.nash(U)); v, ub, mu, d, n = Lo.Two(U, (q, q), 'min').solve(gap=1e-3, maxn=600); c = closed(L, q); D = dict(w=np.array([0., 1]), g=np.array([1., 0])); P = {k: Lo.fixed(U, (q, q), [D[k[0]], D[k[1]]], 'min')[1] for k in ('ww', 'gg', 'wg')}
    return dict(L=L, q=q, ce=float(Lo.ce(U, 'min')[1]), nash=float(ne), value=float(v), ub=float(ub), nodes=n, mu=np.round(mu, 4).tolist(), d=[np.round(x, 4).tolist() for x in d], wait=c['wait'], go=c['go'], pure={k: None if x == -np.inf else round(float(x), 5) for k, x in P.items()})
if __name__ == '__main__':
    B = np.array([[0, .5], [.5, 0]]); W, G = np.array([0., 1]), np.array([1., 0]); bad = 0; g = np.random.default_rng(0)
    if sys.argv[1] == 'theory':
        for L, q in [(10 ** g.uniform(-1, 1), g.uniform(.001, .999)) for _ in range(20000)]:
            U = game(L); c = closed(L, q)
            for d, v in ((W, c['wait']), (G, c['go'])):
                r = Lo.regret(U, (q, q), B, [d, d]); x = Lo.value(Lo.outcome(B, (q, q), [d, d]), U, 'min'); bad += (r <= 1e-9) != (v is not None); bad += v is not None and abs(x - v) > 1e-9
        print('20000 random settings, disagreements', bad)
    else:
        with ProcessPoolExecutor(6) as ex, open(os.path.join(R, 'channel.jsonl'), 'w') as f:
            for o in ex.map(one, [(L, q) for L in LS for q in Q]):
                f.write(json.dumps(o) + '\n'); f.flush(); print(f"L {o['L']:5} q {o['q']:4} | best {o['value']:.4f} ub {o['ub']:.4f} nodes {o['nodes']:4} | balanced wait {o['wait']} go {o['go']} | pure {o['pure']} | d {o['d']}", flush=True)
