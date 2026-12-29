"""Solves the runs of the main experiment again with a linear program solver that never takes a numerical failure for infeasibility (lossy.lp), and compares values and upper bounds. A box that was discarded after such a failure would make the old upper bound too low.
usage: recheck_lp.py run PART PARTS [LIMIT] | sum | nash PART PARTS       Output: results/recheck_PART.jsonl"""
import sys, os, json, glob, time, numpy as np, lossy as L
from games import CLASSES, scale; from exp_t3 import equilibria, EPS
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
def run(p, m, limit=10**9):
    Z = [json.loads(l) for f in sorted(glob.glob(f'{R}/main_[0-9].jsonl')) for l in open(f)]; Z = [z for z in Z if 'q' in z and z['q'] > 0]; J = [int(i) for i in np.random.default_rng(8).permutation(len(Z))][p::m][:limit]; t0 = time.time()
    with open(f'{R}/recheck_{p}.jsonl', 'w') as f:
        for i in J:
            z = Z[i]; obj = None if z['obj'] == 'sum' else 'min'; U = scale(CLASSES[z['cls']](np.random.default_rng([list(CLASSES).index(z['cls']), z['m'], z['seed']]), z['m'])); ne = max(((L.value(np.outer(x, y), U, obj), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0])
            L.LP_LOG.clear(); v, ub, mu, d, k = L.Two(U, (z['q'],) * 2, obj).solve(EPS, 400, start=ne); f.write(json.dumps(dict(i=i, q=z['q'], m=z['m'], cls=z['cls'], obj=z['obj'], old=[z['opt'][a] for a in ('w', 'ub', 'nodes')], new=[v, ub, k], lp={f'{a} {b}': c for (a, b), c in L.LP_LOG.items()})) + '\n'); f.flush()
    print('part', p, len(J), round(time.time() - t0), 's', flush=True)
def nash(p, m):
    """the certified Nash reference of every game of the main experiment"""
    Z = {}; [Z.setdefault((z['obj'], z['cls'], z['m'], z['seed']), z) for f in sorted(glob.glob(f'{R}/main_[0-9].jsonl')) for l in open(f) for z in [json.loads(l)] if 'q' in z]; bad = 0; J = sorted(Z)[p::m]; L.LP_LOG.clear()
    for k in J:
        o, c, n, seed = k; obj = None if o == 'sum' else 'min'; U = scale(CLASSES[c](np.random.default_rng([list(CLASSES).index(c), n, seed]), n)); ne = max(((L.value(np.outer(x, y), U, obj), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0]); b = L.Two(U, (1., 1.), obj).solve(EPS, 150, start=ne)
        if max(abs(b[0] - Z[k]['nash']), abs(b[1] - Z[k]['nash_ub'])) > EPS: bad += 1; print(k, b[:2], Z[k]['nash'], Z[k]['nash_ub'], flush=True)
    print('nash part', p, len(J), 'games, changed', bad, L.LP_LOG, flush=True)
def summary():
    Z = [json.loads(l) for f in glob.glob(f'{R}/recheck_[0-9]*.jsonl') for l in open(f)]; trouble = [z for z in Z if any(k.split()[1] not in '02' for k in z['lp'])]; lps = sum(sum(z['lp'].values()) for z in Z); fails = sum(c for z in Z for k, c in z['lp'].items() if k.split()[1] not in '02')
    a = lambda i: np.array([abs(z['new'][i] - z['old'][i]) for z in Z]); out = dict(runs=len(Z), lps=lps, failures=fails, runs_with_failures=len(trouble), value_changed=int((a(0) > EPS).sum()), largest_value_change=float(a(0).max()), bound_was_too_low=int(sum(z['new'][0] > z['old'][1] + EPS for z in Z)), largest_bound_change=float(a(1).max()), closed_old=int(sum(z['old'][1] - z['old'][0] <= EPS + 1e-9 for z in Z)), closed_new=int(sum(z['new'][1] - z['new'][0] <= EPS + 1e-9 for z in Z)))
    json.dump(out, open(f'{R}/recheck.json', 'w'), indent=1); print(json.dumps(out, indent=1)); [print(z['cls'], z['m'], z['obj'], z['q'], z['old'], z['new'], z['lp']) for z in sorted(Z, key=lambda z: -abs(z['new'][1] - z['old'][1]))[:8]]
if __name__ == '__main__': summary() if sys.argv[1] == 'sum' else dict(run=run, nash=nash)[sys.argv[1]](*map(int, sys.argv[2:]))
