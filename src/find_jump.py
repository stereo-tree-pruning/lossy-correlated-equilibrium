"""How often does the optimum jump at loss 0? Random games with integer payoffs 0..R or continuous payoffs, all scaled to the range 0..3; loss 1e-4."""
import sys, json, numpy as np, lossy as L
from exp_t3 import equilibria
kind, obj, a, b = sys.argv[1], None if sys.argv[2] == 'sum' else 'min', int(sys.argv[3]), int(sys.argv[4]); gap = jump = 0; ex = []; loss = []
for s in range(a, b):
    g = np.random.default_rng([99, s]); U = [x * (3 / int(kind)) for x in g.integers(0, int(kind) + 1, (2, 3, 3))] if kind != 'real' else list(g.random((2, 3, 3)) * 3); w0 = L.ce(U, obj)[1]
    if max([min(W[i, j] for W in L.objective(U, obj)) for i in range(3) for j in range(3) if U[0][i, j] >= U[0][:, j].max() - 1e-9 and U[1][i, j] >= U[1][i].max() - 1e-9] + [-1]) > w0 - .03: continue
    ne = max(((L.value(np.outer(x, y), U, obj), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0])
    if ne[0] > w0 - .03: continue
    gap += 1; v, ub, *_ = L.Two(U, (1e-4, 1e-4), obj).solve(2e-3, 60, start=ne); d = (w0 - ub) / (w0 - ne[0])
    if d > .05: jump += 1; loss.append(d); ex.append((round(d, 2), round(w0, 3), round(ub, 3), round(ne[0], 3), [(u if kind == 'real' else np.rint(u * int(kind) / 3)).round(3).tolist() for u in U]))
print(json.dumps(dict(kind=kind, obj=sys.argv[2], a=a, b=b, gap=gap, jump=jump, mean_loss=float(np.mean(loss)) if loss else 0, ex=sorted(ex, key=lambda e: -e[0])[:3])), flush=True)
