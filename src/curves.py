"""Optimal value against the loss rate for four small games (Figure 1c)."""
import json, sys, numpy as np, lossy as L
from jump_big import twin
from test_jump import A, B, S
from exp_t3 import equilibria
G = dict(chicken=([np.array([[6., 2], [7, 0]]), np.array([[6., 7], [2, 0]])], None), cycle=([A, B], None), twins=(twin([A, B], S, .1), None), small=([np.array([[1., 1, 0], [0, 2, 1], [1, 2, 2]]), np.array([[0., 0, 1], [1, 1, 1], [2, 1, 0]])], 'min'))
Q = [0, 1e-4, 1e-3, .003, .01, .03, .06, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1]; k = sys.argv[1]; U, w = G[k]; out = []
ne = max(((L.value(np.outer(x, y), U, w), np.outer(x, y), [x, y]) for x, y in equilibria(*U)), key=lambda t: t[0])
for q in Q: v, ub, mu, d, n = L.Two(U, (q, q), w).solve(.02 if k == 'cycle' else 5e-3, 150 if k == 'cycle' else 400, start=ne); out.append((q, v, ub))
json.dump(out, open(f'results/curve_{k}.json', 'w')); print(k, 'CE', round(L.ce(U, w)[1], 3), 'NE', round(ne[0], 3), [(q, round(v, 3), round(u - v, 4)) for q, v, u in out])
