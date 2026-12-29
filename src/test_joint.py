"""Checks the branch and bound for correlated losses against the definition: (1) the returned pair (mu, d) satisfies (O) and (D), computed by summing over the four loss patterns, and has the reported value;
(2) no feasible point found with 60 random defaults, pure defaults or Nash defaults lies above the upper bound. usage: test_joint.py FROM TO"""
import sys, itertools, numpy as np, lossy as L
from exp_round2 import Joint, jointlp, game, pures, equilibria, start
def check(U, q, rho, mu, d, w):
    m, n = U[0].shape; b = q * q + rho * q * (1 - q); pat = {(0, 0): 1 - 2 * q + b, (1, 0): q - b, (0, 1): q - b, (1, 1): b}; tot = [0., 0.]; worst = 0.
    gain = [np.zeros((m, m)), np.zeros((n, n))]; gd = [np.zeros(m), np.zeros(n)]      # expected gain from playing c after receiving a; from playing c after nothing
    for (l1, l2), p in pat.items():
        for a1, a2 in itertools.product(range(m), range(n)):
            P1 = d[0] if l1 else np.eye(m)[a1]; P2 = d[1] if l2 else np.eye(n)[a2]; z = p * mu[a1, a2]; u1, u2 = U[0] @ P2, P1 @ U[1]; tot[0] += z * P1 @ u1; tot[1] += z * u2 @ P2
            if l1: gd[0] += z * (u1 - d[0] @ u1)
            else: gain[0][a1] += z * (u1 - u1[a1])
            if l2: gd[1] += z * (u2 - d[1] @ u2)
            else: gain[1][a2] += z * (u2 - u2[a2])
    return (sum(tot) if w is None else min(tot)), max(gain[0].max(), gain[1].max(), gd[0].max(), gd[1].max())
c = 0
for s in range(*map(int, sys.argv[1:3])):
    g = np.random.default_rng([3, s]); cl = ['uniform', 'integer', 'cycle', 'chicken', 'covariant_neg'][s % 5]; U = game(cl, 3, 1000 + s); w = [None, 'min'][s % 2]; q, rho = [(.1, .25), (.3, .5), (.2, .75), (.5, .5)][s % 4]
    v, ub, mu, d, k = Joint(U, q, rho, w).solve(.002, 300, start=start(U, w)); val, inc = check(U, q, rho, np.asarray(mu).reshape(3, 3), d, w); assert inc < 1e-7 and abs(val - v) < 1e-7, (s, cl, v, val, inc)
    D = list(pures(U)) + [list(e) for e in equilibria(*U)] + [[g.dirichlet(np.ones(3) * a), g.dirichlet(np.ones(3) * a)] for a in g.choice([.2, 1.], 60)]
    for e in D:
        x = jointlp(U, q, rho, e, w)
        if x[0] is not None: assert x[1] <= ub + 1e-7, (s, x[1], ub); vv, i2 = check(U, q, rho, np.asarray(x[0]).reshape(3, 3), e, w); assert i2 < 1e-7 and abs(vv - x[1]) < 1e-7; c += 1
print('ok', c, 'feasible points below the bound')
