"""the proposition on two actions on random 2 x 2 games with continuous payoffs (no ties): if the game gains from correlation, two strict equilibria have slack g and W(q) >= W(0) - (2M/g + 1) M_w Q; otherwise W(q) >= W(0).
Also the 2 x 2 example of Section 4: W(0) = 4/3 and W(q) = 1 for q1 > 0."""
import numpy as np, lossy as L
r = np.random.default_rng(0); n = [0, 0, 0]
for t in range(400):
    U = list(r.random((2, 2, 2)) * 3); D = [U[0][0] - U[0][1], U[1][:, 0] - U[1][:, 1]]; coord = D[0][0] * D[0][1] < 0 and D[1][0] * D[1][1] < 0 and ((D[0][0] > 0) == (D[1][0] > 0)); obj = 'min' if t % 2 else None; w0 = L.ce(U, obj)[1]; n[0] += 1; n[1] += coord
    g = .5 * min(np.abs(D[0]).min(), np.abs(D[1]).min()); M = max(np.ptp(u) for u in U); Mw = max(np.ptp(o) for o in L.objective(U, obj))
    ne = max(L.value(np.outer(x, y), U, obj) for x, y in L.nash(U)); coord or n.__setitem__(2, n[2] + 1); assert coord or w0 <= ne + 1e-7, (t, w0, ne)
    if coord:
        for q in (.001, .01, .1): v, ub, *_ = L.Two(U, (q, q), obj).solve(1e-3, 60); assert ub >= w0 - (2 * M / g + 1) * Mw * 2 * q - 1e-7, (t, q)
U = [np.array([[1., 1], [0, 2]]), np.array([[2., 1], [0, 0]])]; assert abs(L.ce(U, 'min')[1] - 4 / 3) < 1e-9
for q in ((1e-4, 0), (1e-4, 1e-4), (.1, .3), (.5, 0), (1, 1)): v, ub, *_ = L.Two(U, q, 'min').solve(1e-4, 2000); assert abs(v - 1) < 1e-6 and abs(ub - 1) < 2e-4, (q, v, ub)
print(f'{n[0]} games without ties, {n[1]} with two strict equilibria (bound holds at 3 loss rates each), {n[2]} others (best correlated = best Nash); example confirmed at 5 loss rates')
