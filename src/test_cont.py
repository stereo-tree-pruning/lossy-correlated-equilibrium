"""the theorem on slack: build the equilibrium of the proof and check its incentives and its value."""
import sys, numpy as np, lossy as L
from games import CLASSES, scale
from exp_t3 import lost_equilibrium
n = 0; worst = 9
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    c = list(CLASSES)[s % len(CLASSES)]; m = 3 + s % 2; U = scale(CLASSES[c](np.random.default_rng([11, s]), m)); g, mo = L.strict_slack(U); w = sum(U)
    if g < 1e-4: continue
    Mw = w.max() - w.min(); ms, w0 = L.ce(U)
    for t in (.02, .1, .4, 1):
        for a in (0, .5):
            Q = t * g / 2; q = (Q * a, Q * (1 - a)); e = 2 * Q / g; mu = (1 - e) * ms + e * mo; d = lost_equilibrium(U, q, mu, None); r = L.regret(U, q, mu, d); v = L.value(L.outcome(mu, q, d), U); assert r < 1e-8 and v >= w0 - (e + Q) * Mw - 1e-8, (s, r, v); n += 1; worst = min(worst, v - w0 + (e + Q) * Mw)
print('continuity: proof construction valid in', n, 'cases; smallest margin', round(worst, 5))
