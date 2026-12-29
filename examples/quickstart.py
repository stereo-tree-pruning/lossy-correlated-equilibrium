"""Chicken with an unreliable mediator: 0 = go, 1 = wait. Each recommendation is lost with probability q."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, lossy as L

row = np.array([[0., 7.], [2., 6.]])                    # payoff of the row player; the column player has the transpose
U = [row, row.T]
print(f"best correlated equilibrium {L.ce(U)[1]:.3f}, best Nash equilibrium {max(L.value(np.outer(x, y), U) for x, y in L.nash(U)):.3f}\n")
print(f"{'q':>5}{'value':>9}{'bound':>9}   defaults (go, wait)          largest gain from disobeying")
for q in (0., .05, .1, .2, .3, .5):
    value, upper, mu, d, nodes = L.Two(U, (q, q)).solve(gap=5e-3)              # best equilibrium and a certified upper bound
    print(f'{q:5.2f}{value:9.3f}{upper:9.3f}   {np.round(d[0], 2)} {np.round(d[1], 2)}'.ljust(56), f'{max(0., L.regret(U, (q, q), mu, d)):.1e}')
