"""The twin game: welfare 3 without loss and 2b for every loss rate q > 0 (also when only one player can lose messages, see output)."""
import numpy as np, lossy as L
from jump_big import twin
A = np.array([[2, 1, 0], [0, 2, 1], [1, 0, 2.]]); B = np.array([[1, 2, 0], [0, 1, 2], [2, 0, 1.]]); S = (A > 0) / 6
if __name__ == '__main__':
    assert abs(L.ce([A, B])[1] - 3) < 1e-8
    print('six-cycle game without twins:', [(q, round(L.Two([A, B], (q, q)).solve(1e-3, 400)[0], 3)) for q in (0, .01, .1, .3, 1)])
    for b in (.3, .1, .01):
        T = twin([A, B], S, b); assert abs(L.ce(T)[1] - 3) < 1e-7
        for Q in ((1e-3, 1e-3), (.01, .01), (.3, .3), (1, 1), (.01, 0), (0, .3)):
            v, ub, mu, d, k = L.Two(T, Q).solve(1e-4, 60); print(b, Q, round(v, 5), round(ub, 5), k)
            if min(Q) > 0: assert abs(v - 2 * b) < 1e-3 and ub < 2 * b + 1e-3
