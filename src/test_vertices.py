"""the theorem on almost all games, the step on the polytope CE(U): for random continuous payoffs the systems of active constraints that define its vertices stay the same under a small change of the payoffs, and the vertices move in proportion to the change.
In the 2 x 2 example of Section 4 and the game of Figure 1(a) they do not stay the same. Exact enumeration of all square systems."""
import itertools, numpy as np
def rows(U):
    m, k = U[0].shape; R = [np.eye(m * k)]
    for a in range(m):
        for b in range(m):
            if a != b: z = np.zeros((m, k)); z[a] = U[0][a] - U[0][b]; R.append(z.reshape(1, -1))
    for a in range(k):
        for b in range(k):
            if a != b: z = np.zeros((m, k)); z[:, a] = U[1][:, a] - U[1][:, b]; R.append(z.reshape(1, -1))
    return np.concatenate(R)
def vertices(U, tol=1e-10):
    """all basic solutions: index set of the active rows -> feasible?, point"""
    A = rows(U); n = A.shape[1]; B = np.array(list(itertools.combinations(range(len(A)), n - 1))); M = np.concatenate([np.ones((len(B), 1, n)), A[B]], 1); reg = np.abs(np.linalg.det(M)) > tol; x = np.full((len(B), n), np.nan); e = np.zeros((reg.sum(), n, 1)); e[:, 0] = 1; x[reg] = np.linalg.solve(M[reg], e)[..., 0]; return reg, reg & ((x @ A.T) >= -1e-9).all(1), x
def compare(U, d, g): V = [u + d * g.uniform(-1, 1, u.shape) for u in U]; (r, f, x), (s, h, y) = vertices(U), vertices(V); same = (f == h).all(); mv = np.abs(x - y)[f & h].max() / d; far = max(np.abs(y[h] - p).max(1).min() for p in np.unique(x[f].round(12), axis=0)); return same, mv, far, len(np.unique(x[f].round(8), axis=0))
if __name__ == '__main__':
    g = np.random.default_rng(0)
    for (m, k), n in (((2, 2), 300), ((2, 3), 300), ((3, 3), 30)):
        R = [];
        for _ in range(n): U = list(g.random((2, m, k))); R.append(compare(U, 1e-7, g) + (compare(U, 1e-8, g)[2],))
        R = np.array(R, float); print(f'{m}x{k}: {n} random games, same systems in {int(R[:, 0].sum())}; distance moved / change of the payoffs: median {np.median(R[:, 1]):.1f}, max {R[:, 1].max():.0f}; every vertex has one within {R[:, 2].max():.1e} (change 1e-7) and {R[:, 4].max():.1e} (1e-8); vertices {int(R[:, 3].min())} to {int(R[:, 3].max())}', flush=True)
    E = [np.array([[1., 1], [0, 2]]), np.array([[2., 1], [0, 0]])]; Z = [compare(E, 1e-7, g) for _ in range(20)]; print('2x2 example: same systems in', sum(z[0] for z in Z), 'of 20; largest distance to the nearest vertex', round(max(z[2] for z in Z), 3))
