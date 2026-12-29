"""Twin construction: every action gets a twin that is as good on the support of the best CE, better elsewhere, and worth 0 to the opponent."""
import sys, time, numpy as np, lossy as L
def slack_ce(U, g):
    """best CE in which every recommended action beats every other action by g, conditionally on the recommendation"""
    V = [U[0], U[1]]; m, n = U[0].shape; A = []
    for i in range(2):
        for a in range((m, n)[i]):
            for b in range((m, n)[i]):
                if a != b: M = np.zeros((m, n)); ix = (a, slice(None)) if i == 0 else (slice(None), a); jx = (b, slice(None)) if i == 0 else (slice(None), b); M[ix] = U[i][jx] - U[i][ix] + g; A.append(M.ravel())
    x, v = L.lp(-sum(U).ravel(), np.array(A), np.zeros(len(A)), np.ones((1, m * n)), [1], (0, None)); return x.reshape(m, n), v
def twin(U, mu, bonus, harm=0.):
    A, B = U; m, n = A.shape; S = mu > 1e-6
    X = np.zeros((2 * m, 2 * n)); Y = np.zeros((2 * m, 2 * n)); X[:m, :n] = A; Y[:m, :n] = B
    X[m:, :n] = A + bonus * ~S; Y[m:, :n] = harm; X[:m, n:] = harm; Y[:m, n:] = B + bonus * ~S; X[m:, n:] = harm + bonus; Y[m:, n:] = harm + bonus   # twins against twins: a small bonus keeps them best
    return [X, Y]
G = [np.array([[.02, .02, .8165], [.9146, .022, .02], [.9156, .02, .8022]]), np.array([[.02, .0209, .02], [.3302, .2976, .02], [.9735, .02, 1.]])]
if __name__ == '__main__':
    b = float(sys.argv[3]); mu, v = slack_ce(G, b); T = twin(G, mu, b); print('CE', round(v, 4), 'best NE of G', [round(x @ sum(G) @ y, 4) for x, y in L.nash(G)]); print(np.round(mu, 5))
    m2, v2 = L.ce(T); print('CE with twins', round(v2, 4)); q = float(sys.argv[1]); t = time.time(); V, ub, mu, d, k = L.Two(T, (q, q)).solve(1e-2, int(sys.argv[2])); print('loss', q, 'welfare', round(V, 4), 'upper bound', round(ub, 4), 'nodes', k, round(time.time() - t, 1), 's'); print(np.round(mu, 3), np.round(d[0], 3), np.round(d[1], 3))
