"""Two-player game generators (classes after the GAMUT suite plus two of our own); payoffs scaled to [0, 1] per player."""
import numpy as np
def scale(U): return [(u - u.min()) / max(u.max() - u.min(), 1e-12) for u in U]
def uniform(g, m): return list(g.random((2, m, m)))
def covariant(rho):
    def f(g, m): z = g.normal(size=(2, m, m)); return [z[0], rho * z[0] + np.sqrt(1 - rho ** 2) * z[1]]
    return f
def integer(g, m): return list(g.integers(0, 4, (2, m, m)).astype(float))
def chicken(g, m):
    """m levels of aggression: the more aggressive player wins, two aggressive players crash"""
    l = np.arange(m) / (m - 1); a = g.uniform(.2, .8, 2); c = g.uniform(1, 3, 2); e = g.normal(0, .03, (2, m, m)); X, Y = np.meshgrid(l, l, indexing='ij'); return [1 + a[0] * (X - Y) - c[0] * X * Y + e[0], 1 + a[1] * (Y - X) - c[1] * X * Y + e[1]]
def hawkdove(g, m):
    """m levels of restraint; mutual restraint is best together but each player gains from a little less of it"""
    l = np.arange(m) / (m - 1); X, Y = np.meshgrid(l, l, indexing='ij'); a = g.uniform(.1, .5, 2); c = g.uniform(2.5, 6, 2); e = g.normal(0, .03, (2, m, m)); return [6 + a[0] * 3 * X - 4 * Y - c[0] * X * Y + e[0], 6 + a[1] * 3 * Y - 4 * X - c[1] * X * Y + e[1]]
def battle(g, m):
    """coordination with opposed tastes"""
    a = np.sort(g.uniform(1, 3, (2, m)), 1); e = g.uniform(0, .5, (2, m, m)); E = np.eye(m); return [e[0] + E * a[0][:, None], e[1] + E * a[1][::-1][:, None]]
def dispersion(g, m):
    v = np.sort(g.random((2, m)), 1) + .3; s = g.uniform(0, .5); A = np.repeat(v[0][:, None], m, 1); B = np.repeat(v[1][None], m, 0); E = np.eye(m); return [A * (1 - E * (1 - s)), B * (1 - E * (1 - s))]
def congestion(g, m):
    """every action is a set of facilities; facility cost depends on the load"""
    F = g.random((2, m, 4)) < .5; F[:, :, 0] |= ~F.any(2); c = np.cumsum(g.random((4, 2)), 1); U = [np.zeros((m, m)), np.zeros((m, m))]
    for a in range(m):
        for b in range(m): n = F[0, a].astype(int) + F[1, b]; U[0][a, b] = -sum(c[f, n[f] - 1] for f in range(4) if F[0, a, f]); U[1][a, b] = -sum(c[f, n[f] - 1] for f in range(4) if F[1, b, f])
    return U
def cycle(g, m):
    """best-reply cycle: mutual interest in a ring of action pairs, noisy"""
    p, r = g.permutation(m), g.permutation(m); hi, lo = g.uniform(1.5, 2.5), g.uniform(.6, 1.2); A = g.uniform(0, .3, (m, m)); B = g.uniform(0, .3, (m, m))
    for k in range(m): a, b, c = p[k], r[k], r[(k + 1) % m]; A[a, b] += hi; B[a, b] += lo; A[a, c] += lo; B[a, c] += hi
    return [A, B]
def location(g, m):
    x = np.sort(g.random((2, m)), 1); t = g.random(40); w = g.random(40); pr = g.uniform(.5, 1.5, (2, m)); A = np.zeros((m, m)); B = np.zeros((m, m))
    for a in range(m):
        for b in range(m): s = 1 / (1 + np.exp(12 * (abs(t - x[0, a]) - abs(t - x[1, b])))); A[a, b] = pr[0, a] * (w * s).sum(); B[a, b] = pr[1, b] * (w * (1 - s)).sum()
    return [A, B]
def inspection(g, m):
    """violator against inspector with m sites; both dislike a detected violation of high value"""
    v = g.uniform(.3, 1, m); f = g.uniform(.5, 1.5, m); c = g.uniform(0, .3, m); E = np.eye(m); return [np.repeat(v[:, None], m, 1) * (1 - E) - f[:, None] * E, -np.repeat(v[:, None], m, 1) * (1 - E) * .8 - c[None] + .4 * E]
CLASSES = dict(uniform=uniform, covariant_pos=covariant(.5), covariant_neg=covariant(-.5), integer=integer, chicken=chicken, hawkdove=hawkdove, battle=battle, dispersion=dispersion, congestion=congestion, cycle=cycle, location=location, inspection=inspection)
