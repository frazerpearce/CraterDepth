"""Compiled copy of View.render() of model.py: same arithmetic, about ten times faster.
python fastrender.py checks it against the original on three craters."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter


@njit(cache=True)
def _spl(c, k, r):                                    # clamped cubic spline value and slope; zero beyond the last knot
    n = len(k) - 1
    if r >= k[n]: return 0.0, 0.0
    i = 0
    while i < n - 1 and r >= k[i + 1]: i += 1
    t = r - k[i]
    return ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i], (3 * c[0, i] * t + 2 * c[1, i]) * t + c[2, i]


@njit(cache=True)
def _kernel(hc, hk, ac, ak, m, FS, EPS, Ef, Nf, dx, dy, w, sh, sv, tanel, S, V, L, gain, fs, bx, by, tx, ty, h1, h2, b0, b1):
    lit = np.ones((m, m)); c0 = m // 2; q = np.empty(m)
    for i in range(m):
        v = (i - c0) * FS; top = -np.inf
        for j in range(m):
            u = (j - c0) * FS
            q[j] = _spl(hc, hk, np.sqrt(u * u + v * v))[0] + tx * (u * sh[0] + v * sv[0]) + ty * (u * sh[1] + v * sv[1]) - u * tanel
        for j in range(m - 1, -1, -1):
            if q[j] > top: top = q[j]
            d = top - q[j]
            if d > 0: lit[i, j] = np.exp(-d / EPS)
    flat = 2 * L * S[2] / (S[2] + V[2]) + (1 - L) * S[2]; n1, n2 = Ef.shape; I = np.empty((n1, n2))
    for i in range(n1):
        for j in range(n2):
            E, N = Ef[i, j] - dx, Nf[i, j] - dy
            h = _spl(hc, hk, np.sqrt(E * E + N * N))[0]; pE, pN = E - h * w[0], N - h * w[1]
            h = _spl(hc, hk, np.sqrt(pE * pE + pN * pN))[0]; pE, pN = E - h * w[0], N - h * w[1]
            rp = np.sqrt(pE * pE + pN * pN); dh = _spl(hc, hk, rp)[1]; rs = max(rp, 1e-6)
            hx, hy = dh * pE / rs + tx, dh * pN / rs + ty; nr = np.sqrt(1 + hx * hx + hy * hy)
            mu0 = max((-hx * S[0] - hy * S[1] + S[2]) / nr, 0.0); mu = max((-hx * V[0] - hy * V[1] + V[2]) / nr, 1e-3)
            refl = 2 * L * mu0 / (mu0 + mu + 1e-9) + (1 - L) * mu0
            y = min(max((pE * sv[0] + pN * sv[1]) / FS + c0, 0.0), m - 1.0); x = min(max((pE * sh[0] + pN * sh[1]) / FS + c0, 0.0), m - 1.0)
            i0, j0 = min(int(y), m - 2), min(int(x), m - 2); fy, fx = y - i0, x - j0
            li = (1 - fy) * ((1 - fx) * lit[i0, j0] + fx * lit[i0, j0 + 1]) + fy * ((1 - fx) * lit[i0 + 1, j0] + fx * lit[i0 + 1, j0 + 1])
            alb = 1 + _spl(ac, ak, rp)[0] + np.exp(-0.5 * ((rp - b0) / b1)**2) * (h1 * pE + h2 * pN) / rs
            I[i, j] = gain * (1 + bx * Ef[i, j] / 10 + by * Nf[i, j] / 10) * alb * (refl * li + fs * flat * (1 - li)) / flat
    return I


def render(M, W, hcs, acs, gain, fs, dx, dy, bx=0.0, by=0.0, tilt=(0.0, 0.0), harm=(0.0, 0.0)):
    I = _kernel(np.ascontiguousarray(hcs.c), M.HK.astype(float), np.ascontiguousarray(acs.c), M.AK.astype(float), W.m, float(M.FS), M.EPS, W.Ef, W.Nf, float(dx), float(dy),
                W.w, W.sh, W.sv, float(W.tanel), W.S, W.Vw, float(W.L), float(gain), float(fs), float(bx), float(by), float(tilt[0]), float(tilt[1]),
                float(harm[0]), float(harm[1]), float(M.BUMP[0]), float(M.BUMP[1]))
    n = W.n; return gaussian_filter(I, W.sig_psf, mode='nearest').reshape(n, M.SUB, n, M.SUB).mean(axis=(1, 3))


if __name__ == '__main__':
    import time, sites as S, fitlib as L; M = L.M; rng = np.random.default_rng(1)
    for s in ('012', '066', 'sept11'):
        V, D, b = S.load(s); W = L.prepare(V, D, b); worst = 0; ta = tb = 0
        for k in range(40):
            w = W[k % len(W)]; h = M.hspline(L.shape_start(('shallow', 'generic', 'deep')[k % 3]) * rng.uniform(.8, 1.2)); a = M.aspline(rng.normal(size=len(M.AK) - 1) * .1)
            z = (1.0, .05, *rng.normal(size=2), .02, -.03, rng.normal(size=2) * .15, rng.normal(size=2) * .1)
            t = time.time(); A = w.render(h, a, *z); t2 = time.time(); B = render(M, w, h, a, *z); t3 = time.time()
            if k: ta += t2 - t; tb += t3 - t2
            worst = max(worst, np.abs(A - B).max())
        print(s, 'largest difference', worst, 'time ratio', round(ta / tb, 1))
