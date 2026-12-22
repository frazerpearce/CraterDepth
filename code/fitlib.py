"""Joint least-squares fit of one crater shape to all views.
The ground tilt is an input (results/slopes.csv); tilt=None leaves it free, with a bound of +-0.6 on each component.
The Jacobian uses the fact that each view's own parameters touch only that view."""
import time
import sites as S, model as M, fit_setup as F, fastrender as FR
import numpy as np
from scipy.optimize import least_squares
NPV, LAM_H, LAM_A, TILT_MAX, MAXIT = 6, 2.0, 3.0, 0.6, 300
STARTS = {'shallow': (1.2, 0.5), 'generic': (2.5, 0.6), 'deep': (5.0, 0.4)}     # depth, rim (m at D = 13.2 m; scaled with D)


def configure(D_ref, b=1):
    M.PIX = 0.5 * b; M.FS = M.PIX / M.SUB; M.set_scale(D_ref / 13.2)


def prepare(V, D_ref, b=1, L=None, psf=None):
    configure(D_ref, b)
    return F.setup([S.binned(v, b) for v in V] if b > 1 else V, L, psf)


def shape_start(name):
    d, r = STARTS[name]; return F.initial([], depth=d, rim=r)[:len(M.HK) - 1]


def fit(W, tilt, start='generic', x0=None, maxit=MAXIT, lam_h=LAM_H):
    nh, na, nv = len(M.HK) - 1, len(M.AK) - 1, len(W); s = M.HK[-1] / 15.0; free = tilt is None
    ns = nh + na + 4; it = slice(nh + na, nh + na + 2); t0 = np.zeros(2) if free else np.asarray(tilt, float)
    p0 = np.r_[shape_start(start), np.zeros(na), t0, 0, 0, np.tile([0, .05, 0, 0, 0, 0], nv)] if x0 is None else np.array(x0, float)
    if not free: p0[it] = t0
    use = np.ones(len(p0), bool); use[it] = free
    lo = np.r_[np.full(nh, -8.0 * max(s, 1)), np.full(na, -.8), [-TILT_MAX] * 2, -.5, -.5, np.tile([-1, 0, -3, -3, -1, -1], nv)]
    hi = np.r_[np.full(nh, 4.0 * max(s, 1)), np.full(na, 1.5), [TILT_MAX] * 2, .5, .5, np.tile([1, .6, 3, 3, 1, 1], nv)]
    step = np.r_[np.full(nh, 2e-3 * s), np.full(na, 1e-3), 5e-4, 5e-4, 1e-3, 1e-3, np.tile([1e-3, 1e-3, 5e-3, 5e-3, 1e-3, 1e-3], nv)]
    sizes = np.cumsum([0] + [int(w.fitmask.sum()) for w in W]); full = p0.copy(); iu = np.flatnonzero(use)

    def one(k, p, hcs, acs):
        w = W[k]; q = p[ns + NPV * k:ns + NPV * (k + 1)]
        return ((w.data - FR.render(M, w, hcs, acs, w.bg * np.exp(q[0]), *q[1:], p[it], p[nh + na + 2:ns])) / w.sigma)[w.fitmask]

    def reg(p):
        hh = np.r_[p[:nh], 0.0]; ak = p[nh:nh + na]
        return np.r_[lam_h * np.diff(hh, 2) / np.diff(M.HK)[1:], LAM_A * np.diff(np.r_[ak, 0.0], 2), LAM_A * .3 * ak[0]]

    def expand(z): p = full.copy(); p[iu] = z; return p

    def res(z):
        p = expand(z); h, a = M.hspline(p[:nh]), M.aspline(p[nh:nh + na])
        return np.r_[np.concatenate([one(k, p, h, a) for k in range(nv)]), reg(p)]

    def jac(z):
        p = expand(z); h, a = M.hspline(p[:nh]), M.aspline(p[nh:nh + na]); r0 = [one(k, p, h, a) for k in range(nv)]; g0 = reg(p)
        J = np.zeros((sizes[-1] + len(g0), len(p)))
        for j in iu:
            d = -step[j] if p[j] + step[j] > hi[j] else step[j]; q = p.copy(); q[j] += d
            if j < ns:
                hj, aj = (M.hspline(q[:nh]) if j < nh else h), (M.aspline(q[nh:nh + na]) if nh <= j < nh + na else a)
                for k in range(nv): J[sizes[k]:sizes[k + 1], j] = (one(k, q, hj, aj) - r0[k]) / d
                J[sizes[-1]:, j] = (reg(q) - g0) / d
            else:
                k = (j - ns) // NPV; J[sizes[k]:sizes[k + 1], j] = (one(k, q, h, a) - r0[k]) / d
        return J[:, iu]
    t = time.time()
    r = least_squares(res, np.clip(p0, lo + 1e-6, hi - 1e-6)[iu], jac=jac, bounds=(lo[iu], hi[iu]), x_scale='jac', ftol=1e-5, xtol=1e-5, max_nfev=maxit)
    x = expand(r.x); f = r.fun
    chi = [float(np.mean(f[sizes[k]:sizes[k + 1]] ** 2)) for k in range(nv)]
    out = dict(x=x, cost=float(r.cost), nfev=int(r.nfev), converged=r.status > 0, elapsed=time.time() - t, start=start, tilt=x[it].tolist(), tilt_free=free,
               n_views=nv, chi=chi, chi2=float(np.median(chi)))
    out.update({k: float(v) for k, v in F.derived(x[:nh]).items()}); return out


def brief(o): return {k: round(o[k], 3) for k in ('D_rim', 'depth_rim_floor', 'd_over_D', 'rim_height', 'cost', 'chi2')} | dict(nfev=o['nfev'], conv=o['converged'], sec=round(o['elapsed']), tilt=np.round(o['tilt'], 3).tolist())
