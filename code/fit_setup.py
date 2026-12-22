"""Set-up of the views, starting shapes and derived crater dimensions."""
import numpy as np
import model as M


def setup(views, L_override=None, psf=None):
    W = [M.View(v, L_override) for v in views]
    if psf is not None:
        for w in W: w.sig_psf = psf * w.v['gsd'] / M.FS
    return W


def initial(W, depth=2.5, rim=0.6, R=6.7):
    sc = M.HK[-1] / 15.0; depth, rim, R = depth * sc, rim * sc, R * sc
    r = M.HK[:-1]; q = r / R
    hk = np.where(q <= 1, (rim - depth) + depth * np.clip(q, 0, 1)**2, rim * np.clip(q, 1, None)**-3.6)
    hk = hk - (rim * (M.HK[-1] / R)**-3.6) * (q > 1)
    ak = np.zeros(len(M.AK) - 1)
    pv = np.tile([0.0, 0.05, 0.0, 0.0, 0.0, 0.0], (len(W), 1))
    return np.r_[hk, ak, np.zeros(4), pv.ravel()]


def derived(hk, rgrid=None):
    rgrid = np.linspace(0, M.HK[-1], 1501) if rgrid is None else rgrid
    h, _ = M.hfun(M.hspline(hk), rgrid)
    a = (rgrid >= M.HK[-1] / 3) & (rgrid <= 0.57 * M.HK[-1])          # rim search annulus (5-8.5 m at s=1)
    i = np.argmax(np.where(a, h, -np.inf))
    Rr, hr = rgrid[i], h[i]; hmin = h.min()
    return dict(R_rim=Rr, D_rim=2 * Rr, rim_height=hr, floor=hmin, depth_rim_floor=hr - hmin,
                d_over_D=(hr - hmin) / (2 * Rr), depth_below_surface=-hmin)
