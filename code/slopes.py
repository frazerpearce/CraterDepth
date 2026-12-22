"""Local ground slope at each crater, measured WITHOUT the crater: python slopes.py -> results/slopes.csv

The radial fits cannot separate the tilt of the ground from crater depth (each view has a free gain, so the brightness of the
surrounding ground carries no weight there). This script uses exactly that discarded information.
  far slope   plane through the global LOLA elevation model (LDEM, 128 pixels per degree, about 237 m), 3 x 3 pixels round the crater,
              stored in data/lola_ldem_3x3.csv;
  near slope  far slope + the relative tilt that explains, over all views together, the brightness of the ground round the crater
              (1.25 R_ref < r < 3 R_ref) relative to the surrounding +-200 m, for lunar-Lambert reflectance and one albedo ratio
              common to the views. The view-to-view residual sets the noise. A weak prior (relative tilt 0 +- 0.08 per
              component) covers sites whose views share one Sun azimuth.
Slopes are dh/dE and dh/dN. Error: least-squares, rescaled by the residual scatter, with a floor of 0.03 per component."""
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import sites as S, model as M
LDEM = pd.read_csv(S.DATA / 'lola_ldem_3x3.csv', dtype={'site': str}, float_precision='round_trip')
PRIOR, FLOOR = 0.08, 0.03       # PRIOR: about twice the rms (0.042) of near_E - far_E over the 11 sites, found with a loose 0.15 prior


def far_slope(site):
    g = LDEM[LDEM.site == site].sort_values(['row', 'col']); z = g.z_m.values.reshape(3, 3); p = g.pixel_m.iloc[0]; lat = S.latlon(site)[0]
    E, N = np.meshgrid([-1, 0, 1], [1, 0, -1]); E = E * p * np.cos(np.radians(lat)); N = N * p
    q = np.linalg.lstsq(np.c_[np.ones(9), E.ravel(), N.ravel()], z.ravel(), rcond=None)[0]
    return q[1:]


def refl(v, t):
    """Lunar-Lambert reflectance of a plane with slope t = (dh/dE, dh/dN)."""
    el, az, e, sc = np.radians([v['el'], v['az'], v['e'], v['scaz']])
    Sv = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]); Vw = np.array([np.sin(e) * np.sin(sc), np.sin(e) * np.cos(sc), np.cos(e)])
    n = np.array([-t[0], -t[1], 1.0]); n = n / np.linalg.norm(n); L = M.lunar_L(v['phase'])
    m0, m = max(n @ Sv, 1e-3), max(n @ Vw, 1e-3)
    return 2 * L * m0 / (m0 + m) + (1 - L) * m0


def ratio(v, r1, r2, far=200.0):
    a = v['img']; yy, xx = np.indices(a.shape); r = np.hypot(xx - v['x0'], yy - v['y0']) * 0.5; ok = np.isfinite(a) & (a > 0)
    near = ok & (r > r1) & (r < r2); wide = ok & (r > 1.5 * r2) & (r < far)
    return a[near].mean() / a[wide].mean()


def near_slope(V, far, R, k=(1.25, 3.0)):
    rho = np.log([ratio(v, k[0] * R, k[1] * R) for v in V])
    f = lambda p, s=1.0: np.r_[(rho - [p[0] + np.log(refl(v, far + p[1:]) / refl(v, far)) for v in V]) / s, p[1:] / PRIOR]
    s = 0.03                                             # starting noise: 3% in the brightness ratio
    for _ in range(5):
        r = least_squares(f, np.zeros(3), args=(s,)); n = len(V)
        s = max(0.02, np.sqrt((r.fun[:n] ** 2).sum() * s**2 / max(n - 1, 1)))
    cov = np.linalg.inv(r.jac.T @ r.jac)
    return far + r.x[1:], np.maximum(np.sqrt(np.diag(cov)[1:]), FLOOR), s, r.x[0]


def slope_az(t): return np.degrees(np.arctan(np.hypot(*t))), np.degrees(np.arctan2(-t[0], -t[1])) % 360


if __name__ == '__main__':
    rows = []
    for site in S.ALL:
        V, D, _ = S.load(site); far = far_slope(site); t, e, s, A = near_slope(V, far, D / 2)
        alt = [near_slope(V, far, D / 2, k)[0] for k in ((1.5, 3.0), (1.25, 4.0), (1.5, 5.0))]
        rows.append(dict(site=site, n_views=len(V), far_E=far[0], far_N=far[1], far_deg=slope_az(far)[0], far_az=slope_az(far)[1], near_E=t[0], near_N=t[1],
                         sig_E=e[0], sig_N=e[1], near_deg=slope_az(t)[0], near_az=slope_az(t)[1], noise=s, albedo_ratio=np.exp(A),
                         annulus_rms_E=np.std([a[0] for a in alt] + [t[0]]), annulus_rms_N=np.std([a[1] for a in alt] + [t[1]])))
    T = pd.DataFrame(rows).round(3); T.to_csv(S.RESULTS / 'slopes.csv', index=False); print(T.to_string(index=False))
