"""Crater measurement on a terrain model: azimuthal mean about a refined centre, pre-impact plane fitted to 2-4 R, rim = highest point of the
profile near R, floor = lowest point inside it, depth = rim - floor, D_rim = 2 r_rim."""
import numpy as np, rasterio
from scipy.optimize import minimize


class Grid:
    """Raster with north-up geometry. The centre of pixel (r, c) is at x = x0 + (c + .5) dx, y = y0 - (r + .5) dx."""
    def __init__(self, a, x0, y0, dx): self.a, self.x0, self.y0, self.dx = np.asarray(a, float), float(x0), float(y0), float(dx)

    def xy(self):
        ny, nx = self.a.shape
        return self.x0 + (np.arange(nx) + .5) * self.dx, self.y0 - (np.arange(ny) + .5) * self.dx


def read(path):
    with rasterio.open(path) as d: return Grid(d.read(1), d.transform.c, d.transform.f, d.transform.a)


def _plane(E, N, z, m, iters=4):
    p = np.zeros(3)
    for _ in range(iters):
        A = np.c_[np.ones(m.sum()), E[m], N[m]]
        p = np.linalg.lstsq(A, z[m], rcond=None)[0]
        res = z - (p[0] + p[1] * E + p[2] * N)
        s = 1.4826 * np.nanmedian(np.abs(res[m])) + 1e-6
        m = m & (np.abs(res) < 3 * s)
    return p


def _azimean(r, z, edges, nmin=3):
    k = np.digitize(r, edges) - 1; nb = len(edges) - 1; ok = (k >= 0) & (k < nb) & np.isfinite(z)
    s = np.bincount(k[ok], z[ok], nb); n = np.bincount(k[ok], None, nb)
    prof = np.where(n >= nmin, s / np.maximum(n, 1), np.nan)
    return 0.5 * (edges[1:] + edges[:-1]), prof, n


def _window(G, xc, yc, half):
    x, y = G.xy()
    ci = np.where(np.abs(x - xc) <= half)[0]; ri = np.where(np.abs(y - yc) <= half)[0]
    if len(ci) < 5 or len(ri) < 5: return None
    sub = G.a[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1]
    E, N = np.meshgrid(x[ci[0]:ci[-1] + 1] - xc, y[ri[0]:ri[-1] + 1] - yc)
    return E, N, sub


def measure(G, xc, yc, D0, refine=True, err=None, r_bounds=(0.7, 1.4), max_shift=None, nsec=8):
    """Profile measurement about (xc, yc). D0 = prior diameter (m).
    Constrained, because a free centre and radius move from 066 to a degraded crater of about 40 m lying 15 m to the south-east:
      - the centre may move at most max_shift (default 0.35 R0) from the INPUT centre, in total;
      - the rim is searched only in r_bounds x R0 (absolute, from the prior; flagged when it sits on a bound);
      - the pre-impact plane is fitted (robustly) to 2-4 R with R = the measured rim radius after the first pass.
    Returns a dict of scalars + profile arrays; ok=False with a reason on failure."""
    R0 = D0 / 2; bw = max(G.dx / 2, 0.25)
    ms = 0.35 * R0 if max_shift is None else max_shift
    x_in, y_in = xc, yc
    Rpl = R0                                                         # radius scale for the plane annulus
    rlo, rhi = r_bounds[0] * R0, r_bounds[1] * R0
    for it in range(2):
        half = 4 * max(Rpl, R0) + ms + 2 * G.dx
        w = _window(G, x_in, y_in, half)
        if w is None: return dict(ok=False, reason='outside DTM', x=xc, y=yc)
        E0, N0, z = w; good = np.isfinite(z)
        def frame(cx, cy):
            E, N = E0 - (cx - x_in), N0 - (cy - y_in); return E, N, np.hypot(E, N)
        E, N, r = frame(xc, yc)
        ann = good & (r >= 2 * Rpl) & (r <= 4 * Rpl)
        inner = good & (r <= 1.3 * R0)
        if ann.sum() < 30 or inner.sum() < 0.9 * (np.pi * (1.3 * R0 / G.dx)**2):
            return dict(ok=False, reason=f'insufficient valid DTM pixels (inner {inner.mean():.0%} of box)', x=xc, y=yc)
        p = _plane(E, N, z, ann)
        zz = z - (p[0] + p[1] * E + p[2] * N)
        if refine:
            ce = np.arange(0, 1.3 * R0 + bw, bw)
            def cost(d):
                if np.hypot(d[0], d[1]) > ms: return 1e9 + np.hypot(d[0], d[1])
                rr = np.hypot(E0 - d[0], N0 - d[1]); m = good & (rr <= 1.3 * R0)
                if m.sum() < 20: return 1e9
                _, pr, _ = _azimean(rr[m], zz[m], ce, 1)
                k = np.minimum((rr[m] / bw).astype(int), len(pr) - 1)
                v = np.nanmean((zz[m] - pr[k])**2)
                return v if np.isfinite(v) else 1e9
            g = np.arange(-ms, ms + 1e-9, max(ms / 4, G.dx / 2))
            c0 = min(((cost((a, b)), a, b) for a in g for b in g))
            res = minimize(cost, [c0[1], c0[2]], method='Nelder-Mead', options=dict(xatol=0.05, fatol=1e-6, maxiter=200))
            d = res.x if res.fun <= c0[0] else np.array([c0[1], c0[2]])
            if np.hypot(*d) > ms: d = d * ms / np.hypot(*d)
            xc, yc = x_in + d[0], y_in + d[1]
            E, N, r = frame(xc, yc)
            ann = good & (r >= 2 * Rpl) & (r <= 4 * Rpl)
            if ann.sum() < 30: return dict(ok=False, reason='insufficient plane annulus after centring', x=xc, y=yc)
            p = _plane(E, N, z, ann); zz = z - (p[0] + p[1] * E + p[2] * N)
        edges = np.arange(0, 4 * max(Rpl, R0) + bw, bw)
        rc, prof, n = _azimean(r[good], zz[good], edges)
        band = (rc >= rlo) & (rc <= rhi) & np.isfinite(prof)
        if not band.any(): return dict(ok=False, reason='no rim band', x=xc, y=yc)
        i = np.where(band)[0][np.nanargmax(prof[band])]
        r_rim, h_rim = rc[i], prof[i]
        Rpl = r_rim
    rim_at_bound = bool(r_rim <= rlo + bw or r_rim >= rhi - bw)
    inside = rc <= r_rim
    if not np.isfinite(prof[inside]).any(): return dict(ok=False, reason='no valid profile inside rim', x=xc, y=yc)
    floor = np.nanmin(prof[inside])
    cen = good & (r <= 0.5 * r_rim)
    pix_floor = np.nanmin(zz[cen]) if cen.any() else np.nan
    secs = []
    th = np.arctan2(E, N) % (2 * np.pi)
    bandr = (rc >= rlo) & (rc <= rhi)
    for s_ in range(nsec):
        m = good & (th >= 2 * np.pi * s_ / nsec) & (th < 2 * np.pi * (s_ + 1) / nsec)
        _, ps, _ = _azimean(r[m], zz[m], edges, 1)
        ok_r, ok_f = np.isfinite(ps[bandr]).any(), np.isfinite(ps[inside]).any()
        secs.append(np.nanmax(ps[bandr]) - np.nanmin(ps[inside]) if ok_r and ok_f else np.nan)
    secs = np.array(secs, float); fs = np.isfinite(secs).any()
    slope = np.degrees(np.arctan(np.hypot(p[1], p[2])))
    out = dict(ok=True, x=xc, y=yc, shift=float(np.hypot(xc - x_in, yc - y_in)), rim_at_bound=rim_at_bound,
               valid_inside_rim=float(good[r <= r_rim].mean()),
               D_rim=2 * r_rim, rim_height=h_rim, floor=floor,
               depth_rim_floor=h_rim - floor, depth_below_surface=-floor, d_over_D=(h_rim - floor) / (2 * r_rim),
               depth_rim_minpixel=h_rim - pix_floor,
               sector_depth_sd=float(np.nanstd(secs)) if fs else np.nan,
               sector_depth_min=float(np.nanmin(secs)) if fs else np.nan,
               sector_depth_max=float(np.nanmax(secs)) if fs else np.nan,
               plane_dzdE=p[1], plane_dzdN=p[2], plane_slope_deg=slope,
               plane_downslope_az=float(np.degrees(np.arctan2(-p[1], -p[2])) % 360),
               n_inner=int((good & (r <= r_rim)).sum()), post=G.dx, r=rc, h=prof, n=n)
    if err is not None:
        we = _window(err, xc, yc, r_rim)
        if we is not None:
            ee = we[2][np.hypot(we[0], we[1]) <= r_rim]
            out['tri_err_mean'] = float(np.nanmean(ee)) if np.isfinite(ee).any() else np.nan
    return out


def regional_slope(G, xc, yc, half=50.0, exclude=None):
    w = _window(G, xc, yc, half)
    if w is None: return dict(dzdE=np.nan, dzdN=np.nan, slope_deg=np.nan, downslope_az=np.nan)
    E, N, z = w; m = np.isfinite(z)
    if exclude: m &= np.hypot(E, N) > exclude
    p = _plane(E, N, z, m)
    return dict(dzdE=p[1], dzdN=p[2], slope_deg=float(np.degrees(np.arctan(np.hypot(p[1], p[2])))),
                downslope_az=float(np.degrees(np.arctan2(-p[1], -p[2])) % 360))


def safe_measure(*a, **k):
    """measure() that never raises: failures come back as ok=False with the exception text."""
    try:
        return measure(*a, **k)
    except Exception as e:                                          # noqa: BLE001
        return dict(ok=False, reason=f'{type(e).__name__}: {e}')
