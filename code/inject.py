"""Injection-recovery on real ground near each crater: python inject.py [site,site] -> results/injection.csv
Synthetic craters of known d/D (age-model wall and rim shape, D = D_ref) are multiplied into the real post-impact images at N_POS places
45-150 m from the crater, the same place in every view, then fitted exactly like the real crater. The images keep their noise, small craters,
roughness, Sun angles and registration error; each view's centre is jittered by 0.4 m rms. Ground tilt: slopes.near_slope is measured at the
place; the crater is injected on that slope plus a random error drawn from its sigma, and fitted at the measured slope. The crater carries the
radial and first-harmonic albedo pattern of the site's own fit. It does NOT test non-axisymmetric crater shapes or irregular ejecta, and the
injected and fitted photometry are the same. mode 'free' repeats some cases with a free tilt (bound +-0.6)."""
import os, sys, zlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_v, '1')
from multiprocessing import Pool
import sites as S
TRUTH, N_POS = (0.05, 0.10, 0.15, 0.20, 0.30), 8      # 4 places at 067 and sept11, whose fits are the slowest


def profile(r, R, dd):
    """Zero-age profile of Fassett et al. (2022) with the depth ratio as a parameter."""
    import numpy as np
    D = 2 * R; rim = 0.0368 * D; floor = (0.0368 - dd) * D; q = np.asarray(r) / R; u = np.clip((np.minimum(q, 1) - .1) / .9, 0, 1)
    qe = np.clip(q, 1, 3); return np.where(q <= 1, floor + (rim - floor) * u * u * (3 - 2 * u), rim * qe**-3.6 * .5 * (1 + np.cos(np.pi * (qe - 1) / 2)))


def job(a):
    import numpy as np, fitlib as L, slopes as SL; M = L.M
    site, pos = a; V, D, b = S.load(site); rng = np.random.default_rng(zlib.crc32(f'{site}-{pos}'.encode())); far = SL.far_slope(site); R = D / 2
    fits = S.load_fits(site)[0]['x']
    for _ in range(300):                                   # a place whose fit window is fully inside every image
        d, az = rng.uniform(max(45, 3.2 * D), max(150, 5 * D)), rng.uniform(0, 2 * np.pi); Q = []
        for v in V:
            w = dict(v); w['x0'] = v['x0'] + 2 * d * np.sin(az); w['y0'] = v['y0'] - 2 * d * np.cos(az); h = int(2 * 1.6 * D) + 8
            x, y = int(round(w['x0'])), int(round(w['y0'])); c = w['img'][max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1]
            if c.shape != (2 * h + 1, 2 * h + 1) or not np.isfinite(c).all(): break
            Q.append(w)
        if len(Q) == len(V): break
    else: return []
    t, sg, *_ = SL.near_slope(Q, far, R); true = t + rng.normal(size=2) * sg; jit = rng.normal(size=(len(Q), 2)) * 0.4; rows = []
    for dd in TRUTH:
        Z = []
        for w, j in zip(Q, jit):
            L.configure(D, 1); nh, na = len(M.HK) - 1, len(M.AK) - 1
            hcs = M.hspline(profile(M.HK, R, dd)[:-1] - profile(M.HK, R, dd)[-1]); acs = M.aspline(fits[nh:nh + na]); hm = fits[nh + na + 2:nh + na + 4]; z0 = M.aspline(np.zeros(na))
            u = dict(w); W1 = M.View(u); args = (0.1, *j)
            q = W1.render(hcs, acs, 1.0, *args, tilt=true, harm=hm) / W1.render(M.hspline(np.zeros(nh)), z0, 1.0, *args, tilt=true)
            img = w['img'].copy(); n = W1.n; x, y = int(round(w['x0'])), int(round(w['y0'])); img[y - n // 2:y + n // 2 + 1, x - n // 2:x + n // 2 + 1] *= q; u['img'] = img; Z.append(u)
        td = L.F.derived((profile(M.HK, R, dd)[:-1] - profile(M.HK, R, dd)[-1]))
        W = L.prepare(Z, D, b)
        for mode in ('ext', 'free') if dd in (0.10, 0.20) else ('ext',):
            o = min((L.fit(W, None if mode == 'free' else t, st) for st in ('generic', 'deep')), key=lambda o: o['cost'])
            rows.append(dict(site=site, pos=pos, mode=mode, dD_nominal=dd, dD_true=td['d_over_D'], depth_true=td['depth_rim_floor'], dD_fit=o['d_over_D'], depth_fit=o['depth_rim_floor'], D_true=td['D_rim'], D_fit=o['D_rim'],
                             rim_true=td['rim_height'], rim_fit=o['rim_height'], chi2=o['chi2'], converged=o['converged'], tilt_true_E=true[0], tilt_true_N=true[1], tilt_E=o['tilt'][0], tilt_N=o['tilt'][1]))
    return rows


if __name__ == '__main__':
    import pandas as pd
    if len(sys.argv) > 1: print('note: results/injection.csv will hold only the craters named')
    todo = sys.argv[1].split(',') if len(sys.argv) > 1 else S.ALL; order = sorted(todo, key=lambda s: s not in ('067', '066', 'sept11')); T = []
    with Pool(int(os.environ.get('JOBS') or os.cpu_count()), maxtasksperchild=1) as p:
        for r in p.imap_unordered(job, [(s, i) for s in order for i in range(4 if s in ('067', 'sept11') else N_POS)], chunksize=1):
            T += r; print(len(T), r[0]['site'] if r else 'no place', flush=True)
            pd.DataFrame(T).sort_values(['site', 'mode', 'dD_nominal', 'pos']).round(4).to_csv(S.RESULTS / 'injection.csv', index=False)
