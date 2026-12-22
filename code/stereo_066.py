"""Stereo depth of site 066, calibrated with synthetic craters: python stereo_066.py -> results/stereo_066.json, stereo_066_measurements.csv
Terrain models (data/stereo_066): real_<pair>_<posting>, and the same after a synthetic crater of d/D 0.10 (tmpl010) or 0.29 (pc029) was rendered into
the images at four quiet places before the stereo matching. dem1 = 1 m posting, dem05 = 0.5 m. Pair A = M1161808188LE + M1161822430RE,
pair B = M1161808188LE + M1192424941RE. The third pair has too few valid points at the crater to be measured.
Synthetic craters are measured on (model with crater - model without), which removes the ground that was there already.
A straight line through the two mean recovered depths converts the measured depth of 066 to a true depth. The 68% range is a Monte Carlo over the
measurement error (scatter between the pairs and 0.25 m, in quadrature) and the standard errors of the two means."""
import json, numpy as np, pandas as pd, sites as S, dem_measure as DM
POSTS, PAIRS, D, PREC = ('dem1', 'dem05'), 'AB', S.D066, 0.25
IN = S.DATA / 'stereo_066'; P = json.load(open(IN / 'inputs.json')); KEEP = ('x', 'y', 'D_rim', 'rim_height', 'floor', 'depth_rim_floor', 'd_over_D', 'ok', 'reason')

if __name__ == '__main__':
    rows = []
    for pair in PAIRS:
        for post in POSTS:
            G = DM.read(IN / f'real_{pair}_{post}.tif'); x, y = P['centre_066']; m = DM.safe_measure(G, x, y, D, max_shift=4.0)
            s = DM.regional_slope(G, m.get('x', x), m.get('y', y), half=60.0, exclude=1.5 * D)
            rows.append(dict(crater='066', pair=pair, post=post, place='', true_depth=np.nan, **{k: m.get(k, np.nan) for k in KEEP}, slope_deg=s['slope_deg'], downslope_az=s['downslope_az']))
            for name, t in P['injected'].items():
                H = DM.read(IN / f'{name}_{pair}_{post}.tif'); H = DM.Grid(H.a - G.a, H.x0, H.y0, H.dx)
                for k, (x, y) in enumerate(P['injected_sites']):
                    m = DM.safe_measure(H, x, y, D); rows.append(dict(crater=name, pair=pair, post=post, place=k, true_depth=t['depth_rim_floor'], **{q: m.get(q, np.nan) for q in KEEP}))
    T = pd.DataFrame(rows); T.to_csv(S.RESULTS / 'stereo_066_measurements.csv', index=False); T = T[T.ok]; rng = np.random.default_rng(66); out = dict(measured={}, calibration={}); N = 20000
    for post in POSTS:
        g = T[T.post == post]; r = g[g.crater == '066']; d = r.depth_rim_floor.mean(); sig = float(np.hypot(r.depth_rim_floor.std(ddof=1), PREC))
        out['measured'][post] = dict(depth=d, sigma=sig, depth_by_pair=dict(zip(r.pair, r.depth_rim_floor)), slope_deg=r.slope_deg.mean(), downslope_az=r.downslope_az.mean())
        a, b = [g[g.crater == n] for n in ('tmpl010', 'pc029')]; ta, tb = a.true_depth.iloc[0], b.true_depth.iloc[0]; ma, mb = a.depth_rim_floor.mean(), b.depth_rim_floor.mean()
        true = ta + (d - ma) * (tb - ta) / (mb - ma)
        ra = rng.normal(ma, a.depth_rim_floor.std() / np.sqrt(len(a)), N); rb = rng.normal(mb, b.depth_rim_floor.std() / np.sqrt(len(b)), N); do = rng.normal(d, sig, N)
        lo, hi = np.percentile(ta + (do - ra) * (tb - ta) / (rb - ra), [16, 84])
        out['calibration'][post] = dict(recovered_tmpl010=ma, recovered_pc029=mb, true_tmpl010=ta, true_pc029=tb, true_depth=true, true_depth_p16=lo, true_depth_p84=hi, D_rim=D, dD=true / D, dD_p16=lo / D, dD_p84=hi / D)
        print(post, {k: round(v, 3) for k, v in out['calibration'][post].items()})
    json.dump(out, open(S.RESULTS / 'stereo_066.json', 'w'), indent=1, default=float)
