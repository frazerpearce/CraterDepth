"""Shadow depths of site 066: python shadows.py -> results/shadows_066.csv
The shadow length L is the longest run darker than 0.45 of the surrounding ground along the Sun direction, over 13 parallel lines within 1.5 m of
the crater centre, in the ten sharper views. The centres come from an earlier fit with a free slope (data/shadow_centres_066.csv).
On ground of slope t the shadow tip lies L (tan(el) - t.s) below the plane through the rim, s = unit vector towards the Sun. The tip need not be on
the floor, so each value is a lower limit on the rim-to-floor depth. drop_level_ground_m is the value if the slope were ignored."""
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
import sites as S, fitlib as L


def shadow(img, cE, cN, az, bg, thr=0.45):
    """Longest dark run (m) and the positions of its ends along the Sun direction (m, positive towards the Sun)."""
    n = img.shape[0]; sh = np.array([np.sin(az), np.cos(az)]); sv = np.array([np.cos(az), -np.sin(az)]); s = np.arange(10, -10, -0.05); best, seg = 0, None
    for o in np.arange(-1.5, 1.51, 0.25):
        E, N = cE + s * sh[0] + o * sv[0], cN + s * sh[1] + o * sv[1]
        dark = map_coordinates(np.nan_to_num(img, nan=bg), [-N / 0.5 + n // 2, E / 0.5 + n // 2], order=1) / bg < thr
        if not dark.any(): continue
        runs = np.flatnonzero(np.diff(np.r_[0, dark.astype(int), 0])).reshape(-1, 2); k = np.argmax(runs[:, 1] - runs[:, 0]); length = (runs[k, 1] - runs[k, 0]) * 0.05
        if length > best: best, seg = length, (s[runs[k, 0]], s[runs[k, 1] - 1])
    return best, seg


if __name__ == '__main__':
    C = pd.read_csv(S.DATA / 'shadow_centres_066.csv').set_index('id'); t = pd.read_csv(S.RESULTS / 'slopes.csv', dtype={'site': str}).set_index('site').loc['066']
    V, D, b = S.load('066'); rows = []
    for w in L.prepare([v for v in V if v['id'] in C.index], D, b):
        v = w.v; c = C.loc[v['id']]; length, seg = shadow(w.data, c.dx_m - w.off[0], c.dy_m - w.off[1], np.radians(v['az']), w.bg)
        length = round(length, 2); el, az = np.radians(round(v['el'], 1)), np.radians(round(v['az'])); s = np.array([np.sin(az), np.cos(az)])
        rows.append(dict(id=v['id'], el=round(v['el'], 1), az=round(v['az']), shadow_length_m=length, drop_level_ground_m=round(length * np.tan(np.radians(v['el'])), 2),
                         drop_below_rim_plane_m=round(length * (np.tan(el) - s @ np.array([t.near_E, t.near_N])), 2), sigma_slope_m=round(length * np.hypot(s[0] * t.sig_E, s[1] * t.sig_N), 2),
                         tip_past_centre=bool(round(seg[1], 2) < -1)))
    T = pd.DataFrame(rows); T.to_csv(S.RESULTS / 'shadows_066.csv', index=False); print(T.to_string(index=False))
