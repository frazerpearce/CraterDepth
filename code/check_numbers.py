"""Numbers quoted in the text of the paper, recomputed from results/: python check_numbers.py
Prints section, quantity, quoted value and computed value, and marks every line that does not round to the quoted value.
Table 1 is results/table1.tex. Known exceptions are described in the README."""
import json, numpy as np, pandas as pd
from scipy.stats import beta
import sites as S, fitlib as L
M = L.M; bad = 0


def line(sec, what, quoted, value, nd=2):
    global bad
    q, v = np.atleast_1d(quoted).astype(float), np.atleast_1d(value).astype(float); ok = len(q) == len(v) and np.all(np.abs(q - v) <= 0.5001 * 10.0**-nd); bad += not ok
    print(f"{'ok ' if ok else 'DIFF'} {sec:5s} {what:66s} {', '.join(f'{x:.{nd}f}' for x in q):>24s}   {', '.join(f'{x:.{nd + 2}f}' for x in v)}")


T = pd.read_csv(S.RESULTS / 'depths.csv', dtype={'site': str}).set_index('site'); I = pd.read_csv(S.RESULTS / 'injection.csv', dtype={'site': str}); I['e'] = I.dD_fit - I.dD_true
J = json.load(open(S.RESULTS / 'sample_statistics.json')); Z = json.load(open(S.RESULTS / 'stereo_066.json')); H = pd.read_csv(S.RESULTS / 'shadows_066.csv'); Q = pd.read_csv(S.RESULTS / 'slopes.csv', dtype={'site': str}).set_index('site')
U = T[~T.quality.str.startswith('unusable')]; X, Y = I[I['mode'] == 'ext'], I[I['mode'] == 'free']; r = T.loc['066']; good = U[U.quality == 'good']
deg = lambda e, n: np.degrees(np.arctan(np.hypot(e, n))); az = lambda e, n: np.degrees(np.arctan2(-e, -n)) % 360
C = pd.read_csv(S.DATA / 'speyerer2016_catalogue.csv'); P = pd.read_csv(S.DATA / 'positions.csv').set_index('row')

line('2.1', 'catalogue rows', 222, len(C), 0); line('2.1', 'catalogue diameters (m)', [1.2, 16], [C.diam_m.min(), C.diam_m.max()], 1)
line('2.1', 'new crater at 066 from the catalogued position (m)', 184, P.offset_m[66], 0); line('2.1', 'views per Speyerer site, smallest and largest', [1, 12], [T.n_views[S.SPEYERER].min(), T.n_views[S.SPEYERER].max()], 0)
line('2.3', 'slope error per component', [.03, .08], [Q[['sig_E', 'sig_N']].min().min(), Q[['sig_E', 'sig_N']].max().max()])
line('2.3', '066 slope (deg) and azimuth, this method', [15.8, 159], [deg(r.tilt_E, r.tilt_N), az(r.tilt_E, r.tilt_N)], 0); line('2.3', '066 slope (deg), stereo model', 11.3, Z['measured']['dem1']['slope_deg'], 1); line('2.3', '066 slope azimuth, stereo model', 163, Z['measured']['dem1']['downslope_az'], 0)
line('3.1', 'largest mean error of the synthetic craters (quoted: below 0.01)', .01, X.groupby('dD_nominal').e.mean().abs().max()); line('3.1', 'scatter of the synthetic craters', .02, X.groupby('dD_nominal').e.std().mean())
line('3.1', 'number at d/D 0.20, and recovered below 0.15', [80, 0], [(X.dD_nominal == .2).sum(), (X[X.dD_nominal == .2].dD_fit < .15).sum()], 0)
w = X[(X.dD_nominal == .1) & (X.dD_fit > .15)]; line('3.1', 'number at d/D 0.10 recovered above 0.15', 1, len(w), 0); line('3.1', '  its recovered d/D', .22, w.dD_fit.max()); line('3.1', '  its chi2', 12, w.chi2.max(), 0)
line('3.1', 'free slope, d/D 0.10: scatter, largest error', [.04, .24], [Y[Y.dD_nominal == .1].e.std(), Y[Y.dD_nominal == .1].e.abs().max()]); line('3.1', 'rim-height scatter (m), slope measured and free', [.6, .6], [(g.rim_fit - g.rim_true).std() for g in (X, Y)], 1)
line('3.2', 'smallest, largest and median d/D', [.06, .19, .11], [U.d_over_D.min(), U.d_over_D.max(), U.d_over_D.median()]); line('3.2', 'good fits, sorted', [.08, .10, .10, .12], good.d_over_D.sort_values()); line('3.2', 'good fits, mean', .10, good.d_over_D.mean())
line('3.2', 'maximum-likelihood mean and 68% range', [.12, .11, .13], [J['all'][k] for k in ('mean', 'mean_lo', 'mean_hi')]); line('3.2', 'intrinsic scatter and 68% range', [.03, .02, .04], [J['all'][k] for k in ('intrinsic', 'intrinsic_lo', 'intrinsic_hi')])
line('3.2', 'median d/D, Lambert and Lommel-Seeliger', [.09, .15], [U.dD_lambert.median(), U.dD_lommel.median()]); line('3.2', 'largest d/D, Lambert and Lommel-Seeliger', [.16, .21], [U.dD_lambert.max(), U.dD_lommel.max()])
F = {o['name']: o for o in S.load_fits('015')}; L.configure(F['main_deep']['D_ref']); q = np.linspace(0, 6.35, 500); f = lambda o: np.ptp(M.hfun(M.hspline(o['x'][:len(M.HK) - 1]), q)[0]) / 12.7
line('T1', '015 at D = 12.7 m, range over the starts', [.13, .17], [min(f(F[f'main_{s}']) for s in L.STARTS), max(f(F[f'main_{s}']) for s in L.STARTS)])
line('3.3', 'largest change and median d/D with a free slope', [.10, .13], [(U.free_dD - U.d_over_D).abs().max(), U.free_dD.median()]); line('3.3', 'cost reduction with a free slope (%)', [.5, 8.7], [-T.free_cost_change_pct.max(), -T.free_cost_change_pct.min()], 1)
s = deg(U.free_tilt_E, U.free_tilt_N); k = (s > 20) & (deg(U.tilt_E, U.tilt_N) < 10); line('3.3', 'craters needing a steep free slope, its range (deg)', [5, 20, 31], [k.sum(), s[k].min(), s[k].max()], 0)
line('3.4', '066 with a free slope', .29, r.free_dD); line('3.4', '066 free slope direction from the stereo model (deg)', 75, abs(az(r.free_tilt_E, r.free_tilt_N) - Z['measured']['dem1']['downslope_az']), 0)
line('3.4', '066 starts', [.19, .20, .42], [r.start_shallow, r.start_generic, r.start_deep]); line('3.4', '066 deep start, extra cost (%)', 3.5, 100 * (r.cost_deep / r.cost - 1), 1); g = I[I.site == '066'].groupby('mode').e.mean(); line('3.4', '066 synthetic craters, mean error, free slope', .04, g['free'])
a, b = H[~H.tip_past_centre], H[H.tip_past_centre]; line('3.4', 'shadow drops, tip short of the centre: number, range (m)', [8, 2.2, 2.6], [len(a), a.drop_below_rim_plane_m.min(), a.drop_below_rim_plane_m.max()], 1); line('3.4', 'shadow drops, tip beyond the centre (m)', [1.7, 1.8], [b.drop_below_rim_plane_m.min(), b.drop_below_rim_plane_m.max()], 1)
line('3.4', 'shadow drops on level ground (m)', [3.1, 4.2], [H.drop_level_ground_m.min(), H.drop_level_ground_m.max()], 1); line('3.4', 'stereo depth before correction, 1 m and 0.5 m (m)', [.64, .63], [Z['measured'][p]['depth'] for p in ('dem1', 'dem05')])
for p, v in (('dem1', [.21, .13, .29]), ('dem05', [.18, .09, .27])): line('3.4', f'stereo d/D and 68% range, {p}', v, [Z['calibration'][p][k] for k in ('dD', 'dD_p16', 'dD_p84')])
line('3.4', '066 over the Fassett et al. (2022) value', 1.7, r.d_over_D / .11, 1); line('4.1', 'craters within 1 sigma of Fassett et al. (2022)', 7, (abs(U.d_over_D - U.fassett) < U.d_over_D_err).sum(), 0)
line('4.2', '95% limits on the deep fraction, 0 and 1 of 10 (%)', [26, 39], [100 * (1 - .05**.1), 100 * beta.ppf(.95, 2, 9)], 0)
print(f'\n{bad} line(s) differ from the quoted value')
