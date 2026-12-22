"""Figures 1 to 3 of the paper: python figures.py -> figures/fig{1_injection,2_depth_diameter,3_site066}.png
Inputs, all in results/: depths.csv, injection.csv, fits/066.json, shadows_066.csv, stereo_066.json.
Limits: 'poor' fits are open symbols, the unusable 17 March fit is a cross with no error bar; error bars are 1 sigma as in summarise.py."""
import json, numpy as np, pandas as pd, sites as S, fitlib as L; M = L.M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = S.FIGURES; OUT.mkdir(exist_ok=True); plt.rcParams.update({'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 7.5, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True})
B, R, G = '#0072B2', '#D55E00', '0.55'
T = pd.read_csv(S.RESULTS / 'depths.csv', dtype={'site': str}); I = pd.read_csv(S.RESULTS / 'injection.csv', dtype={'site': str})
fas = lambda ax: ax.plot([5, 10, 10, 40, 40, 100, 100, 200, 200, 400], [.10, .10, .11, .11, .13, .13, .15, .15, .17, .17], 'k--', lw=1.3, label='Fassett et al. (2022)', zorder=1)
kind = lambda q: q.split(':')[0]

# d/D against diameter
fig, ax = plt.subplots(figsize=(7.0, 4.1)); fas(ax)
H = [(42, .083, .014), (49, .14, .129), (75, .080, .006), (108, .146, .015), (109, .094, .009), (166, .215, .016), (177, .137, .008), (190, .115, .011), (196, .131, .014)]     # Hoover et al. (2024) Table 2, without SEPTIMPACT
ax.errorbar(*zip(*[h[:2] for h in H]), yerr=[h[2] for h in H], fmt='D', c=G, ms=4, lw=.8, label='Hoover et al. (2024), stereo')
ax.errorbar(28, .184, yerr=.037, fmt='D', c=G, mfc='w', ms=5, lw=.8, label='Hoover et al. (2024), 11 Sep 2013 crater')
OFF = {'213': (5, -10), '012': (-20, -10), '068': (-20, 5), '063': (-8, -30), '058': (4, -22), '066': (6, 3), '015': (-20, 5), '067': (6, 3), 'sept11': (6, 6), 'fujii': (6, -10), 'march17': (-2, -11)}
for _, r in T.iterrows():
    c = R if r.site in S.FLASH else B; k = kind(r.quality)
    if k == 'unusable': ax.plot(r.D_rim, r.d_over_D, 'x', c=c, ms=6)
    else: ax.errorbar(r.D_rim, r.d_over_D, xerr=r.D_rim_err, yerr=r.d_over_D_err, fmt='s' if c == R else 'o', c=c, mfc='w' if k == 'poor' else c, ms=6, lw=1, zorder=3)
    ax.annotate(r.label, (r.D_rim, r.d_over_D), xytext=OFF[r.site], textcoords='offset points', fontsize=7, color=c)
ax.plot([], [], 'o', c=B, label='new craters, this work'); ax.plot([], [], 's', c=R, label='flash-linked craters, this work'); ax.plot([], [], 'o', c=B, mfc='w', label='poor fit'); ax.plot([], [], 'x', c=R, label='unusable fit')
ax.set(xscale='log', xlim=(6.5, 230), ylim=(0, .37), xlabel='rim diameter $D$ (m)', ylabel='rim-to-floor depth / diameter $d/D$'); ax.set_xticks([10, 20, 50, 100, 200], ['10', '20', '50', '100', '200']); ax.minorticks_off(); ax.legend(ncol=2, loc='upper right', frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'fig2_depth_diameter.png', dpi=250); plt.close(fig)

# injection recovery
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True); rng = np.random.default_rng(0)
for ax, m, t in zip(axs, ('ext', 'free'), ('slope measured outside the crater', 'slope left free')):
    g = I[I['mode'] == m]; ax.plot([0, .4], [0, .4], 'k-', lw=.7); ax.plot(g.dD_true + rng.uniform(-.006, .006, len(g)), g.dD_fit, '.', c=B if m == 'ext' else R, ms=3.5, alpha=.45)
    for v, h in g.groupby('dD_nominal'): q = h.dD_fit.quantile([.16, .5, .84]).values; ax.errorbar(h.dD_true.mean() + .013, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt='ks', ms=4, capsize=2)
    ax.set(xlim=(0, .36), ylim=(0, .45), xlabel='true $d/D$ of synthetic crater', title=t); ax.title.set_fontsize(9)
axs[0].set_ylabel('recovered $d/D$'); fig.tight_layout(); fig.savefig(OUT / 'fig1_injection.png', dpi=250); plt.close(fig)

# 066: profiles and depth estimates
F = S.load_fits('066'); q = {o['name']: o for o in F}; L.configure(S.D066); nh = len(M.HK) - 1; r = np.linspace(0, 15, 400); prof = lambda o: M.hfun(M.hspline(o['x'][:nh]), r)[0]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), width_ratios=(1.25, 1)); ax = axs[0]; V = np.array([prof(o) for o in F if not o['name'].startswith(('free', 'main'))])
ax.fill_between(r, V.min(0), V.max(0), color=B, alpha=.22, lw=0, label='range of variants'); ax.plot(r, prof(F[0]), c=B, lw=2, label='adopted fit')
fr = min((q[f'free_{s}'] for s in ('shallow', 'generic', 'deep')), key=lambda o: o['cost']); ax.plot(r, prof(fr), c=R, lw=1.2, ls='-.', label='slope left free'); ax.plot(r, prof(q['main_deep']), c=G, lw=1.2, ls=':', label='second minimum (deep start)')
D = F[0]['D_rim']; import inject; ax.plot(r, inject.profile(r, D / 2, .11), 'k--', lw=1.2, label='$d/D=0.11$'); ax.set(xlabel='radius (m)', ylabel='height (m)', xlim=(0, 15)); ax.legend(frameon=False, loc='lower right')
ax = axs[1]; t = T.set_index('site').loc['066']; sh = pd.read_csv(S.RESULTS / 'shadows_066.csv'); J = json.load(open(S.RESULTS / 'stereo_066.json'))['calibration']; y = 0
s = sh[~sh.tip_past_centre]; p = [('image fit', t.d_over_D, t.d_over_D_err, t.d_over_D_err, 'o', B), ('stereo, 1 m', J['dem1']['dD'], J['dem1']['dD'] - J['dem1']['dD_p16'], J['dem1']['dD_p84'] - J['dem1']['dD'], 's', 'k'), ('stereo, 0.5 m', J['dem05']['dD'], J['dem05']['dD'] - J['dem05']['dD_p16'], J['dem05']['dD_p84'] - J['dem05']['dD'], 's', 'k')]
for i, (n, v, a, b, m, c) in enumerate(p): ax.errorbar(v, -i, xerr=[[a], [b]], fmt=m, c=c, capsize=3)
v = s.drop_below_rim_plane_m / D; ax.plot(v, np.full(len(v), -3.), '>', c=R, ms=5, mfc='w'); ax.plot(fr['d_over_D'], -4, 'x', c=R); ax.axvline(.11, c='k', ls='--', lw=1.2)
ax.set_yticks(range(0, -5, -1), [x[0] for x in p] + ['shadows (lower limits)', 'image fit, slope free']); ax.set(xlim=(0, .36), ylim=(-4.6, .6), xlabel='$d/D$ of 066'); fig.tight_layout(); fig.savefig(OUT / 'fig3_site066.png', dpi=250); plt.close(fig)

