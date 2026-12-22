"""Data / model / residual panels of the adopted fits: python residuals.py -> supplementary/residuals_<site>.png"""
import numpy as np, sites as S, fitlib as L; M = L.M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NM = {'march17': '17 Mar 2013', 'sept11': '11 Sep 2013', 'fujii': '23 Feb 2023'}
S.SUPP.mkdir(exist_ok=True)
for site in S.ALL:
    o = S.load_fits(site)[0]; V, D, b = S.load(site); W = L.prepare(V, D, b); nh, na = len(M.HK) - 1, len(M.AK) - 1; ns = nh + na + 4; x = o['x']; n = len(W)
    nc = min(n, 6); nb = -(-n // nc); H = nb * 5.75 + .3; fig = plt.figure(figsize=(1.75 * nc, H)); ax = np.empty((3 * nb, nc), object)
    for i in range(3 * nb):
        for j in range(nc): top = H - .3 - (i // 3) * 5.75 - .5 - (i % 3) * 1.74; ax[i, j] = fig.add_axes([(j * 1.75 + .02) / (1.75 * nc), (top - 1.71) / H, 1.71 / (1.75 * nc), 1.71 / H])
    for a in ax.flat: a.axis('off')
    for k, w in enumerate(W):
        q = x[ns + 6 * k:ns + 6 * (k + 1)]; I = w.render(M.hspline(x[:nh]), M.aspline(x[nh:nh + na]), w.bg * np.exp(q[0]), *q[1:], x[nh + na:nh + na + 2], x[nh + na + 2:ns]); r = (w.data - I) / w.sigma
        lo, hi = np.nanpercentile(w.data, [1, 99]); a = ax[3 * (k // nc):, k % nc]
        for i, im in enumerate((w.data, I)): a[i].imshow(im, cmap='gray', vmin=lo, vmax=hi)
        a[2].imshow(np.where(w.fitmask, r, np.nan), cmap='RdBu_r', vmin=-5, vmax=5)
        a[0].set_title(f"{w.v['id'][:11]}\nSun {w.v['el']:.0f}° from {w.v['az']:.0f}°\n$\\chi^2$/px {o['chi'][k]:.1f}", fontsize=7)
    fig.suptitle(f"{NM.get(site, 'Site ' + site)}: d/D {o['d_over_D']:.2f}, D {o['D_rim']:.1f} m", fontsize=9, y=1 - .05 / H); fig.savefig(S.SUPP / f'residuals_{site}.png', dpi=170); plt.close(fig)
