"""Table 1, error budget and sample statistics: python summarise.py -> results/depths.csv, fit_variants.csv, sample_statistics.json, table1.tex
Adopted: lowest-cost fit at the measured ground slope. Error on d/D (1 sigma) = quadrature sum of
  injection   rms (recovered - true) d/D of synthetic craters at that site, interpolated to the adopted d/D (slope error, ground texture, noise);
  photometry  half the difference between the Lambert and Lommel-Seeliger fits;   psf  half the difference between 0.2 and 0.5 x GSD;
  views       jackknife over the views (n > 1).
Depth error = the same relative error (+) 5%. D_rim error = largest of 5%, the scatter over the variants and half the spread of the starts. No bias correction is applied.
Flags: poor = one view, or median chi2/px > 8; fair = the starts reach depths differing by > 0.15 m; good = neither;
unusable = more than 80% of the fitted 'depth' is rim above the surroundings, i.e. there is no bowl. Unusable fits enter no statistic."""
import json, numpy as np, pandas as pd, sites as S
from scipy.stats import beta, norm

LAB = {'march17': '17 Mar 2013', 'sept11': '11 Sep 2013', 'fujii': '23 Feb 2023'}


def fassett(D):                                             # Table 2 of Fassett et al. (2022), as printed (bins)
    return 0.10 if D <= 10 else 0.11 if D <= 40 else 0.13


def inj_err(I, site, dd):
    g = I[(I.site == site) & (I['mode'] == 'ext')].assign(e=lambda d: d.dD_fit - d.dD_true).groupby('dD_nominal')
    return float(np.interp(dd, g.dD_true.mean(), g.e.apply(lambda e: np.sqrt((e**2).mean())))), float(np.interp(dd, g.dD_true.mean(), g.e.mean()))


def scatter(x, e):                                          # maximum-likelihood mean and intrinsic scatter, 68% range by profile likelihood
    x, e = np.array(x), np.array(e); nll = lambda m, s: -norm.logpdf(x, m, np.hypot(e, s)).sum()
    mg, sg = np.linspace(.03, .25, 441), np.linspace(0, .15, 301); L = np.array([[nll(m, s) for s in sg] for m in mg]); L -= L.min(); i, j = np.unravel_index(L.argmin(), L.shape)
    rm, rs = mg[L.min(1) < .5], sg[L.min(0) < .5]
    return dict(n=len(x), mean=mg[i], mean_lo=rm[0], mean_hi=rm[-1], intrinsic=sg[j], intrinsic_lo=rs[0], intrinsic_hi=rs[-1], intrinsic_95=sg[L.min(0) < 1.92][-1], median=float(np.median(x)), sd=float(np.std(x, ddof=1)))


if __name__ == '__main__':
    I = pd.read_csv(S.RESULTS / 'injection.csv', dtype={'site': str}); rows, var = [], []
    for site in S.ALL:
        F = S.load_fits(site); b = F[0]; q = {o['name']: o for o in F}; g = lambda n, k='d_over_D': q[n][k]
        st = [q[f'main_{s}'] for s in ('shallow', 'generic', 'deep')]; fr = min((q[f'free_{s}'] for s in ('shallow', 'generic', 'deep')), key=lambda o: o['cost'])
        dr = [o['d_over_D'] for n, o in q.items() if n.startswith('drop_')]; n = b['n_views']
        jk = np.sqrt((n - 1) / n * np.sum((np.array(dr) - np.mean(dr))**2)) if dr else np.nan
        ei, bi = inj_err(I, site, b['d_over_D']); dd = b['d_over_D']; ph, ps = abs(g('L0') - g('L1')) / 2, abs(g('psf0.2') - g('psf0.5')) / 2
        e = np.sqrt(ei**2 + ph**2 + ps**2 + np.nansum([jk**2])); others = [o['D_rim'] for m, o in q.items() if m[:2] in ('L0', 'L1', 'ps', 'dr')]
        eD = max(.05 * b['D_rim'], np.std(others), np.ptp([o['D_rim'] for o in st]) / 2); sp = max(o['depth_rim_floor'] for o in st) - min(o['depth_rim_floor'] for o in st)
        qual = 'unusable: floor not below surroundings' if b['rim_height'] > .8 * b['depth_rim_floor'] else 'poor: one view' if n == 1 else 'poor: misfit (chi2/px > 8)' if b['chi2'] > 8 else 'fair: start-dependent' if sp > .15 else 'good'
        rows.append(dict(site=site, label=LAB.get(site, site), n_views=n, D_rim=b['D_rim'], D_rim_err=eD, depth=b['depth_rim_floor'], depth_err=b['depth_rim_floor'] * np.hypot(e / dd, .05),
                         d_over_D=dd, d_over_D_err=e, e_injection=ei, dD_lambert=g('L0'), dD_lommel=g('L1'), e_photometry=ph, e_psf=ps, e_views=jk, injection_bias=bi, rim=b['rim_height'], chi2=b['chi2'], quality=qual,
                         start_shallow=g('main_shallow'), start_generic=g('main_generic'), start_deep=g('main_deep'), cost=b['cost'], cost_shallow=g('main_shallow', 'cost'), cost_generic=g('main_generic', 'cost'), cost_deep=g('main_deep', 'cost'),
                         tilt_E=b['tilt'][0], tilt_N=b['tilt'][1], rim_at_search_limit=bool(b['D_rim'] > .99 * 2 * .57 * 15 * b['D_ref'] / 13.2), D_finder=b['D_ref'], free_dD=fr['d_over_D'], free_tilt_E=fr['tilt'][0], free_tilt_N=fr['tilt'][1], free_cost_change_pct=100 * (fr['cost'] / b['cost'] - 1),
                         fassett=fassett(b['D_rim']), all_converged=all(o['converged'] for o in F)))
        var += [dict(site=site, fit=o['name'], D_rim=o['D_rim'], depth=o['depth_rim_floor'], d_over_D=o['d_over_D'], rim=o['rim_height'], cost=o['cost'], chi2=o['chi2'], nfev=o['nfev'], converged=o['converged'], tilt_E=o['tilt'][0], tilt_N=o['tilt'][1]) for o in F]
    T = pd.DataFrame(rows); T.round(4).to_csv(S.RESULTS / 'depths.csv', index=False); pd.DataFrame(var).round(4).to_csv(S.RESULTS / 'fit_variants.csv', index=False)
    use = ~T.quality.str.startswith('unusable'); T = T[use]; ok = ~T.quality.str.startswith('poor'); out = dict(n_used=len(T))
    for k, m in dict(all=ok | True, not_poor=ok, all_but_066=T.site != '066', not_poor_but_066=ok & (T.site != '066'), good=T.quality == 'good').items():
        if m.sum() > 1: out[k] = scatter(T.d_over_D[m], np.sqrt(T.d_over_D_err[m]**2 - T.e_photometry[m]**2))      # photometry shifts all sites together
    out['n_above'] = {str(c): int((T.d_over_D > c).sum()) for c in (.15, .20)}; out['n_above_1sigma'] = {str(c): int((T.d_over_D - T.d_over_D_err > c).sum()) for c in (.15, .20)}
    out['frac_deep_upper95_if_none_of_n'] = {str(n): float(1 - .05**(1 / n)) for n in (ok.sum(), len(T))}; out['frac_upper95_if_1_of_n'] = {str(n): float(beta.ppf(.95, 2, n - 1)) for n in (ok.sum(), len(T))}
    out['common_changes'] = {k: dict(median=float(T[k].median()), mean=float(T[k].mean()), min=float(T[k].min()), max=float(T[k].max())) for k in ('d_over_D', 'dD_lambert', 'dD_lommel', 'free_dD')}
    J = I.assign(e=I.dD_fit - I.dD_true); a = J[J['mode'] == 'ext'].groupby('dD_nominal').e.agg(['mean', 'median', 'std', 'count']); f = J[J['mode'] == 'free'].groupby('dD_nominal').e.agg(['mean', 'median', 'std', 'count'])
    x = I[I['mode'] == 'ext']; out['injection'] = dict(ext=a.round(4).to_dict('index'), free=f.round(4).to_dict('index'), deep_seen_as_shallow={str(t): int((x[x.dD_nominal == t].dD_fit < .15).sum()) for t in (.2, .3)},
                         shallow_seen_as_deep=int((x[x.dD_nominal == .1].dD_fit > .15).sum()), n_per_truth=int((x.dD_nominal == .2).sum()), rim_err_mean=float((x.rim_fit - x.rim_true).mean()), rim_err_sd=float((x.rim_fit - x.rim_true).std()),
                         D_err_pct_sd=float(100 * (x.D_fit / x.D_true - 1).std()), n_not_converged=int((~x.converged).sum()))
    json.dump(out, open(S.RESULTS / 'sample_statistics.json', 'w'), indent=1); pd.set_option('display.width', 250, 'display.max_columns', 60); print(T.drop(columns=['label']).round(3).T.to_string()); print(json.dumps(out, indent=1))
    # table rows for the paper
    A = pd.DataFrame(rows).assign(o=lambda d: d.site.isin(S.FLASH)); A = pd.concat([A[~A.o].sort_values('D_rim'), A[A.o]]); L = []
    for _, r in A.iterrows():
        if r.o and '\\midrule' not in L: L.append('\\midrule')
        st = sorted([r.start_shallow, r.start_generic, r.start_deep]); rg = f'{st[0]:.2f}--{st[2]:.2f}' if f'{st[0]:.2f}' != f'{st[2]:.2f}' else f'{st[0]:.2f}'; un = r.quality.startswith('unus')
        fl = {'poor: one view': 'poor (one view)', 'poor: misfit (chi2/px > 8)': 'poor (misfit)', 'fair: start-dependent': 'fair', 'good': 'good'}.get(r.quality, 'unusable')
        L.append(f"{r.label}{'$^a$' if r.rim_at_search_limit else ''} & {r.n_views} & " + (f"${r.D_rim:.1f}$ & -- & (${r.d_over_D:.2f}$)" if un else f"${r.D_rim:.1f} \\pm {r.D_rim_err:.1f}$ & ${r.depth:.1f} \\pm {r.depth_err:.1f}$ & ${r.d_over_D:.2f} \\pm {r.d_over_D_err:.2f}$") +
                 f" & {rg} & {min(r.dD_lambert, r.dD_lommel):.2f}--{max(r.dD_lambert, r.dD_lommel):.2f} & {r.free_dD:.2f} & {r.chi2:.1f} & {fl} \\\\")
    (S.RESULTS / 'table1.tex').write_text('% written by code/summarise.py\n' + '\n'.join(L) + '\n')
