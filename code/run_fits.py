"""All fits in the paper: python run_fits.py [site,site] -> results/fits/<site>.json (list of fits, first = adopted)
Per site: three starts at the measured tilt (lowest cost adopted); tilt +-1 sigma per component; photometry (Lommel-Seeliger L=1,
Lambert L=0) and PSF (0.2, 0.5 x GSD) variants; each view left out; and, for comparison only, three starts with a free tilt (bound +-0.6).
Variants start from the adopted fit AND from the generic shape; the lower cost is kept."""
import os, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_v, '1')
from multiprocessing import Pool
import sites as S


def slopes(site):
    import pandas as pd
    t = pd.read_csv(S.RESULTS / 'slopes.csv', dtype={'site': str}).set_index('site').loc[site]
    return (t.near_E, t.near_N), (t.sig_E, t.sig_N)


def main_job(a):
    import fitlib as L
    site, free, st = a; V, D, b = S.load(site); W = L.prepare(V, D, b)
    o = L.fit(W, None if free else slopes(site)[0], st); o.update(site=site, name=('free_' if free else 'main_') + st, ids=[v['id'] for v in V], D_ref=D, bin=b)
    print(site, o['name'], L.brief(o), flush=True); return o


def var_job(a):
    import fitlib as L
    site, name, x = a; V, D, b = S.load(site); t, s = slopes(site); t = list(t); kw = {}; nv = len(V); keep = list(range(nv))
    if name.startswith('tilt'): i = 0 if name[4] == 'E' else 1; t[i] += (1 if name[5] == '+' else -1) * s[i]
    if name in ('L0', 'L1'): kw['L'] = float(name[1])
    if name.startswith('psf'): kw['psf'] = float(name[3:])
    if name.startswith('drop_'): keep = [i for i in keep if V[i]['id'] != name[5:]]
    W = L.prepare([V[i] for i in keep], D, b, **kw); ns = len(x) - L.NPV * nv
    x0 = x[:ns].tolist() + sum([x[ns + L.NPV * i:ns + L.NPV * (i + 1)].tolist() for i in keep], [])
    oo = [L.fit(W, t, x0=x0), L.fit(W, t, 'generic')]; o = min(oo, key=lambda o: o['cost'])
    o.update(site=site, name=name, ids=[V[i]['id'] for i in keep], D_ref=D, bin=b, dD_two=[p['d_over_D'] for p in oo]); return o


if __name__ == '__main__':
    todo = sys.argv[1].split(',') if len(sys.argv) > 1 else S.ALL; order = sorted(todo, key=lambda s: s not in ('sept11', '067', '066'))
    with Pool(int(os.environ.get('JOBS') or os.cpu_count()), maxtasksperchild=1) as p:
        R = p.map(main_job, [(s, f, st) for s in order for f in (0, 1) for st in ('shallow', 'generic', 'deep')], chunksize=1)
        best = {s: min((o for o in R if o['site'] == s and not o['tilt_free']), key=lambda o: o['cost']) for s in todo}
        jobs = [(s, n, best[s]['x']) for s in order for n in ['tiltE+', 'tiltE-', 'tiltN+', 'tiltN-', 'L0', 'L1', 'psf0.2', 'psf0.5'] +
                ([f'drop_{i}' for i in best[s]['ids']] if best[s]['n_views'] > 1 else [])]
        Q = p.map(var_job, jobs, chunksize=1)
    for s in todo:
        b = best[s]; S.save_fits(s, [b] + [o for o in R if o['site'] == s and o is not b] + [o for o in Q if o['site'] == s])
        print(s, 'saved', round(b['d_over_D'], 3), {o['name']: round(o['d_over_D'], 3) for o in Q if o['site'] == s}, flush=True)
