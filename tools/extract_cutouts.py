"""How the files in images/ and data/ were made. Kept as a record: it needs the author's working project, which is not part of
this repository, so readers cannot (and need not) run it.

  python extract_cutouts.py <working project folder> <stereo work folder>

Every image is written as Float32 with the pixel values unchanged; no-data pixels become NaN. After writing, each file is read back
and compared with its source array, and the script stops at the first difference."""
import sys, json, pickle
from pathlib import Path
sys.dont_write_bytecode = True
SRC, WORK = Path(sys.argv[1]), Path(sys.argv[2]); OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / 'Paper' / 'radial_fits_rev')); import sites as S, slopes as SL
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window


def write(path, a, crs, transform, **tags):
    path.parent.mkdir(parents=True, exist_ok=True); a = np.asarray(a, np.float32)
    with rasterio.open(path, 'w', driver='GTiff', width=a.shape[1], height=a.shape[0], count=1, dtype='float32', crs=crs, transform=transform, nodata=np.nan,
                       compress='deflate', predictor=3, zlevel=9, tiled=True, blockxsize=256, blockysize=256) as d:
        d.write(a, 1); d.update_tags(**{k: str(v) for k, v in tags.items()})
    with rasterio.open(path) as d: b = d.read(1); assert d.transform == transform
    assert np.array_equal(a, b, equal_nan=True), path


def source_files():
    """The GeoTIFF behind each view (the loaders return arrays only): recorded by wrapping the reader they all use."""
    import tifffile
    log = []; read = tifffile.imread
    def spy(p, *a, **k): r = read(p, *a, **k); log.append((str(p), r)); return r
    tifffile.imread = spy; return log


log = source_files(); rows, cr, ld = [], [], []
fl = pd.read_csv(SRC / 'Paper/flash_craters/flash_crater_frames.csv'); idc = next(c for c in fl if fl[c].astype(str).str.match(r'^M\d+[LR]E$').any())
tc = next(c for c in fl if 'utc' in c.lower() or 'time' in c.lower()); when = {i: str(t)[:10] for i, t in zip(fl[idc], fl[tc])}
for site in S.ALL:
    log.clear(); V, D, b = S.load(site); lat, lon = S.latlon(site)
    for v in V:
        f = next(p for p, _ in log if v['id'] in Path(p).name)
        with rasterio.open(f) as d: crs, tr = d.crs, d.transform
        name = f'images/{site}/{v["id"]}.tif'
        write(OUT / name, v['img'], crs, tr, SITE=site, NAC_PRODUCT=v['id'], UNITS='I/F', SOURCE='NASA/GSFC/Arizona State University LROC NAC, calibrated and map-projected with ISIS')
        rows.append(dict(site=site, id=v['id'], date=v.get('utc') or when[v['id']], sun_elevation=float(v['el']), sun_azimuth=float(v['az']), emission=v['e'], phase=v['phase'], gsd=v['gsd'],
                         spacecraft_azimuth=v['scaz'], x_px=float(v['x0']), y_px=float(v['y0']), finder_D=v.get('D_det', np.nan), image=name))
    cr.append(dict(site=site, lat=lat, lon=lon, D_ref=D, bin=b, n_views=len(V)))
    with rasterio.open(SL.LDEM) as d:                              # the same 3 x 3 pixels as slopes.far_slope
        x = 1737400 * np.radians((lon % 360) - 180); y = 1737400 * np.radians(lat); r, c = d.index(x, y)
        z = d.read(1, window=Window(c - 1, r - 1, 3, 3)).astype(float) * d.scales[0]
        ld += [dict(site=site, row=i, col=j, pixel_m=d.transform.a, z_m=z[i, j]) for i in range(3) for j in range(3)]
pd.DataFrame(rows).to_csv(OUT / 'data/views.csv', index=False); pd.DataFrame(cr).to_csv(OUT / 'data/craters.csv', index=False); pd.DataFrame(ld).to_csv(OUT / 'data/lola_ldem_3x3.csv', index=False)

# 066: crater centre in each image from the first (free-slope) fit, used only to place the shadow-length measurement
sys.path.insert(0, str(SRC / 'Paper/site066/radial_profile')); x = pickle.load(open(SRC / 'Paper/site066/radial_profile/nominal.pkl', 'rb'))['x']
ids = [r['id'] for r in rows if r['site'] == '066'][:10]; p = x[-60:].reshape(10, 6)
pd.DataFrame(dict(id=ids, dx_m=p[:, 2], dy_m=p[:, 3])).to_csv(OUT / 'data/shadow_centres_066.csv', index=False)

# 066 stereo: terrain models with and without synthetic craters
for f, name in [(f'stereo_v2/{p}/{q}', f'real_{p}_{q}') for p in 'AB' for q in ('dem1', 'dem05')] + \
               [(f'inject_v2/{t}/{p}/{q}', f'{t}_{p}_{q}') for t in ('tmpl010', 'pc029') for p in 'AB' for q in ('dem1', 'dem05')]:
    with rasterio.open(WORK / f / 'run-DEM.tif') as d: a = d.read(1); crs, tr, nod = d.crs, d.transform, d.nodata
    write(OUT / f'data/stereo_066/{name}.tif', np.where(a == nod, np.nan, a), crs, tr, UNITS='m', SOURCE='Ames Stereo Pipeline terrain model from LROC NAC stereo pairs')
c = json.load(open(SRC / 'Paper/site066/dtm_test/out_v2/066_dtm_centre.json')); tp = json.load(open(WORK / 'inject_v2/true_profiles.json')); st = json.load(open(WORK / 'inject_v2/sites.json'))
json.dump(dict(centre_066=[c['x'], c['y']], injected_sites=st, injected={k: {q: v[q] for q in ('depth_rim_floor', 'D_rim', 'd_over_D')} for k, v in tp.items()}), open(OUT / 'data/stereo_066/inputs.json', 'w'), indent=1)
print(pd.DataFrame(rows).groupby('site').size().to_dict())
