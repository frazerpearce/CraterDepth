"""Images, geometry, folders and saved fits: everything the other scripts read goes through here."""
import json
from pathlib import Path
import numpy as np, pandas as pd, rasterio
ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS, FIGURES, SUPP = ROOT / 'data', ROOT / 'results', ROOT / 'figures', ROOT / 'supplementary'
FITS = RESULTS / 'fits'
SPEYERER = ['213', '012', '068', '063', '058', '066', '015', '067']      # rows of the Speyerer et al. (2016) catalogue
FLASH = ['march17', 'sept11', 'fujii']                                   # flashes of 2013 Mar 17, 2013 Sep 11 and 2023 Feb 23
ALL = SPEYERER + FLASH
D066 = 13.2                                                              # reference diameter (m) of 066; the model lengths are defined at this size
CRATERS = pd.read_csv(DATA / 'craters.csv', dtype={'site': str}, float_precision='round_trip').set_index('site')
VIEWS = pd.read_csv(DATA / 'views.csv', dtype={'site': str}, float_precision='round_trip')


def latlon(site): return CRATERS.lat[site], CRATERS.lon[site]


def read_image(path):
    with rasterio.open(path) as d: return d.read(1).astype(float)


def load(site):
    """-> views (0.5 m pixels), D_ref (m; sets the model scale), binning factor used in the fit.
    Angles are in degrees, azimuths clockwise from north, e = emission angle, x0 and y0 the crater centre in pixels (column, row)."""
    V = [dict(id=v.id, el=v.sun_elevation, az=v.sun_azimuth, e=v.emission, phase=v.phase, gsd=v.gsd, scaz=v.spacecraft_azimuth,
              x0=v.x_px, y0=v.y_px, img=read_image(ROOT / v.image)) for v in VIEWS[VIEWS.site == site].itertuples()]
    return V, float(CRATERS.D_ref[site]), int(CRATERS.bin[site])


def binned(v, b):
    a = v['img']; n = (a.shape[0] // b) * b; a = a[:n, :n]
    v = dict(v); v['img'] = np.nanmean(a.reshape(n // b, b, n // b, b), axis=(1, 3))
    v['x0'] = (v['x0'] - (b - 1) / 2) / b; v['y0'] = (v['y0'] - (b - 1) / 2) / b
    return v


def save_fits(site, fits):
    FITS.mkdir(parents=True, exist_ok=True)
    (FITS / f'{site}.json').write_text(json.dumps([{**o, 'x': [float(q) for q in o['x']]} for o in fits], indent=0))


def load_fits(site):
    """All fits of a crater; the first is the adopted one. x holds the fitted parameters in the order used by fitlib.fit."""
    return [{**o, 'x': np.array(o['x'])} for o in json.loads((FITS / f'{site}.json').read_text())]
