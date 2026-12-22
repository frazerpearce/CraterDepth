"""Joint photoclinometric + shadow + parallax forward model for an axisymmetric crater h(r)."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, gaussian_filter

PIX = 0.5; SUB = 2; FS = PIX / SUB          # 0.25 m model sampling
HW = 15.0                                  # fit half-width (m)
RMAX = 14.0                                # fit radius (m)
HK = np.array([0, 1, 2, 3, 4, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9, 10, 11.5, 13, 15.0])   # h knots (m); h(15)=0
AK = np.array([0, 3, 5.5, 7, 8.5, 10, 12, 15.0])                                    # albedo knots; a(15)=0
SHH = 19.0; ANN = (15.0, 20.0); BUMP = (9.5, 2.5)   # shadow-grid half-size, background annulus, ejecta-bump r/width (m)
EPS = 0.02                                 # soft-shadow height scale (m)

_BASE = dict(HW=HW, RMAX=RMAX, HK=HK.copy(), AK=AK.copy(), SHH=SHH, ANN=ANN, BUMP=BUMP)
def set_scale(s):
    """Rescale all crater-size-dependent lengths by s = D_crater / 13.2 m (s = 1 reproduces the 066 setup)."""
    g = globals(); b = _BASE
    g['HW'] = b['HW'] * s; g['RMAX'] = b['RMAX'] * s; g['HK'] = b['HK'] * s; g['AK'] = b['AK'] * s
    g['SHH'] = b['SHH'] * s; g['ANN'] = (b['ANN'][0] * s, b['ANN'][1] * s); g['BUMP'] = (b['BUMP'][0] * s, b['BUMP'][1] * s)

def lunar_L(g):
    return 1 - 0.019 * g + 2.42e-4 * g**2 - 1.46e-6 * g**3     # McEwen (1996)

def hspline(hk):
    return CubicSpline(HK, np.r_[hk, 0.0], bc_type=((1, 0.0), (1, 0.0)))

def aspline(ak):
    return CubicSpline(AK, np.r_[ak, 0.0], bc_type=((1, 0.0), (1, 0.0)))

def hfun(cs, r):
    r = np.asarray(r); h = np.where(r < HK[-1], cs(np.minimum(r, HK[-1])), 0.0)
    dh = np.where(r < HK[-1], cs(np.minimum(r, HK[-1]), 1), 0.0)
    return h, dh

class View:
    def __init__(self, v, L_override=None):
        self.v = v
        el, az = np.radians(v['el']), np.radians(v['az'])
        e, sc = np.radians(v['e']), np.radians(v['scaz'])
        self.S = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
        self.Vw = np.array([np.sin(e) * np.sin(sc), np.sin(e) * np.cos(sc), np.cos(e)])
        self.w = -np.array([np.sin(sc), np.cos(sc)]) * np.tan(e)      # parallax per metre of height (away from s/c)
        self.tanel = np.tan(el); self.sh = np.array([np.sin(az), np.cos(az)]); self.sv = np.array([np.cos(az), -np.sin(az)])
        self.L = lunar_L(v['phase']) if L_override is None else L_override
        self.sig_psf = 0.35 * v['gsd'] / FS                              # extra blur in model samples
        n = 2 * int(round(HW / PIX)) + 1                                   # odd window
        self.n = n
        x0, y0 = v['x0'], v['y0']
        ic, jc = int(round(y0)), int(round(x0))
        self.data = v['img'][ic - n // 2: ic + n // 2 + 1, jc - n // 2: jc + n // 2 + 1].copy()
        self.off = np.array([(jc - x0) * PIX, -(ic - y0) * PIX])          # window-centre pixel minus crater (E,N)
        ax = (np.arange(n) - n // 2) * PIX
        self.E, self.N = np.meshgrid(ax + self.off[0], -ax + self.off[1])
        self.rr = np.hypot(self.E, self.N)
        sub = (np.arange(n * SUB) - (n * SUB - 1) / 2) * FS
        self.Ef, self.Nf = np.meshgrid(sub + self.off[0], -sub + self.off[1])
        # sun-frame grid for shadows
        m = int(2 * SHH / FS) + 1; g = (np.arange(m) - m // 2) * FS
        self.U, self.Vv = np.meshgrid(g, g)  # columns: u (toward sun), rows: v
        self.m = m
        good = np.isfinite(self.data)
        ann = good & (self.rr > ANN[0]) & (self.rr < ANN[1])
        bg = self.data[ann] if ann.sum() > 50 else self.data[good]
        self.bg = float(np.median(bg))
        hp = self.data - gaussian_filter(np.nan_to_num(self.data, nan=self.bg), 4)
        self.sigma = float(1.4826 * np.median(np.abs(hp[ann] - np.median(hp[ann])))) if ann.sum() > 50 else float(np.nanstd(hp))
        self.fitmask = good & (self.rr <= RMAX)

    def render(self, hcs, acs, gain, fs, dx, dy, bx=0.0, by=0.0, tilt=(0.0, 0.0), harm=(0.0, 0.0)):
        tx, ty = tilt
        # lit fraction in sun frame (axisymmetric h plus regional tilt)
        r = np.hypot(self.U, self.Vv); h, _ = hfun(hcs, r)
        Eg = self.U * self.sh[0] + self.Vv * self.sv[0]; Ng = self.U * self.sh[1] + self.Vv * self.sv[1]
        h = h + tx * Eg + ty * Ng
        q = h - self.U * self.tanel
        M = np.maximum.accumulate(q[:, ::-1], axis=1)[:, ::-1]
        lit = np.exp(-np.maximum(M - q, 0) / EPS)
        # observed positions (fine) -> surface points with parallax
        E = self.Ef - dx; N = self.Nf - dy
        hp, _ = hfun(hcs, np.hypot(E, N))
        pE, pN = E - hp * self.w[0], N - hp * self.w[1]
        hp, _ = hfun(hcs, np.hypot(pE, pN)); pE, pN = E - hp * self.w[0], N - hp * self.w[1]
        rp = np.hypot(pE, pN); _, dh = hfun(hcs, rp)
        rs = np.maximum(rp, 1e-6); hx, hy = dh * pE / rs + tx, dh * pN / rs + ty
        nrm = np.sqrt(1 + hx**2 + hy**2)
        mu0 = (-hx * self.S[0] - hy * self.S[1] + self.S[2]) / nrm
        mu = (-hx * self.Vw[0] - hy * self.Vw[1] + self.Vw[2]) / nrm
        mu0c = np.clip(mu0, 0, None); muc = np.clip(mu, 1e-3, None)
        refl = 2 * self.L * mu0c / (mu0c + muc + 1e-9) + (1 - self.L) * mu0c
        flat = 2 * self.L * self.S[2] / (self.S[2] + self.Vw[2]) + (1 - self.L) * self.S[2]
        u = pE * self.sh[0] + pN * self.sh[1]; vv = pE * self.sv[0] + pN * self.sv[1]
        li = map_coordinates(lit, [vv / FS + self.m // 2, u / FS + self.m // 2], order=1, mode='nearest')
        bump = np.exp(-0.5 * ((rp - BUMP[0]) / BUMP[1])**2)
        alb = 1 + np.where(rp < AK[-1], acs(np.minimum(rp, AK[-1])), 0.0) + bump * (harm[0] * pE + harm[1] * pN) / np.maximum(rp, 1e-6)
        I = gain * (1 + bx * self.Ef / 10 + by * self.Nf / 10) * alb * (refl * li + fs * flat * (1 - li)) / flat
        I = gaussian_filter(I, self.sig_psf, mode='nearest')
        n = self.n
        return I.reshape(n, SUB, n, SUB).mean(axis=(1, 3))
