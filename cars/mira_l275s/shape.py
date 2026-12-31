"""shape.py : the outer surface of the car as one smooth function, and the raw half mesh (x >= 0) made from it.
All numbers come from positions measured in photos (tools/shape_fit.py, tools/shape_curves.py). x left, y up, z forward, ground y = 0, axles z = +-1.245."""
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline, make_smoothing_spline, PchipInterpolator


def curve(pts, lam=2e-6):
    p = np.array(sorted(pts)); w = np.ones(len(p)); s = make_smoothing_spline(p[:, 0], p[:, 1], w=w, lam=lam); lo, hi = p[0, 0], p[-1, 0]; d0, d1 = s.derivative()(lo), s.derivative()(hi)
    return lambda t: np.where(t < lo, s(lo) + d0 * (t - lo), np.where(t > hi, s(hi) + d1 * (t - hi), s(np.clip(t, lo, hi))))


# middle line, seen from the side ------------------------------------------------------------------------------------
HOOD = curve([(1.725, .604), (1.668, .662), (1.620, .704), (1.555, .748), (1.45, .799), (1.350, .834), (1.272, .855), (1.18, .872), (1.09, .884), (1.00, .892), (.90, .898)])          # z -> y
ROOF = curve([(1.20, .800), (1.087, .889), (1.03, .932), (.936, 1.004), (.85, 1.068), (.768, 1.124), (.60, 1.226), (.431, 1.308), (.33, 1.348), (.228, 1.378), (.093, 1.407), (-.11, 1.431), (-.38, 1.446), (-.585, 1.446), (-.788, 1.438), (-1.06, 1.419), (-1.265, 1.401), (-1.39, 1.389), (-1.55, 1.374)])
NOSE = curve([(.05, 1.668), (.10, 1.682), (.149, 1.695), (.22, 1.707), (.30, 1.710), (.388, 1.709), (.46, 1.705), (.523, 1.697), (.58, 1.686), (.624, 1.677), (.657, 1.669), (.70, 1.650), (.76, 1.618)])       # y -> z
TAIL = curve([(.10, 1.62), (.17, 1.655), (.21, 1.678), (.29, 1.697), (.36, 1.701), (.45, 1.699), (.53, 1.690), (.62, 1.679), (.686, 1.670), (.78, 1.657), (.876, 1.642), (.95, 1.622), (1.05, 1.585), (1.12, 1.555), (1.20, 1.519), (1.31, 1.459), (1.37, 1.424), (1.45, 1.375)])   # y -> -z
# half width: rows y, columns z ---------------------------------------------------------------------------------------
_Y = np.array([.08, .13, .20, .30, .42, .55, .64, .73, .79, .83, .875, .94, 1.00, 1.10, 1.20, 1.30, 1.38, 1.46])
_B = np.array([.636, .652, .673, .698, .715, .7195, .713, .701, .692, .682, .664, .640, .628, .609, .587, .560, .533, .500])
_Z = np.array([-1.80, -1.62, -1.45, -1.245, -1.06, -.80, -.45, -.10, .30, .70, .97, 1.245, 1.40, 1.55, 1.75])
#          y:  .08 .13 .20 .30 .42 .55 .64 .73 .79 .83 .875 .94 1.00 1.10 1.20 1.30 1.38 1.46   (added to the base row, mm)
_D = {-1.80: (0, 0, 4, 0, 0, 0, 2, 4, 3, 1, -2, -4, -6, -8, -10, -14, -16, -18), -1.62: (2, 4, 8, 4, 4, 6, 10, 13, 13, 11, 9, 7, 5, 2, -2, -8, -12, -14), -1.45: (4, 8, 12, 10, 10, 13, 15, 17, 17, 16, 15, 14, 13, 10, 5, -2, -7, -10),
      -1.245: (4, 8, 14, 15, 17, 18, 18, 18, 18, 19, 21, 23, 23, 20, 14, 5, -1, -5), -1.06: (2, 4, 10, 12, 12, 12, 12, 13, 15, 18, 22, 27, 28, 26, 21, 12, 5, 0), -.80: (0, 0, 2, 3, 3, 3, 4, 6, 8, 11, 15, 18, 19, 18, 15, 9, 5, 2),
      -.45: (0,) * 3 + (0, 0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 2, 1, 0, 0), -.10: (0,) * 18, .30: (0,) * 9 + (0, 0, 2, 2, 2, 2, 2, 2, 2), .70: (0, 0, 0, 0, 0, 0, -3, -5, -5, -4, -2, 2, 4, 6, 8, 10, 10, 10),
      .97: (0, 0, 2, 2, 2, 2, -4, -9, -10, -9, -7, -2, 2, 6, 10, 14, 14, 14), 1.245: (0, 2, 8, 13, 15, 14, 4, -7, -14, -17, -18, -16, -10, 0, 6, 10, 10, 10), 1.40: (-4, -2, 4, 6, 6, 3, -6, -18, -27, -31, -34, -34, -28, -14, 0, 4, 4, 4),
      1.55: (-10, -8, -4, -3, -4, -8, -18, -32, -43, -48, -52, -54, -48, -30, -14, -8, -8, -8), 1.75: (-20, -20, -18, -18, -20, -26, -38, -54, -66, -72, -76, -78, -72, -50, -30, -20, -20, -20)}
WID = RectBivariateSpline(_Y, _Z, np.array([_D[z] for z in _Z]).T / 1000. + _B[:, None], kx=3, ky=3, s=2e-4)
RTS = PchipInterpolator([-1.8, -1.45, -1.2, -.6, 0, .25, .45, .70, .95, 1.06, 1.16, 1.30, 1.8], [.065, .07, .085, .095, .09, .075, .058, .050, .052, .062, .105, .135, .135])   # radius roof/bonnet edge


CREASE = curve([(.95, .328), (.804, .342), (.32, .386), (-.165, .428), (-.652, .465), (-.858, .480), (-1.0, .490)])      # line low on the door: z -> y


SWAGE = curve([(-1.50, .803), (-1.40, .797), (-1.30, .788), (-1.174, .772), (-1.04, .748), (-.906, .719), (-.80, .686), (-.727, .654), (-.66, .612), (-.60, .562), (-.53, .505), (-.45, .464)], 1e-6)      # pressed line from the tail lamp down into the lower one: z -> y


def ridge(y, z):
    """small shapes on the side: the two pressed lines on the doors and the lips of the wheel arches"""
    d = y - CREASE(z); e = np.clip((.86 - z) / .12, 0, 1) * np.clip((z + .98) / .16, 0, 1); r = .0065 * e * np.exp(-np.sqrt(d * d + .008 ** 2) / .045)
    k = 1e-3; sl = (SWAGE(z + k) - SWAGE(z - k)) / (2 * k); d = (y - SWAGE(z)) / np.sqrt(1 + sl * sl); e = np.clip((z + 1.52) / .10, 0, 1) * np.clip((-.47 - z) / .14, 0, 1); r = r + .0062 * e * np.exp(-(np.sqrt(d * d + .006 ** 2) - .006) / np.where(d > 0, .085, .032))
    for zc, yc, a, b in ((1.225, .25, .328, .304), (-1.244, .25, .322, .2995)): q = np.hypot((z - zc) / a, (y - yc) / b); r = r + .0075 * np.exp(-((q - 1) * (a + b) / 2 / .032) ** 2) * np.clip((y - .16) / .1, 0, 1)
    return r


def smin_max(a, b, r):
    """round intersection of two half spaces given by their distances"""
    return np.minimum(-r, np.maximum(a, b)) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) if np.ndim(r) else np.minimum(-r, np.maximum(a, b)) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))


def smax(a, b, k): h = np.clip(.5 + .5 * (a - b) / k, 0, 1); return b * (1 - h) + a * h + k * h * (1 - h)


# windscreen, black cowl panel and bonnet, fitted on 29 Dec 2026: outlines in three photos (rays touching the surface: glass 1 mm, panel 4 mm, bonnet 6 mm),
# rear edge and side gap of the bonnet solved in space from six photos and the front recorder (2 mm) -----------
BULGE = PchipInterpolator([.40, .62, .70, .80, .95, 1.10, 1.30], [0, 0, .004, .013, .029, .039, .039])                    # the middle of the windscreen stands higher (= about 6 cm further forward at its foot), its sides stay
CROWN = PchipInterpolator([1.05, 1.33, 1.40, 1.48, 1.56, 1.64, 1.70], [.0385, .0385, .0296, .0272, .0265, .0255, .0220])                # the bonnet is that much higher in the middle than at x = +-.57 ...
SIDE = PchipInterpolator([1.05, 1.20, 1.33, 1.40, 1.48, 1.56, 1.64, 1.70], [0, 0, -.0075, -.0087, -.0044, .0003, .0033, .0005])                # ... and there this much away from HOOD (the outlines in the photos touch the bonnet near x = .5, not in the middle)
BOW = .017                                                                                                                # the front stands further forward in the middle (emblem measured in five photos)
_ex, _ez = np.linspace(0, .64, 257), PchipInterpolator([0, .15, .30, .40, .48, .52, .55, .57, .585, .597, .607, .622, .64], [1.331, 1.321, 1.300, 1.273, 1.249, 1.227, 1.202, 1.178, 1.135, 1.100, 1.065, 1.020, .950])(np.linspace(0, .64, 257))
_es = np.sqrt(1 + np.gradient(_ez, _ex) ** 2)
EDGE = lambda x: np.interp(np.abs(x), _ex, _ez)                                                                           # rear edge of the bonnet, seen from above: x -> z


def cowl(x, z):
    """distance behind the rear edge of the bonnet (seen from above)"""
    return (EDGE(x) - z) / np.interp(np.abs(x), _ex, _es)


def hood(x, z):
    """bonnet and the inner edges of the wings"""
    a = np.abs(x); u = a / .55; zz = np.clip(z, 1.05, 1.70); return HOOD(z + .010 * u ** 2) + .006 * u ** 2 * np.clip((1.5 - z) / .3, 0, 1) + SIDE(zz) + CROWN(zz) * np.clip(1 - (a / .57) ** 2, 0, 1)


def panel(x, z):
    """black cowl panel between the foot of the windscreen and the bonnet; it stands about 12 mm over the edge of the bonnet, also at its outer corners"""
    s = lambda t: (lambda h: h * h * (3 - 2 * h))(np.clip(t, 0, 1)); a = np.abs(x)
    return .8949 - .0987 * (z - 1.2) - .0018 * (a / .55) ** 2 - .0095 * s((a - .44) / .13) * (1 - s(cowl(x, z) / .04))


def top(x, z, edge=True):
    """height of the upper side; edge=False: the black cowl panel without its step down to the bonnet"""
    u = np.abs(x) / .55
    roofc = np.interp(z, [-1.5, -1.38, -1.0, -.4, .1, .35, .55, 1.1], [.028, .026, .036, .046, .038, .022, .012, .020]); q = np.where(z > .40, BULGE(np.clip(z, .40, 1.30)), 0.)      # how much lower at x = .55
    h = hood(x, z); g = ROOF(z) + q - roofc * u ** 2.3 - q * u ** 2.1
    t = np.clip(cowl(x, z) / .016, 0, 1) if edge else 1.; h = h + (panel(x, z) - h) * t * t * (3 - 2 * t)
    return smax(g, h, .012)


def bumper(x, y):
    """relief of the front bumper: middle block with the grille, swelling round the side blanks, lip below the openings"""
    s = lambda t: (lambda h: h * h * (3 - 2 * h))(np.clip(t, 0, 1)); xl = np.interp(y, [.40, .655], [.312, .385]); mid = .0085 * s((xl + .016 - x) / .030) * s((y - .385) / .045) * s((.715 - y) / .035); out = .0080 * s((.515 - y) / .06) * s((x - .355) / .06); chin = .0125 * s((.262 - y) / .055) * s((.60 - x) / .16); k = .006; b = smax(smax(0., 0., k), 0., k); return (smax(smax(mid, out, k), chin, k) - b) * s((y - .07) / .06)      # rounded where the steps meet


def low(z):
    """height of the lower edge of the painted body"""
    return np.interp(z, [-1.72, -1.55, -1.45, 1.40, 1.55, 1.7], [.205, .195, .130, .130, .140, .150])


def dist(P):
    """approximate distance to the surface (inside < 0) of points (n,3), x >= 0 half"""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]; e = 1e-3
    t = top(x, z); sz = (top(x, z + e) - top(x, z - e)) / (2 * e); sx = (top(x + e, z) - top(x - e, z)) / (2 * e); dT = (y - t) / np.sqrt(1 + sz ** 2 + sx ** 2)
    yy = np.clip(y, .08, 1.46); zz = np.clip(z, -1.8, 1.75); w = WID.ev(yy, zz) + ridge(yy, zz); wy = WID.ev(yy, zz, dx=1); dS = (x - w) / np.sqrt(1 + wy ** 2)
    n = NOSE(y) + bumper(x, y); ny = (NOSE(y + e) - NOSE(y - e)) / (2 * e); q = x / .6; w_ = np.clip(1 - (x / .57) ** 2, 0, 1); pf = .046 * q ** 2.6 - BOW * w_; px = .046 * 2.6 * q ** 1.6 / .6 + np.where(w_ > 0, 2 * BOW * x / .57 ** 2, 0); dF = (z - (n - pf)) / np.sqrt(1 + ny ** 2 + px ** 2)
    r = TAIL(y); ry = (TAIL(y + e) - TAIL(y - e)) / (2 * e); c = np.interp(y, [.2, .5, .7, .95, 1.3, 1.4], [.030, .032, .040, .050, .046, .040]); pr = c * q ** 2.4; prx = c * 2.4 * q ** 1.4 / .6; dR = (-z - (r - pr)) / np.sqrt(1 + ry ** 2 + prx ** 2)
    dB = low(z) - y
    cap = smin_max(smin_max(dT, dF, .028), dR, .032)                       # bonnet edge and hatch top are tight ...
    rf = np.interp(y, [.15, .35, .55, .70, .80, .90], [.13, .155, .155, .145, .135, .135]); rr = np.interp(y, [.2, .45, .75, 1.0, 1.25, 1.38], [.105, .110, .085, .070, .055, .050]); f = lambda q: (lambda h: h * h * (3 - 2 * h))(np.clip(.5 + q / .16, 0, 1))
    wf, wr = f(dF - dT), f(dR - dT); r = RTS(np.clip(z, -1.8, 1.8)); r = r + (rf - r) * wf; r = r + (rr - r) * wr
    s = smin_max(cap, dS, r)                                               # ... the corners seen from above are round
    return smin_max(s, dB, .022)


def normal(P, e=4e-4):
    d = np.stack([dist(P + np.eye(3)[i] * e) - dist(P - np.eye(3)[i] * e) for i in range(3)], -1); mid = P[..., 0] < 2 * e
    if np.any(mid): d[mid, 0] = 0
    return d / np.linalg.norm(d, axis=-1, keepdims=True).clip(1e-9)


SK = (-1.18, 1.10, .62)      # inner line the rays start from: z from, z to, y (a little lower at the front)


def origin(z): z = np.clip(z, SK[0], SK[1]); return np.stack([np.zeros_like(z), np.interp(z, [-1.2, .5, 1.1], [.70, .66, .52]), z], -1)


def cast(Q, O=None):
    """body point on the ray from the inner line to Q (Q outside)"""
    O = origin(Q[..., 2]) if O is None else O; d = Q - O; lo = np.zeros(Q.shape[:-1]); hi = np.ones(Q.shape[:-1])
    for _ in range(34): m = (lo + hi) / 2; i = dist(O + d * m[..., None]) < 0; lo = np.where(i, m, lo); hi = np.where(i, hi, m)
    return O + d * ((lo + hi) / 2)[..., None]


def onto(P, n=None):
    """moves points that are near the surface onto it (along the normal)"""
    P = P.copy()
    for _ in range(5): P -= normal(P) * dist(P)[..., None]
    return P


def raw_mesh(step=.03):
    """half body: quads of a box grid thrown onto the surface; returns v (n,3), t (m,3)"""
    X = .80; Y0, Y1 = -.05, 1.62; Z0, Z1 = -1.86, 1.86
    zs = np.r_[np.linspace(Z0, -1.10, int(.90 / step)), np.linspace(-1.10, 1.0, int(2.1 / step))[1:], np.linspace(1.0, Z1, int(1.05 / step))[1:]]; ys = np.linspace(Y0, Y1, int(1.75 / step)); xs = np.linspace(0, X, int(.82 / step)); V, T, idx = [], [], {}
    def vid(p):
        k = tuple(np.round(p, 6))
        if k not in idx: idx[k] = len(V); V.append(p)
        return idx[k]
    def patch(G, flip):
        n, m = len(G), len(G[0]); I = [[vid(G[i][j]) for j in range(m)] for i in range(n)]
        for i in range(n - 1):
            for j in range(m - 1): a, b, c, d = I[i][j], I[i + 1][j], I[i + 1][j + 1], I[i][j + 1]; T.extend([(a, b, c), (a, c, d)] if not flip else [(a, c, b), (a, d, c)])
    patch([[(X, y, z) for y in ys] for z in zs], False); patch([[(x, Y1, z) for x in xs] for z in zs], True); patch([[(x, Y0, z) for x in xs] for z in zs], False)
    patch([[(x, y, Z1) for y in ys] for x in xs], True); patch([[(x, y, Z0) for y in ys] for x in xs], False)
    Q = np.array(V, float); P = cast(Q); T = np.array(T); N = normal(P); fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); bad = (fn * N[T].mean(1)).sum(1) < 0; T[bad] = T[bad][:, ::-1]; ar = np.linalg.norm(fn, axis=1) > 1e-9
    P[np.array(V)[:, 0] == 0, 0] = 0; return P, T[ar]


if __name__ == '__main__':
    P, T = raw_mesh(); print(len(P), len(T), P.min(0), P.max(0), 'dist', abs(dist(P)).max())
