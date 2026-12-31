"""wheels.py : tyres 175/50R13 (front) and 165/55R15 (rear), white steel wheel (front), black ten-spoke wheel (rear), disc, caliper, drum. Axis = x, outside of the car = +x (left wheel); right wheels are turned round."""
import numpy as np
from meshkit import *
from body import Out, loft_out

NS = 72
# section width, tread width, radius of the rim edge, radius of the tyre, width of the rim (metres)
TYRES = dict(f=dict(name='175/50R13', sec=.176, tread=.158, rim=.1715, R=.2525, hub=.2585), r=dict(name='165/55R15', sec=.168, tread=.146, rim=.1965, R=.2815, hub=.2820))


def tyre_profile(T):
    """half section from the middle of the tread to the rim, then mirrored: (x, r) from the inside to the outside"""
    t, s, R, q = T['tread'] / 2, T['sec'] / 2, T['R'], T['rim']; h = R - q
    P = [(0, R), (t * .35, R - .0002), (t * .62, R - .0010), (t * .82, R - .0026), (t * .94, R - .0056), (t * 1.01, R - .0112), (t + (s - t) * .55, R - .0210), (s * .985, R - h * .42), (s, R - h * .58), (s * .985, R - h * .74), (s * .93, R - h * .89), (s * .865, q + .0030), (s * .80, q - .0050)]
    return [(-x, r) for x, r in P[:0:-1]] + P


def along(T): p = np.array(tyre_profile(T)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return p, L / L[-1], L[-1]


def turned(prof, n, uvv=None, urep=1.):
    """turned body with picture coordinates u round, v along the profile; smooth normals from the profile"""
    p = np.array(prof, float); a = np.linspace(0, 2 * np.pi, n + 1); d = np.gradient(p, axis=0); nr = np.c_[-d[:, 1], d[:, 0]]; nr /= np.linalg.norm(nr, axis=1, keepdims=True).clip(1e-9); k = len(p); vv = np.linspace(0, 1, k) if uvv is None else uvv
    V = np.array([[(h, r * np.cos(q), r * np.sin(q)) for h, r in p] for q in a]).reshape(-1, 3); N = np.array([[(x, y * np.cos(q), y * np.sin(q)) for x, y in nr] for q in a]).reshape(-1, 3); UV = np.array([[((1 - i / n) * urep, v) for v in vv] for i in range(n + 1)]).reshape(-1, 2); T = []
    for i in range(n):
        for j in range(k - 1): b = [i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1]; T += [(b[0], b[1], b[2]), (b[0], b[2], b[3])]
    return V, N, UV, np.array(T)


def out_x(v, t): return t if loft_out(v, t, (1, 0, 0)) > 0 else t[:, ::-1]


def barrel(o, q, w, deep, name='rim'):
    """rim with its lip; q radius of the rim edge, w half width, deep = radius of the well"""
    o.add(name, *turned([(-w, q - .003), (-w + .010, q - .014), (-w * .5, deep), (w * .15, deep + .001), (w * .55, deep + .006), (w - .016, q - .0155), (w - .009, q - .0120), (w - .003, q - .0075), (w + .001, q - .001), (w - .001, q + .0025), (w - .008, q + .0025)][::-1], NS), both=False); o.add('rim_in', *turned([(-w, q - .004), (-w * .5, deep + .002), (w * .2, deep + .004), (w - .012, q - .010)], 36), both=False)


def disc_with_holes(prof, n_holes, r0, r1, wid, seg=6):
    """turned disc with oval holes between the radii r0 and r1; prof(r) -> x"""
    V, T, W = [], [], []; N = n_holes
    for i in range(N):
        a0 = 2 * np.pi * i / N; dA = np.pi / N; rm, h = (r0 + r1) / 2, (r1 - r0) / 2; th = np.linspace(0, 2 * np.pi, 4 * seg, endpoint=False); hole = np.c_[rm + h * np.sign(np.sin(th)) * abs(np.sin(th)) ** .75, wid / rm * np.sign(np.cos(th)) * abs(np.cos(th)) ** .75]
        R0, R1 = r0 - .012, r1 + .008; k = 4 * seg; sq = []
        for t in th: c, s = np.cos(t), np.sin(t); m = max(abs(c), abs(s)); sq.append(((R0 + R1) / 2 + (R1 - R0) / 2 * s / m, dA * c / m))
        rows = [np.array(sq), hole]; P = [[(prof(r) - (0 if j == 0 else .0008), r * np.cos(a0 + f), r * np.sin(a0 + f)) for r, f in q] for j, q in enumerate(rows)] + [[(prof(r) - .010, r * np.cos(a0 + f), r * np.sin(a0 + f)) for r, f in hole]]; v, t = loft(P, True); V.append((v, t))
    return merge(V)


def wheel_front():
    """white steel wheel 13 inch: ring of small oval holes, raised middle with four nuts, open centre"""
    o = Out(); T = TYRES['f']; p, tv, _ = along(T); o.add('tyre', *turned(p, NS, tv), both=False); q = T['rim']; barrel(o, q, .0680, .1480); xp = lambda r: np.interp(r, [.028, .040, .058, .072, .084, .094, .106, .118, .134, .144, .150], [.0470, .0480, .0495, .0490, .0440, .0350, .0275, .0250, .0245, .0225, .0140])
    a, b = .1085, .1330
    for lo, hi in ((.0285, a - .012), (b + .008, .1500)): r = np.linspace(hi, lo, 14); V, N, UV, t = turned(np.c_[[float(xp(k)) for k in r], r], 72); o.add('rim', V, N, UV, out_x(V, t) if False else t, both=False)
    v, t = disc_with_holes(lambda r: float(xp(r)), 16, a, b, .0088); o.add('rim', v, None, None, t if loft_out(v, t, (1, 0, 0)) > 0 else t[:, ::-1], both=False, angle=40); v, t = lathe([(.047, .0285), (.038, .0275), (.018, .0275)][::-1], 32); o.add('rim_in', v, None, None, t, both=False, angle=40)
    v, t = lathe([(.008, .0275), (.024, .0270), (.030, .0200), (.032, .0120), (.038, .0110), (.0385, .0004)], 28); o.add('nut', v, None, None, t, both=False, angle=35)
    for i in range(4): ang = np.pi / 4 + np.pi / 2 * i; c = (0, .050 * np.cos(ang), .050 * np.sin(ang)); v, t = lathe([(.0445, .0120), (.0510, .0112), (.0510, .0098)], 18, c=c); o.add('nut', v, None, None, t, both=False, angle=30); v, t = lathe([(.0465, .0098), (.0640, .0098), (.0665, .0070), (.0667, .0004)], 6, c=c); o.add('nut', v, None, None, t, both=False, angle=20)
    r = np.r_[np.linspace(.0285, .150, 16), .1600, .1700]; x = np.r_[[float(xp(k)) for k in r[:16]], .050, .0665]; V, N, UV, t = turned(np.c_[x, r][::-1], NS, (r[::-1] - .0285) / (.170 - .0285)); o.add('rim_blur', V, N, UV, t, both=False); o.pop('_', None); return o


def wheel_rear():
    """black wheel 15 inch with ten slim spokes, polished edges and small red lines"""
    o = Out(); T = TYRES['r']; p, tv, _ = along(T); o.add('tyre', *turned(p, NS, tv), both=False); q = T['rim']; barrel(o, q, .0680, .1720)
    n = 10; rr = np.array([.040, .058, .080, .105, .130, .155, .172, .1835]); w = np.array([.0260, .0205, .0170, .0158, .0160, .0175, .0200, .0240]) / 2; xf = np.array([.0420, .0455, .0490, .0520, .0545, .0570, .0585, .0590]); dp = np.array([.030, .029, .026, .023, .021, .020, .020, .020]); hub = .0
    for i in range(n):
        a = 2 * np.pi * i / n + .02; c, s = np.cos(a), np.sin(a); P = lambda x, r, k: (x, r * c - k * s, r * s + k * c); rows = [[P(x - d, r, -h * .7), P(x - .008, r, -h), P(x - .0012, r, -h + .0012), P(x, r, -h + .0036), P(x - .0022, r, -h + .0050), P(x - .0022, r, h - .0050), P(x, r, h - .0036), P(x - .0012, r, h - .0012), P(x - .008, r, h), P(x - d, r, h * .7)] for r, h, x, d in zip(rr, w, xf, dp)]; v, t = loft(rows); col = np.tile(np.repeat(np.arange(9), 2), len(rr) - 1); mid = v[t].mean(1); ax = np.c_[np.interp(np.hypot(mid[:, 1], mid[:, 2]), rr, xf - dp * .6), (mid[:, 1:] @ np.array([c, s]))[:, None] * np.array([c, s])]; nn = np.cross(v[t][:, 1] - v[t][:, 0], v[t][:, 2] - v[t][:, 0]); t = t if ((mid - ax) * nn).sum() > 0 else t[:, ::-1]
        pol = np.isin(col, (2, 6)) & (np.hypot(mid[:, 1], mid[:, 2]) > .062); red = (col == 0) & (i % 2 == 0) & (np.hypot(mid[:, 1], mid[:, 2]) > .075)
        for nm, k in (('rim', ~(pol | red)), ('polish', pol), ('red', red)):
            if k.any(): o.add(nm, v, None, None, t[k], both=False, angle=32)
    v, t = lathe([(.006, .060), (.034, .0600), (.0405, .0565), (.0420, .0480), (.0400, .0330), (.0390, .0290), (.0300, .0275), (.0, .0275)], 40); o.add('rim', v, None, None, t, both=False, angle=35); v, t = lathe([(-.012, .0275), (.004, .0270), (.010, .0150), (.0105, .0004)], 28); o.add('rim_in', v, None, None, t, both=False, angle=35)
    for i in range(4): ang = np.pi / 4 + np.pi / 2 * i; c = (0, .050 * np.cos(ang), .050 * np.sin(ang)); v, t = lathe([(.036, .0120), (.0425, .0118), (.0425, .0092)], 16, c=c); o.add('rim_in', v, None, None, t, both=False, angle=30); v, t = lathe([(.034, .0088), (.0470, .0088), (.0490, .0065), (.0492, .0004)], 6, c=c); o.add('nut', v, None, None, t, both=False, angle=20)
    P = np.r_[[(.040, .030)], np.c_[xf - .003, rr][1:], [(.0605, .189)]]; V, N, UV, t = turned(P[::-1], NS, (P[::-1][:, 1] - .03) / (.189 - .03)); o.add('rim_blur', V, N, UV, t, both=False); return o


def brakes():
    f = Out(); v, t = lathe([(-.014, .070), (-.014, .1170), (.002, .1170), (.002, .0770)], 48); f.add('disc', v, None, np.c_[.5 + v[:, 1] * 4.2, .5 + v[:, 2] * 4.2], t, both=False, angle=30); v, t = lathe([(-.006, .0770), (.026, .0740), (.030, .0700), (.030, .010)], 36); f.add('hub', v, None, None, t, both=False, angle=35)
    r = Out(); v, t = lathe([(-.034, .092), (-.030, .104), (.012, .106), (.020, .100), (.024, .086), (.026, .010)], 40); r.add('hub', v, None, None, t, both=False, angle=35)
    c = Out(); a = np.radians(205); q = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])      # caliper behind the axle
    for m, s, rd in (((-.012, 0, .100), (.052, .105, .046), .012), ((-.046, 0, .094), (.034, .060, .044), .014), ((.012, 0, .098), (.012, .080, .036), .005)): v, t = rbox(np.array(m), np.array(s), rd); c.add('caliper', v @ q.T, None, None, t, both=False, angle=50)
    s = Out(); v, t = tube([(-.095, .10, .0), (-.20, .52, -.02)], .026, 12); s.add('strut', v, None, None, t, both=False, angle=60); v, t = tube([(-.06, -.06, 0), (-.30, -.045, -.03)], .013, 8); s.add('strut', v, None, None, t, both=False, angle=60)
    return f, r, c, s


if __name__ == '__main__':
    for w in (wheel_front(), wheel_rear()):
        print({k: sum(len(p[3]) for p in v) for k, v in w.items()})
        for k, v in w.items():
            for V, N, U, T in v[:3]: a = V[T]; g = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); print(k, 'normals agree %.2f' % np.mean((g * N[T].mean(1)).sum(1) > 0), 'outward x %.4f' % (g[:, 0].sum()))
