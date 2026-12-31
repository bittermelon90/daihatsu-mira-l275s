"""interior.py : cabin of an L275S (right-hand drive). All places come from measurements: stills of the in-cabin video and pictures of the same model
(tools/cabin_points.json, MATERIAL_JA.md "車内"). Names of the parts = colour class (COL). build.py packs the parts into one picture, bake.py works out the soft light."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pchip, RectBivariateSpline
from scipy.ndimage import gaussian_filter1d as gf1
from scipy.spatial.transform import Rotation
import shapely, shape, body
from cabkit import *

# The cabin was first solved from video stills and pictures of the same model alone; that solution took the heater panel for .200 m wide and came out 5 % too large.
# Its places are kept below as they were solved ("old frame": names with a 0, the surfaces of the dashboard, console, mirror) and cab() puts them into the car. Checked on 29 Dec 2026 with five
# photos from outside (rev counter, monitor and wheel seen through the glass), both recorders and the true sizes of wheel, rev counter and monitor (MATERIAL_JA.md, 12/29).
KC, CC = .946, np.array([0, 1.335, -.564])
def cab(X): return CC + (np.asarray(X, float) - CC) * KC
def unc(X): return CC + (np.asarray(X, float) - CC) / KC
STEER = cab((-.325, .812, .493)); TILT = np.radians(29.5); SR = .1655                          # wheel of 360 mm outside; place and tilt measured in the video still
EYES = (-.3135, 1.125, .075)                                                                 # three drivers measured from their helmets in the videos and one in a photo from the side: height 1.09 - 1.16; here the whole speedometer is seen through the wheel
DIAL0, DS0 = np.array([-.336, .781, .868]), 1.27; DIAL, DS = cab(DIAL0), DS0 * KC; DT = np.radians(20); IM = np.array([-.0169, 1.2180, .5050]); PITCH = -3.
PIVOT0, LEVER0 = np.array([-.0088, .2655, .4941]), .3567; PIVOT, LEVER = cab(PIVOT0), LEVER0 * KC; SHIFT = np.radians([-15.1, 10.1, 2.1, 3.7])          # gear lever: turning point, length, travel
TR = (lambda n, u: np.array([np.cross(u, n), u, n]))(unit(np.array([-.048, .244, -.969])), unit(np.array([.018, .970, .243])))          # added rev counter (60 mm): axes (right, up, towards the driver) ...
_a = TR[1] * .036 + TR[2] * .0138; TACHO = cab(np.array([-.3173, .9645, .8994]) - _a) + _a          # ... and centre of its dial, solved from a photo of the real car and the video still; its true size stays, its foot stays on the pad
MA = (lambda R: np.array([-R[:, 0], R[:, 1], R[:, 2]]))(Rotation.from_rotvec(np.radians([-5.0, -4.1, .92])).as_matrix())          # tyre pressure monitor on the dashboard: axes (right for the driver, up, away from the driver) ...
_a = MA[2] * .045; MON = cab(np.array([-.0553, .9287, .9391]) + _a) - _a - (0, .0043, .003)          # ... and place; solved from a photo of the real car and the video still together, true size, lying on the pad
def mon(x, y, z): x, y, z = np.broadcast_arrays(*(np.atleast_1d(np.asarray(q, float)) for q in (x, y, z))); return np.c_[x, y, z] / 1000 @ MA + MON          # millimetres of the monitor -> car
# colour class: colour, material (soft/hard = grained plastic, sat = smooth plastic, cloth, felt, skin = leather, metal, gloss)
COL = dict(pad=((56, 56, 60), 'soft'), beige=((166, 158, 144), 'hard'), beige2=((147, 140, 128), 'hard'), dash2=((50, 50, 53), 'sat'), grey=((92, 91, 94), 'sat'), dark=((37, 37, 40), 'hard'), black=((16, 16, 17), 'sat'), key=((40, 40, 43), 'sat'), hole=((7, 7, 8), 'sat'), ring=((150, 144, 134), 'sat'), plate=((174, 168, 156), 'sat'), roof=((156, 152, 144), 'felt'), visor=((160, 154, 143), 'hard'),
           carpet=((26, 26, 28), 'felt'), sheet=((38, 38, 41), 'sat'), cloth=((146, 141, 132), 'cloth'), bucket=((23, 23, 25), 'felt'), shell=((14, 14, 15), 'gloss'), belt=((158, 20, 26), 'cloth'), belt2=((52, 51, 53), 'cloth'), metal=((150, 146, 136), 'metal'), bare=((158, 154, 142), 'sat'), steel=((150, 152, 156), 'metal'), gloss=((13, 13, 15), 'gloss'), red=((190, 26, 24), 'gloss'), white=((205, 205, 200), 'sat'), lens=((190, 188, 180), 'gloss'), knob=((162, 164, 168), 'metal'), cons=((62, 62, 66), 'hard'), mat=((40, 40, 44), 'felt'), boot=((20, 20, 21), 'skin'), wire=((60, 60, 62), 'sat'), board=((28, 74, 48), 'sat'), amber=((214, 110, 20), 'gloss'),
           rim=((20, 20, 21), 'skin'), seam=((72, 72, 74), 'sat'), pad2=((30, 30, 32), 'sat'), silver=((156, 158, 162), 'metal'))
W = lambda y, z: shape.WID.ev(np.clip(np.asarray(y, float), .08, 1.46), np.asarray(z, float))          # half width of the body
def front(x, y): x, y = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(y, float)); return shape.cast(np.c_[abs(x), y, np.full(len(x), 2.3)], np.c_[abs(x), y, np.full(len(x), -.3)])[:, 2]
def above(x, z): x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(z, float)); return shape.cast(np.c_[abs(x), np.full(len(x), 1.7), z], np.c_[abs(x), np.full(len(x), .9), z])[:, 1]
W0 = lambda y, z: W(CC[1] + (np.asarray(y, float) - CC[1]) * KC, CC[2] + (np.asarray(z, float) - CC[2]) * KC) / KC          # the same two in the old frame
def front0(x, y): x, y = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.asarray(y, float)); return CC[2] + (front(x * KC, CC[1] + (y - CC[1]) * KC) - CC[2]) / KC

# ---------------------------------------------------------------- surfaces of the dashboard (old frame)
_y = [.44, .50, .55, .60, .65, .70, .75, .80, .84, .875, .90]; _mid = Pchip(_y, [.800, .768, .757, .758, .764, .772, .780, .790, .803, .819, .835]); _end = Pchip(_y, [.920, .876, .848, .826, .806, .793, .787, .797, .824, .862, .895]); _drv = Pchip([.44, .50, .55, .60, .65, .70, .735, .78, .83, .87, .90], [.850, .808, .781, .767, .759, .7555, .7575, .7738, .792, .8065, .8175])
def DZ(x, y): s = sm(.34, .66, abs(x)); return (1 - s) * _mid(y) + s * _end(y)                 # beige main panel
def DRZ(x, y): w = sm(-.590, -.515, x) * (1 - sm(-.128, -.092, x)); return (1 - w) * DZ(x, y) + w * _drv(y)          # driver's side: comes closer round the meter
S_L = lambda x, y: np.c_[x, y, DZ(x, y)]; S_R = lambda x, y: np.c_[x, y, DRZ(x, y)]; zm = lambda y: .805 + .364 * (np.asarray(y) - .87)       # plane of the meter surround
SH = lambda x, y: np.c_[x, y, .479 * np.asarray(y) + .371 + .30 * (np.asarray(x) - .04) ** 2]            # centre shield
RO = smooth_outline([(-.146, .832), (-.1475, .858), (-.1545, .872), (-.1655, .8845), (-.180, .897), (-.200, .912), (-.225, .9245), (-.260, .9330), (-.305, .9375), (-.345, .9385), (-.387, .9355), (-.420, .9275), (-.445, .9165), (-.468, .9025), (-.486, .8875), (-.499, .869), (-.5045, .850), (-.505, .837), (-.503, .806), (-.497, .774), (-.486, .757), (-.467, .749), (-.42, .742), (-.35, .738), (-.30, .737), (-.244, .740), (-.210, .745), (-.180, .752), (-.162, .766), (-.151, .793)], .006)
IO = ell((-.329, .835), .1615, .067, 96, 2.5)
_top = RO[RO[:, 1] > .866]; _top = _top[np.argsort(_top[:, 0])]
_X = np.linspace(-.72, .72, 721)
# soft pad, solved from six pictures of the same model, the video still and a photo of the real car at once (tools/cabin_points.json "hood"): front edge of the hood over the speedometer (x, y, z) ...
LIP = np.array([(-.5085, .8775, .8330), (-.490, .9000, .8030), (-.440, .9326, .7635), (-.380, .9570, .7285), (-.310, .9635, .7040), (-.240, .9500, .7230), (-.190, .9200, .7760), (-.170, .8935, .8150), (-.157, .8720, .8330), (-.145, .8680, .8320), (-.128, .8675, .8260), (-.110, .8670, .8180), (-.092, .8667, .8125)])
CREASE = np.array([(-.45, .955, .9195), (-.38, .968, .9195), (-.30, .9638, .9195), (-.265, .9496, .9190), (-.23, .9351, .9190), (-.195, .9192, .9190), (-.165, .9051, .9195), (-.14, .8923, .9190), (-.115, .8754, .9150)])           # ... foot line where the hood meets the flat top (x, z, y) ...
JOINT = np.array([(-.142, .8459), (-.085, .8530), (.0, .8592), (.12, .8668), (.25, .8690)])                         # ... and lower joint against the beige panel (x, y)
def _edge():
    """front edge of the soft pad (s = 0): height and depth along x; at the driver the lip of the hood"""
    a = abs(_X); y = np.interp(a, [0, .22, .40, .53, .62, .70], [.866, .868, .873, .878, .877, .874]); z = DZ(_X, .875) - .007; k = (_X >= LIP[0, 0]) & (_X <= LIP[-1, 0]); y[k], z[k] = Pchip(LIP[:, 0], LIP[:, 1] + .0015 * sm(-.16, -.19, LIP[:, 0]))(_X[k]), Pchip(LIP[:, 0], LIP[:, 2] - .002)(_X[k])
    for a0, b0 in ((-.092, -.070), (-.530, -.5085)): q = (_X >= a0) & (_X <= b0); i, j = np.searchsorted(_X, (a0 - 1e-9, b0 + 1e-9)); t = np.linspace(0, 1, j - i); f = t * t * (3 - 2 * t); y[i:j] = y[i - 1] * (1 - f) + y[j] * f; z[i:j] = z[i - 1] * (1 - f) + z[j] * f
    return gf1(y, 2.0), gf1(z, 2.5)
YE, ZE = _edge(); SN = np.array([-.030, 0, .007, .058, .076, .096, .125, .180, .262, .362, .402])
HX = np.array([-.66, -.55, -.45, -.36, -.27, -.18, -.08, .02, .12, .24, .36, .50, .66]); HT = np.array([[2.6, 0.1, -2.0, -3.0, -2.9, -2.6, -2.4, -1.6, -0.2, 1.6, 3.9, 6.6, 9.6], [3.3, 0.6, -2.8, -4.8, -4.8, -4.9, -5.4, -4.1, -2.0, 0.6, 3.2, 7.5, 11.2], [0.0, -2.1, -4.6, -7.0, -5.2, 0.6, 1.1, 0.4, 1.8, 2.5, 2.6, 5.6, 7.8]]) / 1000          # corrections of the height of the top: just behind the front, middle, at the windscreen (outline of the pad against the windscreen in seven pictures; heights at the tyre pressure monitor measured from photo and video together: the top runs flat, 0.930-0.932 m, under the monitor); then it falls a little to the glass, which stands 17 cm further forward there
def _pad():
    A = np.array([(-.0175, -.0244), (0, 0), (.0015, .0065), (.031, .0525), (.046, .0605), (.065, .0645)]); B = np.array([(-.0175, -.0244), (0, 0), (.0015, .006), (.030, .018), (.045, .0245), (.062, .030)]); zk, yk = [Pchip(CREASE[:, 0], CREASE[:, i])(_X.clip(-.45, -.115)) for i in (1, 2)]; e, h = zk - ZE, yk - YE
    C = np.stack([np.c_[0 * e - .0175, 0 * e - .0244], np.c_[0 * e, 0 * e], np.c_[0 * e + .0065, 0 * e + .0002]] + [np.c_[t * e, t * h - g * sm(.10, .20, e)] for t, g in ((.42, .0020), (.61, .0040), (.80, .0045))])
    aA, aB, aC = [np.array(q) for q in ([(.915, .932), (.965, .9305)], [(.940, .912), (.978, .913)], [(0, 0), (.990, .926)])]; zr = front0(_X.clip(-.62, .62), .9215) - .017; yr = .9215 - .012 * sm(.30, .60, abs(_X)); z8 = zr - np.minimum(.098, .55 * (zr - .965)); y8 = .9330 - .013 * sm(.30, .60, abs(_X))
    wC = gf1(np.clip((-.094 - _X) / .042, 0, 1), 1.5) * (1 - sm(.455, .535, -_X)); wB = np.where(_X > 0, sm(.28, .60, _X), (_X < -.30) * (1 - wC)); wA = (1 - wB) * (1 - wC); s = wA + wB + wC; zg = front0(_X.clip(-.62, .62), .885) - .016; dh = Pchip(HX, HT, axis=1)(_X.clip(-.66, .66)); w0 = 1 - wC / s
    P = np.zeros((11, len(_X), 2)); mix = lambda a, b, c: (wA[:, None] * a + wB[:, None] * b + wC[:, None] * c) / s[:, None]
    for i in range(6): P[i] = np.c_[ZE, YE] + mix(A[i], B[i], C[i])
    for i in range(2): P[6 + i] = mix(aA[i], aB[i], np.c_[zk, yk] if i == 0 else aC[i])
    P[8] = np.c_[z8, y8]; P[9] = np.c_[zr, yr]
    P[4, :, 1] += dh[0] * .5 * w0; P[5, :, 1] += dh[0] * w0; P[6, :, 1] += (dh[0] * .5 + dh[1] * .5) * w0; P[7, :, 1] += dh[1]; P[8, :, 1] += (dh[1] + dh[2]) / 2; P[9, :, 1] += dh[2]
    P[10] = np.c_[zg, np.full(len(_X), .885)]; P[3:10] = gf1(P[3:10], 2.5, axis=1); q = np.linspace(SN[0], SN[-1], 220); T_ = Pchip(SN, P, axis=0)(q); return [RectBivariateSpline(q, _X, T_[..., k], kx=3, ky=3) for k in (0, 1)]
_PZ, _PY = _pad()
def S_P(x, s): x, s = np.asarray(x, float), np.clip(s, SN[0], SN[-1]); return np.c_[x, _PY.ev(s, x), _PZ.ev(s, x)]
def PAD(x, s): return cab(S_P(np.asarray(x, float) / KC, s))          # the same in the car: x of the car
def ye(x): return np.interp(x, _X, YE)
def yj(x): x = np.asarray(x, float); return np.where((x > -.1425) & (x < .20), np.minimum(np.interp(x, JOINT[:, 0], JOINT[:, 1]), ye(x)), ye(x))          # lower end of the pad: joint against the beige panel
def frame(S, a, b, out):
    """place and axes (rows: right of the viewer, up, towards the viewer) on a surface"""
    e = 1e-3; a, b = np.array([a, a + e, a]), np.array([b, b, b + e]); X = S(a, b); n = unit(np.cross(X[1] - X[0], X[2] - X[0])); n = n if n @ np.asarray(out, float) > 0 else -n; r = unit(np.cross((0, 1., 0) if abs(n[1]) < .9 else (0, 0, 1.), n)); return X[0], np.array([r, np.cross(n, r), n])
seg = lambda *p: np.array(p, float)
poly = lambda p, r=0.: (lambda g: g.buffer(-r, join_style=2).buffer(r, quad_segs=6) if r else g)(Polygon(p).buffer(0))
rect = lambda x0, x1, y0, y1, r=.003: poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], r)
INK = (46, 45, 46); LITE = (206, 205, 200)
groove = lambda p, w=.0022, k=.38: ('line', seg(*p), w, k)                       # dark joint
icon = lambda *a: ('icon',) + a


def round_vent(C, S, a, b, out):
    P, R = frame(S, a, b, out); C.lathe('beige', [(-.020, .0345), (.0025, .0350), (.0045, .0375), (.0045, .0415), (.0020, .0450), (-.004, .0462)], 40, P, R, out=R[2], angle=50); C.lathe('hole', [(-.042, .0004), (-.042, .0345), (.0, .0349)], 32, P, R, out=lambda c: P - c + R[2] * .03, angle=30)
    T = R.copy(); a_ = np.radians(24); T[1], T[2] = R[1] * np.cos(a_) + R[2] * np.sin(a_), -R[1] * np.sin(a_) + R[2] * np.cos(a_)
    for k in (-.024, -.012, 0, .012, .024): C.box('key', P + R[1] * k - R[2] * .009, (2 * (.0342 ** 2 - k * k) ** .5, .0016, .017), R=T, d=.7, lr=False)
    C.box('key', P - R[2] * .010, (.0016, .066, .015), R=R, d=.7, lr=False); C.box('grey', P + R[2] * .0005, (.009, .012, .006), .0015, R, lr=False); C.lathe('gloss', [(-.004, .0335), (-.0015, .0342), (-.004, .0349)], 40, P, R, out=R[2], lr=False)


def square_vent(C, a0, a1, s0, s1):
    """one of the two middle outlets in the front of the pad: frame, five blades, upright blades behind"""
    P, R = frame(S_P, (a0 + a1) / 2, (s0 + s1) / 2, (0, .3, -1)); w, h = a1 - a0, s1 - s0; ring = lambda dx, dz: [P + R[0] * x + R[1] * y + R[2] * dz for x, y in rounded([(-w / 2 - dx, -h / 2 - dx), (w / 2 + dx, -h / 2 - dx), (w / 2 + dx, h / 2 + dx), (-w / 2 - dx, h / 2 + dx)], .004)]
    n = min(len(ring(q, 0)) for q in (0, -.004)); rs = lambda dx, dz: [LineString(np.r_[r, r[:1]]).interpolate(t, normalized=True).coords[0] for r in [np.array(ring(dx, dz))] for t in np.linspace(0, 1, 60, endpoint=False)]
    C.sheet('black', [rs(.0018, -.0005), rs(.0012, .0012), rs(-.0012, .0012), rs(-.0022, -.0010), rs(-.0030, -.040)], R[2], True, angle=40); q = rs(-.0030, -.040); C.add('hole', np.r_[q, [np.mean(q, 0)]], [(i, (i + 1) % 60, 60) for i in range(60)], None, R[2], lr=False)
    a_ = np.radians(18); T = R.copy(); T[1], T[2] = R[1] * np.cos(a_) + R[2] * np.sin(a_), -R[1] * np.sin(a_) + R[2] * np.cos(a_)
    for y in np.linspace(-h / 2 + .0055, h / 2 - .0055, 5): C.box('key', P + R[1] * y - R[2] * .010, (w - .006, .0017, .017), R=T, d=.8, lr=False)
    for x in np.linspace(-w / 2 + .012, w / 2 - .012, 7): C.box('key', P + R[0] * x - R[2] * .028, (.0014, h - .006, .016), R=R, d=.4, lr=False)
    C.box('grey', P + R[0] * .006 - R[2] * .0015, (.008, .013, .006), .0015, R, lr=False)


def dash(C):
    """soft pad on top, beige panels on both sides, lids, vents, switches of the driver's side"""
    en = lambda y, sx=1: float(W0(y, DZ(.68, y))) - .024; U = (0, 0, -1); hv = lambda a, b: rect(a, b, .0085, .0525, .004)
    xe = lambda s: np.array([min(float(W0(p[1], p[2])) - .020, np.interp(cab(p)[2], [.80, .85, .89, .917, .932, .965, .985, 1.002, 1.03], [.70, .605, .548, .523, .518, .512, .498, .472, .43]) / KC) for p in S_P(np.full(len(s), .60), s)]); ss = np.linspace(0, SN[-1], 60); e = np.minimum(xe(ss), .690);          # its corners at the glass are cut back (front recorder)
    P = Polygon(np.r_[np.c_[e, ss], np.c_[-e[::-1], ss[::-1]]]).buffer(0); xj = np.linspace(.13, -.142, 30); P = P.union(Polygon(np.r_[np.c_[xj, (yj(xj) - ye(xj)) * 1.16 - .0002], [(-.1475, -.010), (-.1500, .004), (.13, .004)]]).buffer(0)); slot = lambda sx: poly([(sx * .528, .012), (sx * .586, .010), (sx * .592, .034), (sx * .532, .042)], .004)
    P = P.difference(hv(.066, .170)).difference(hv(-.059, .048)).difference(slot(1)).difference(slot(-1)); dots = [('dot', (-.0765, .0185), .0022, .25), ('dot', (-.0925, .0200), .0022, .25), ('line', seg((-.2716, .3240), (-.2700, .3330), (-.2600, .3390), (-.2370, .3420), (0, .3435), (.2460, .3420), (.2740, .3390), (.2820, .3330), (.2832, .3240)), .0030, .22)]
    C.panel('pad', P, S_P, lambda X: np.c_[X[:, 0] * 0, X[:, 0] * 0 + 1., X[:, 0] * 0 - .6], .0035, .014, .0125, ink=dots, sk=1.); square_vent(C, .066, .170, .0085, .0525); square_vent(C, -.059, .048, .0085, .0525)
    for sx in (1, -1):                                                                   # slanted outlets for the side windows
        c = np.array([(sx * a, b) for a, b in ((.528, .012), (.586, .010), (.592, .034), (.532, .042))]); q = S_P(c[:, 0], c[:, 1]); Pn, R = frame(S_P, sx * .56, .025, (0, .8, -.6)); C.add('hole', q - R[2] * .016, [(0, 1, 2), (0, 2, 3)], None, R[2], lr=False)
        for t in np.linspace(.14, .88, 6): a, b = c[0] + (c[3] - c[0]) * t, c[1] + (c[2] - c[1]) * t; m = S_P(np.array([a[0], b[0]]), np.array([a[1], b[1]])); d = unit(m[1] - m[0]); d = d if d @ R[0] > 0 else -d; C.box('key', m.mean(0) - R[2] * .0045, (np.linalg.norm(m[1] - m[0]) - .002, .0018, .009), R=np.array([d, np.cross(R[2], d), R[2]]), lr=False)
        q = np.linspace(-.33, .33, 14); f = lambda d: np.c_[q, S_P(q, np.full(14, d))[:, 1] + .0010, S_P(q, np.full(14, d))[:, 2]]
    for a, b in ((.039, .244), (-.2326, -.0042)):                                         # defroster slots near the windscreen, places from the front recorder
        q = np.linspace(a, b, 16); f = lambda d: S_P(q, np.full(16, d)) + (0, .0012, 0); C.sheet('hole', [f(.3276), f(.3364)], (0, 1, 0), d=.6)
        for g in np.linspace(a + .008, b - .008, 18): p = S_P(np.array([g]), np.array([.3320]))[0]; C.box('pad', p + (0, .0014, 0), (.0024, .0016, .009), d=.4, lr=False)
    for sx in (1, -1): n = np.linspace(.84, 1.02, 10); C.sheet('hole', [unc(np.c_[a_ * sx + 0 * n, .908 - .02 * sm(.93, 1.02, n), n]) for a_ in (.44, .54, .612)], (0, 1, 0), d=.25)          # dark below the cut corners
    # left: main panel, glove box lid with its handle, small lid
    lid = smooth_outline([(.236, .706), (.256, .7135), (.386, .717), (.590, .710), (.612, .698), (.6215, .667), (.6145, .606), (.590, .553), (.552, .490), (.229, .490), (.2275, .60), (.2290, .690)], .01, {8, 9}); lid = Polygon(lid); small = rect(.514, .611, .735, .7605, .005); xs = np.linspace(.214, .655, 14)
    low = Polygon([(.08, .30), (.08, .497), (.21, .503), (.325, .514), (.47, .511), (.60, .491), (.72, .478), (.72, .30)]); P = Polygon(np.r_[np.c_[xs, ye(xs) + .008], [(en(y), y) for y in (.868, .84, .80, .75, .70, .65, .60, .55, .50, .47)], [(.08, .47), (.08, .62), (.145, .70), (.187, .735), (.203, .80)]]).buffer(0).difference(low)
    C.panel('beige', P.difference(lid.buffer(.0012)).difference(Point(.565, .824).buffer(.0452, quad_segs=12)).difference(small.buffer(.0008)), S_L, U, .005, .016); C.panel('beige', small, S_L, U, .0015, .006, ink=[groove([(.545, .7365), (.580, .7365)], .0012, .6)])
    g = rect(.377, .461, .627, .676, .009); L = lid.buffer(-.0012).difference(low); C.panel('beige', L.difference(g), S_L, U, .004, .014); deep = lambda x, y: S_L(x, y) + (0, 0, .024); C.panel('beige2', g.buffer(.003), deep, U, .002, .004, skirt=False); q, R = frame(S_L, .419, .660, U); C.box('beige', q - R[2] * .010, (.079, .026, .012), .004, R @ np.eye(3)); round_vent(C, S_L, .565, .824, U)
    # right: panel round the meter, lid, vent, row of switches, joints of the knee cover
    low = Polygon([(-.03, .30), (-.03, .530), (-.143, .522), (-.25, .516), (-.50, .513), (-.60, .505), (-.72, .488), (-.72, .30)]); xl, xr = np.linspace(-.150, -.112, 5), np.linspace(-.655, -.503, 10); up = np.r_[np.c_[xr, ye(xr) + .006], [(-.488, .882), (-.47, .895), (-.18, .890), (-.160, .868)], np.c_[xl, yj(xl) + .006], [(-.080, .80), (-.05, .66), (-.03, .52)], [(-.03, .47)], [(-en(y), y) for y in (.47, .50, .55, .60, .65, .70, .75, .80, .84, .868)]]
    small = rect(-.635, -.532, .703, .742, .005); sw = [(-.527, .022), (-.5535, .022), (-.580, .022), (-.608, .022), (-.6385, .028)]; H = Polygon(up).buffer(0).difference(low).difference(Polygon(RO).buffer(.0014)).difference(Point(-.565, .824).buffer(.0452, quad_segs=12)).difference(small.buffer(.0008))
    for x, w in sw: H = H.difference(rect(x - w / 2, x + w / 2, .597, .637, .003).buffer(.0007))
    H = H.difference(rect(-.186, -.160, .682, .700, .002)); C.panel('beige', H, S_R, U, .005, .016, ink=[groove([(-.455, .583), (-.70, .583)]), groove([(-.602, .583), (-.602, .49)]), groove([(-.455, .583), (-.452, .60), (-.43, .612), (-.06, .612)])])
    C.panel('beige', small, S_R, U, .0015, .006); round_vent(C, S_R, -.565, .824, U); C.panel('hole', rect(-.186, -.160, .682, .700, .002).buffer(.001), lambda x, y: S_R(x, y) + (0, 0, .010), U, .001, .002)
    for x, w in sw[:3]: C.panel('grey', rect(x - w / 2, x + w / 2, .597, .637, .003), S_R, U, .0015, .008)
    x, w = sw[3]; C.panel('black', rect(x - w / 2, x + w / 2, .597, .637, .003).difference(rect(x - .008, x + .008, .600, .634, .002)), lambda a, b: S_R(a, b) - (0, 0, .001), U, .0015, .022); C.panel('hole', rect(x - .009, x + .009, .599, .635, .002), lambda a, b: S_R(a, b) + (0, 0, .020), U, .001, .002)
    x, w = sw[4]; C.panel('black', rect(x - w / 2, x + w / 2, .597, .637, .003), S_R, U, .0015, .008, d=1.6, ink=[icon('beam', (x - .006, .617), .008, LITE), ('text', '0', (x + .006, .617), .0045, LITE)]); q, R = frame(S_R, x + .006, .617, U); C.box('key', q + R[2] * .001, (.008, .015, .005), .0015, R)
    # under the dashboard: dark
    for s0, b in ((1, [(.66, .478), (.60, .491), (.47, .511), (.325, .514), (.21, .503), (.07, .497)]), (-1, [(-.03, .530), (-.143, .522), (-.25, .516), (-.50, .513), (-.60, .505), (-.66, .492)])): b = np.array(b); C.sheet('hole', [np.c_[b[:, 0], b[:, 1] + .004, DZ(b[:, 0], b[:, 1]) + .012], np.c_[b[:, 0], b[:, 1] + .03, b[:, 0] * 0 + .99]], (0, -1, 0), d=.25)


def stack(C):
    """centre shield with the heater knobs; above it the opening of the taken-out audio with its brackets, box and wires (as the real car is now)"""
    U = (0, .43, -.9); O = smooth_outline([(.186, .7355), (.177, .694), (.160, .632), (.132, .581), (.100, .5465), (.070, .5335), (.036, .5305), (.010, .5345), (-.0035, .558), (-.0225, .614), (-.0405, .668), (-.0635, .7355)], .008, {0, 7, 11}); bar = rect(-.0185, .1375, .7035, .7235, .004)
    C.panel('beige', Polygon(O).difference(bar.buffer(.0006)), SH, U, .006, .110, .02, sk=.9); st = Polygon([(-.0663, .7355), (-.0433, .668), (-.0253, .614), (-.0063, .558), (.0065, .5365), (-.020, .5375), (-.045, .5445), (-.063, .557), (-.079, .606), (-.088, .671), (-.0975, .7355), (-.1175, .8515), (-.0994, .8515)]).buffer(-.002).buffer(.002)
    C.panel('beige', st, SH, U, .004, .085, .02, sk=.9, ink=[groove([(.0, .5735), (-.080, .5835)])])
    # row of buttons: light ends, blank, hazard, rear window
    C.panel('ring', bar, lambda x, y: SH(x, y) - (0, 0, .0012), U, .002, .007); n = lambda x0, x1, h: (rect(x0, x1, .7055, .7215, .0012), lambda x, y: SH(x, y) + np.array(U) * h)
    for x0, x1, c, ic in ((.0785, .1130, 'grey', None), (.0435, .0780, 'red', 'hazard'), (.0085, .0430, 'grey', 'rear')): g, S = n(x0, x1, .0040); C.panel(c, g, S, U, .0014, .006, d=1.7, ink=[icon(ic, ((x0 + x1) / 2, .7135), .0105, (240, 238, 232) if c == 'red' else LITE)] if ic else [])
    sc = lambda c, r, a0, a1, n, l: [('line', [np.array(c) + r * np.array([-np.sin(a), np.cos(a)]), np.array(c) + (r + l) * np.array([-np.sin(a), np.cos(a)])], .0009, LITE) for a in np.radians(np.linspace(a0, a1, n))]           # marks; angles clockwise from the top for the viewer
    at = lambda c, r, a: np.array(c) + r * np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))]); arc = lambda c, r, a0, a1, w, col: ('line', [at(c, r, a) for a in np.linspace(a0, a1, 40)], w, col)
    K1, K2, K3 = (.106, .656), (.033, .656), (.043, .579)
    i1 = [arc(K1, .0265, -150, -60, .0013, LITE), arc(K1, .0265, 60, 150, .0013, LITE)] + [icon(k, at(K1, .0285, a), .0062, INK) for k, a in (('face', -122), ('both', -62), ('feet', 0), ('mix', 62), ('wind', 122))]
    i2 = [arc(K2, .0270, -135, -8, .0022, (52, 120, 190)), arc(K2, .0270, 8, 135, .0022, (196, 52, 44)), ('dot', at(K2, .0270, -142), .0022, (52, 120, 190)), ('dot', at(K2, .0270, 142), .0022, (196, 52, 44))]
    i3 = [('text', t, at(K3, .0345, a), .0050, INK) for t, a in (('OFF', -62), ('1', -30), ('2', 0), ('3', 30), ('4', 62))] + [icon('fan', at(K3, .0350, -100), .0062, INK), arc(K3, .0350, 84, 128, .0012, INK)]
    for c, r, rk, ink, turn in ((K1, .0342, .0205, i1, 62), (K2, .0342, .0205, i2, -70), (K3, .0415, .0260, i3, -62)):
        P, R = frame(SH, *c, U); C.panel('ring', Point(c).buffer(r, quad_segs=16), lambda x, y: SH(x, y) + np.array(U) * .0014, U, .0012, .004, .02, ink=ink + [('ring', c, r - .0022, .0008, (112, 107, 100))], d=1.8); C.lathe('black', [(.001, rk * 1.13), (.0035, rk * 1.12), (.0042, rk * 1.04)], 36, P, R, out=R[2], angle=35)
        C.lathe('grey', [(.002, rk), (.0125, rk * .965), (.0148, rk * .90), (.0155, rk * .78), (.0155, .0004)], 36, P, R, out=lambda c_: c_ - P, angle=35); T = RZ(np.radians(-turn)).T @ R; C.box('grey', P + R[2] * .0195, (rk * .50, rk * 1.86, .015), .0035, T, 3); C.box('white', P + R[2] * .0273 + T[1] * rk * .45, (.0016, rk * .80, .0006), R=T)
    P, R = frame(SH, .099, .606, U); C.lathe('ring', [(.0, .0128), (.0022, .0126), (.0026, .0118)], 28, P, R, out=R[2]); C.panel('grey', Point(.099, .606).buffer(.0112), lambda x, y: SH(x, y) + np.array(U) * .0030, U, .0014, .003, ink=[('text', 'A/C', (.099, .6035), .0042, LITE), ('dot', (.099, .6110), .0011, (96, 60, 20))], d=1.9)
    # the opening of the audio: dark box, brackets with holes, metal box, plugs and wires
    E = np.array([(.186, .7345), (.203, .800), (.214, .868), (-.1045, .868), (-.0675, .7345)]); r0 = np.c_[E, [DZ(.19, .7345) + .004, DZ(.2, .80) + .004, DZ(.21, .868) + .002, .806, .728]]; r1 = np.array([(.19, .725, .93), (.20, .80, .93), (.20, .875, .93), (-.095, .875, .93), (-.075, .725, .93)]); C.sheet('hole', [r0, r1], lambda c: np.array([.05, .80, .80]) - c, True, d=.4); C.add('hole', np.r_[r1, [r1.mean(0)]], [(i, (i + 1) % 5, 5) for i in range(5)], None, (0, 0, -1), d=.4)
    br = lambda x, y: np.c_[x, y, np.maximum(.479 * np.asarray(y) + .386, DZ(np.asarray(x), np.asarray(y)) + .008)]; ho = lambda x: [('dot', (x, y), r, .06) for y, r in ((.752, .0036), (.775, .0026), (.800, .0040), (.826, .0026), (.848, .0036))]
    C.panel('metal', Polygon([(.196, .737), (.158, .737), (.158, .760), (.168, .766), (.168, .800), (.160, .806), (.160, .832), (.172, .838), (.172, .862), (.208, .862)]), br, U, .0012, .003, ink=ho(.182)); C.panel('metal', Polygon([(-.040, .737), (-.066, .737), (-.080, .790), (-.098, .862), (-.062, .862), (-.050, .836), (-.036, .830), (-.036, .806), (-.050, .800), (-.052, .766), (-.040, .760)]), br, U, .0012, .003, ink=ho(-.066))
    P, R = frame(SH, .072, .790, U); c = P - R[2] * .062; C.box('steel', c, (.150, .070, .070), .003, R, ink=()); C.panel('board', rect(.004, .140, .800, .820, .001), lambda x, y: SH(x, y) - np.array(U) * .0262, U, .0005, .002, ink=[('fun', lambda a, b: 1 + .5 * (np.sin(a * 900) * np.sin(b * 1100) > .55) - .35 * (np.sin(a * 310 + 1) * np.sin(b * 500) > .7))]); C.box('black', P - R[2] * .025 + R[1] * -.012, (.110, .012, .004), .001, R); C.box('white', P - R[2] * .023 + R[1] * .012 + R[0] * .035, (.018, .009, .010), .001, R)
    for i, (col, x0, x1, dy) in enumerate((('red', -.012, .050, -.010), ('wire', -.018, .020, -.016), ('amber', -.024, .070, -.006), ('board', -.020, .035, -.020), ('white', -.030, .010, -.012), ('wire', -.028, .085, -.022))):
        y0 = .836 - .004 * i; C.tube(col, [np.array([x0, y0, .84]), np.array([x0 + .004, y0 - .018, .800]), np.array([(x0 * 2 + x1) / 3, y0 - .050 + dy, .772]), np.array([(x0 + x1) / 2, y0 - .058 + dy, .776]), np.array([x1, y0 - .040 + dy, .806])], .0015, 6, d=.6, lr=False)


def meter(C):
    """surround of the speedometer, tunnel, underside of the hood"""
    n = (0, .342, -.940); S = lambda x, y: np.c_[x, y, zm(y)]; C.panel('dash2', Polygon(RO).buffer(-.0004).difference(Polygon(IO)), S, n, .0030, .026, .02); k = ell((-.329, .7965), .152, .061, 96, 2.5)
    C.sheet('black', [np.c_[IO, zm(IO[:, 1]) + .007], np.c_[(IO * 2 + k) / 3, zm((IO[:, 1] * 2 + k[:, 1]) / 3) + .030], np.c_[k, .868 + .364 * (k[:, 1] - .781) - .0008]], lambda c: np.array([-.329, .815, .80]) - c, True, angle=60)
    x = np.linspace(-.5062, -.1572, 70); e = .0008; p = S_P(x, 0 * x); q = unit(np.cross(S_P(x + e, 0 * x) - p, S_P(x, 0 * x + e) - p)); q = q * np.sign(q[:, 1:2]); a = p - q * .0135; y = np.interp(x, *_top.T) - .001; b = np.c_[x, y, zm(y) + .003]
    C.sheet('dash2', [a, (a * 2 + b) / 3 + (0, .003, 0), (a + b * 2) / 3 + (0, .003, 0), b], lambda c: np.array([-.33, .80, .66]) - c, d=.6, angle=60)
    F = RX(DT); F = np.array([F @ (-1, 0, 0), F @ (0, 1, 0), F @ (0, 0, -1)]); g = DIAL0 + (F[0] * (HUB[0] + .0914) + F[1] * (HUB[1] - .0212)) * DS0; C.lathe('white', [(-.0010, .0024), (.0084, .0024), (.0092, .0018), (.0092, .0002)], 24, g, F, out='solid', lr=False); C.lathe('black', [(-.0004, .0040), (.0007, .0037), (.0007, .0024)], 28, g, F, out=lambda c: c * 0 + F[2], lr=False)          # reset knob right below the small oval


def tacho(C):
    """added rev counter on its stand"""
    # silver ring 65 mm with a funnel to the opening of 55 mm, black body 60 mm, holder band with bolt and two flat feet (sizes: drawing and pictures of the maker)
    o = lambda c: c - TACHO; f = lambda c: TACHO + TR[2] * .06 - c; at = lambda r, u, h: TACHO + TR[0] * r + TR[1] * u + TR[2] * h
    C.lathe('silver', [(-.0020, .0299), (-.0020, .0323), (-.0014, .0325), (.0112, .0322), (.0126, .0318), (.0133, .0310)], 72, TACHO, TR, out=o, angle=32, d=1.5); C.lathe('silver', [(.0133, .0310), (.0131, .0302), (.0092, .0277)], 72, TACHO, TR, out=f, angle=32, d=1.5); C.lathe('black', [(.0092, .0277), (.0084, .0274), (.0002, .0273)], 60, TACHO, TR, out=f, angle=32)
    C.lathe('black', [(-.0018, .0300), (-.0270, .0300), (-.0320, .0250), (-.0320, .0004)], 60, TACHO, TR, out=o, angle=32); C.lathe('black', [(-.0088, .0300), (-.0088, .0312), (-.0188, .0312), (-.0188, .0300)], 60, TACHO, TR, out=lambda c: c - at(0, 0, -.0138), angle=32)
    w = np.linspace(.05, .20, 300); s = np.interp(at(0, 0, -.0138)[2] - .0045, PAD(np.full(300, TACHO[0]), w)[:, 2], w); P, R = frame(PAD, TACHO[0] + .0008, s, (0, 1, 0)); B = at(0, -.0306, -.0138); u = unit(B - P); E = np.array([R[0], u, np.cross(R[0], u)]); foot = lambda a, b: P + np.asarray(a)[:, None] * R[0] + np.asarray(b)[:, None] * R[1] + R[2] * .0018
    C.panel('black', shapely.union_all([rect(-.028, .028, m - .0060, m + .0060, .0040) for m in (-.0150, .0150)] + [rect(m - .0022, m + .0022, -.0150, .0150, .0002) for m in (-.0062, .0062)]), foot, (0, 1, 0), .0005, .0022, .006, lr=False)
    for m in (-.0062, .0062): C.box('black', (P + B) / 2 + R[0] * m, (.0016, np.linalg.norm(B - P) + .0030, .0100), R=E, lr=False)
    m = P + (B - P) * .55; C.tube('steel', [m - R[0] * .0105, m + R[0] * .0100], .0017, 10, lr=False); C.lathe('steel', [(-.0005, .0032), (.0022, .0032), (.0027, .0027), (.0027, .0004)], 6, m - R[0] * .0100, np.array([R[2], R[1], -R[0]]), out='solid', lr=False)
    j = PAD(np.array([-.310, -.314, -.318]), np.array([.150, .230, .345])) + (0, .0024, 0); C.tube('black', [at(.004, -.016, -.0315), at(.005, -.021, -.040), j[0], j[1], j[2] - (0, .001, 0)], .0019, 6, lr=False)


# ---------------------------------------------------------------- tyre pressure monitor (solar, USB), all in millimetres: sizes from the shop's pictures and its 85 x 95 mm
MR, MY, MZ = 13.9, 14., 14.5                                                                 # the lying cylinder: radius, height and depth of its axis; length 95
def on_pad(X, r):
    """lifts the places X of a cable (radius r) that would sink into the soft pad"""
    X = np.array(X, float); g = np.linspace(SN[0], SN[-1], 900)
    for i, h in enumerate(np.broadcast_to(r, len(X))):
        P = PAD(np.full(900, X[i, 0]), g); j = int(np.clip(np.linalg.norm(X[i] - P, axis=1).argmin(), 1, 898)); m = unit(np.cross(P[j + 1] - P[j - 1], (1., 0, 0))); d = (X[i] - P[j]) @ m
        if abs(d) < .008 and d < h + .0002: X[i] += m * (h + .0002 - d)
    return X


def mon_face():
    """outline (x, y) of the flat glossy front: straight below, round corners above; it leans back a little"""
    w, r, a = 43.8, 7., np.radians(np.linspace(0, 90, 9)); q = np.c_[w - r + r * np.cos(a), 25 - r + r * np.sin(a)]; return np.r_[[(-w, 4.), (w, 4.)], q, (q * (-1, 1))[::-1]]
mon_z = lambda y: 4.9 + (np.asarray(y, float) - 4) * 2.4 / 21


def tpms(C):
    """solar tyre pressure monitor of the real car: cylinder with a flat glossy front (picture plate: dials), three buttons, solar plate behind, ringed ends, USB plug and cable"""
    A, B = np.meshgrid(np.linspace(0, 1, 22), np.linspace(0, 1, 9)); q = (lambda c: (c[0] * (1 - A) + c[1] * A) * (1 - B) + (c[3] * (1 - A) + c[2] * A) * B)([np.array(e)[:, None, None] for e in ((.0251, .9968), (-.1478, 1.0146), (-.1612, .9801), (.0180, .9570))]); q = [q[0] * KC, CC[2] + (q[1] - CC[2]) * KC]; g = np.linspace(.12, .345, 300)          # thin dark mat under the monitor, seen by the front recorder (places x, z of its corners)
    y = np.array([np.interp(z, *(lambda P: (P[:, 2], P[:, 1]))(PAD(np.full(300, x), g))) for x, z in zip(q[0].ravel(), q[1].ravel())]).reshape(A.shape); C.sheet('mat', np.stack([q[0], y + .0011 - .0006 * (np.minimum(np.minimum(A, 1 - A) * 21, np.minimum(B, 1 - B) * 8) < .5), q[1]], -1), (0, 1, 0), d=1., lr=False)
    k = dict(lr=False); loc = lambda c: (c - MON) @ MA.T * 1000; away = lambda c: (loc(c) - (0, MY, MZ)) * (0, 1, 1) @ MA; mid = mon(0, 14, 14)[0]; O = mon_face(); th = lambda y: MR * np.arccos((MY - np.asarray(y, float)) / MR) / 1000
    cy = lambda a, b, h=0.: mon(np.asarray(a) * 1000, MY - (MR + h) * np.cos(np.asarray(b) * 1000 / MR), MZ - (MR + h) * np.sin(np.asarray(b) * 1000 / MR))          # a: to the right, b: way round the cylinder from below over the front to the top
    C.panel('black', Polygon([(-.0470, -.006), (.0470, -.006), (.0470, .056), (-.0470, .056)]).difference(Polygon(np.c_[O[:, 0] / 1000, th(O[:, 1])])), cy, away, .0002, 0., .0036, skirt=False, flip=False, **k)
    q = np.array(shapely.segmentize(Polygon(O).exterior, 3.).coords)[:-1]; C.sheet('black', [cy(q[:, 0] / 1000, th(q[:, 1])), mon(q[:, 0], q[:, 1], mon_z(q[:, 1]))], lambda c: mon(0, 14, 2) - c, True, angle=30, **k)
    for sg in (1, -1):                                                                       # ends with fine rings
        p = [(-.6, MR), (.1, MR), (.5, MR - .5), (.5, 12.6)] + [e for r in np.arange(12.2, 6., -1.05) for e in ((.5, r), (.1, r - .12), (.1, r - .50), (.5, r - .62))] + [(.5, .0004)]; C.lathe('black', np.array(p) / 1000, 48, mon(sg * 47., MY, MZ)[0], np.array([MA[1], MA[2], MA[0] * sg]), out=lambda c: c - mid, angle=28, **k)
    b0, b1, bm = .0428, .0484, .0452                                                         # light buttons on top
    for P, ink in (([(-.0214, b0), (-.0086, b0), (-.0084, b1), (-.0236, b1), (-.0236, bm)], [('poly', [(-.0178, .0456), (-.0142, .0442), (-.0142, .0470)], (232, 232, 230))]), ([(-.0064, b0), (.0064, b0), (.0070, b1), (-.0070, b1)], [('text', 'M', (0, .0456), .0027, (232, 232, 230))]), ([(.0214, b0), (.0236, bm), (.0236, b1), (.0084, b1), (.0086, b0)], [('poly', [(.0178, .0456), (.0142, .0442), (.0142, .0470)], (232, 232, 230))])):
        C.panel('silver', poly(P, .0008), lambda a, b: cy(a, b, .9), away, .0007, .0018, .003, flip=False, ink=ink, d=2.5, **k)
    # plate behind the cylinder with the solar cells
    U = Pchip([17, 20.6, 25.8, 32.6, 38.5, 50.4, 62, 75, 86.4], [27.67, 26.8, 23., 20.4, 17.9, 13.7, 10., 5.6, 1.7]); L = Pchip([14.5, 22.5, 28.6, 36, 46, 56, 64, 75, 86.4], [.2, 1.3, 2.4, 3.6, 4., 2.6, 1.1, -1.2, -3.5]); top = lambda a, b, h=0.: mon(np.asarray(a) * 1000, U(np.asarray(b) * 1000) + h, np.asarray(b) * 1000); und = lambda a, b: mon(np.asarray(a) * 1000, L(np.asarray(b) * 1000), np.asarray(b) * 1000); up = MA[1]
    z = np.linspace(20.2, 34, 14); a = np.radians(np.linspace(0, 90, 7)); s = np.r_[[(46.9, 17.5)], np.c_[(47.5 - 9.2 * np.sqrt(1 - ((34 - z) / 14) ** 2)).clip(None, 46.9), z], [(38.3, 60)], np.c_[34.3 + 4 * np.cos(a), 82.4 + 4 * np.sin(a)]] / 1000; E = Polygon(np.r_[s, (s * (-1, 1))[::-1]]); w = rect(-.0337, .0337, .0307, .0824, .0010)
    C.panel('black', E.difference(w), top, up, .0006, .0014, .004, flip=False, ink=[('line', [(x - .0028, .0238), (x + .0028, .0238)], .0010, .2) for x in (-.016, 0, .016)], **k); C.panel('gloss', w.buffer(.0002), lambda a, b: top(a, b, -.8), up, .0002, 0., .006, skirt=False, flip=False, d=4., ink=[('fun', lambda a, b: np.where((abs(b - .0566) < .0007), .6, 1 + 4.2 * np.exp(-(((a + .00055) % .00115 - .000575) / .00012) ** 2) + .5 * (b > .0566)))], **k)
    q = np.array(shapely.segmentize(E.exterior, .004).coords)[:-1]; C.sheet('black', [top(q[:, 0], q[:, 1], -.5), und(q[:, 0], q[:, 1])], lambda c: c - mon(0, 8, 45), True, angle=40, **k); C.panel('black', E, und, -up, .0002, 0., .008, skirt=False, d=.4, **k)
    # USB plug in the end on the driver's side, bend protection, cable down to the opening of the audio (its way read in a photo of the real car)
    C.box('black', mon(57., MY, MZ)[0], (.0190, .0090, .0070), .0009, MA, **k); p0 = mon(66.4, MY, MZ)[0]
    q = np.array([(-.1341, .9399, .9472), (-.1366, .9378, .9465), (-.1384, .9351, .9445), (-.1394, .9318, .9405), (-.1398, .9285, .9345), (-.1392, .9253, .9270), (-.1389, .9230, .9143), (-.1398, .9217, .8974), (-.1391, .9197, .8887), (-.1377, .9169, .8840), (-.1344, .9114, .8763), (-.1320, .9059, .8666), (-.1294, .9013, .8571), (-.1272, .8964, .8485), (-.1190, .8845, .8330), (-.1100, .8742, .8195), (-.1010, .8627, .8089), (-.0920, .8523, .8014), (-.0778, .8483, .7983), (-.0598, .8462, .7966), (-.048, .840, .7985), (-.040, .826, .8125), (-.034, .801, .8465)])
    q = np.r_[[p0, p0 + MA[0] * .005], cab(q)]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; f = Pchip(l, gf1(q, .6, axis=0, mode='nearest')); s = np.r_[np.linspace(0, .010, 21), np.linspace(.0105, l[-1], 110)]; r = np.where(s <= .010, np.where((s / .001).astype(int) % 2 == 0, .0027, .0021) - s * .06, .0017); C.tube('black', on_pad(f(s), r), r, 9, **k)


def column(C):
    """beige cover of the steering column, two stalks with their signs, ignition lock"""
    R = steer_matrix(); f = lambda x, y, z: STEER + np.array([x, y, z]) @ R; n = 40; t = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2; se = lambda c, k: np.sign(c) * abs(c) ** k
    rows = [[f(hx * se(np.cos(p), .72), y0 + hy * se(np.sin(p), .72), z) for p in t] for z, hx, hy, y0 in ((.047, .030, .030, -.006), (.045, .046, .043, -.008), (.050, .051, .049, -.010), (.105, .054, .052, -.012), (.115, .054, .052, -.012), (.21, .060, .056, -.012), (.34, .064, .060, -.010))]
    C.sheet('beige', rows, lambda c: c - (STEER + np.outer((c - STEER) @ R[2], R[2])), True, angle=50, ink=lambda u, w: [groove([(0, w[4] - .002), (u[-1], w[4] - .002)], .0014, .5)] + [groove([(u[k], w[1]), (u[k], w[-1])], .0012, .5) for k in (10, 30)])
    for sx, pts, r in ((1, [(.040, .012, .100), (.090, .028, .092), (.140, .044, .082), (.178, .055, .072)], (.0065, .0075, .0105, .0112)), (-1, [(-.040, .012, .100), (-.090, .028, .092), (-.140, .044, .082), (-.178, .055, .072)], (.0065, .0075, .0105, .0112))):
        P = np.array([f(*p) for p in pts]); C.tube('key', P, r, 14); d = unit(P[-1] - P[-2]); C.lathe('black', [(-.001, .0116), (.0110, .0118), (.0140, .0100), (.0142, .0004)], 24, P[-1], np.array([unit(np.cross((0, 1., 0), d)), np.cross(d, unit(np.cross((0, 1., 0), d))), d]), out='solid')
        o = unit(np.array([0, .35, -1.]) - d * (np.array([0, .35, -1.]) @ d)); up = np.cross(o, d) if np.cross(o, d)[1] > 0 else -np.cross(o, d); rt = np.cross(up, o); rt = rt if rt[0] < 0 else -rt; c = P[2] * .62 + P[3] * .38 + o * .0114; ic = ([icon('wiper', (-.012, 0), .009, LITE), ('text', 'OFF', (.006, .0035), .0030, LITE), ('text', 'INT', (.006, 0), .0030, LITE), ('text', 'LO', (.006, -.0035), .0030, LITE)] if sx > 0 else [icon('beam', (.000, 0), .008, LITE), icon('turn', (-.015, 0), .008, LITE), ('text', 'OFF', (.013, -.003), .0030, LITE)])
        q = rect(-.021, .021, -.0052, .0052, .002); g = np.concatenate(tri_poly(q)); C.add('key', c + g[:, :1] * rt + g[:, 1:] * up, np.arange(len(g)).reshape(-1, 3), g * (1, -1), o, ink=ic, inkmap=lambda a: np.asarray(a, float) * (1, -1), d=2.6, lr=False)
    P = f(-.052, -.030, .150); d = -R[0] * .75 - R[2] * .66; d = unit(d); e = unit(np.cross((0, 1., 0), d)); C.lathe('black', [(-.02, .0165), (.006, .0165), (.0085, .0145), (.0085, .0004)], 28, P, np.array([e, np.cross(d, e), d]), out='solid'); C.lathe('steel', [(.0086, .0095), (.0098, .0088), (.0098, .0004)], 24, P, np.array([e, np.cross(d, e), d]), out='solid')


# ---------------------------------------------------------------- doors, body side, roof
_bz, _by = np.array([(-1.10, 1.050), (-1.022, 1.006), (-.960, .989), (-.727, .973), (-.549, .958), (-.312, .943), (-.171, .938), (-.039, .923), (.063, .9165), (.172, .9075), (.303, .893), (.472, .869), (.651, .841), (.763, .826), (.90, .807)]).T
belt = Pchip(_bz, _by)                                                              # lower edge of the side windows, seen from inside
wall = lambda sx, d: (lambda z, y: np.c_[sx * (W(y, z) - (d(z, y) if callable(d) else d)), np.broadcast_to(np.asarray(y, float), np.shape(z)), z])          # inner side wall, d inside of the outer skin
BD = np.array([(-.243, .430), (-.20, .445), (-.12, .485), (-.04, .535), (.018, .587), (.042, .615), (.055, .642), (.065, .668), (.080, .684), (.113, .688), (.197, .672), (.284, .663), (.382, .653), (.461, .641), (.548, .622), (.597, .614), (.72, .590), (.765, .579)])          # upper edge of the dark part
_ez = [-.243, -.12, -.04, .01, .04, .065, .10, .19, .54, .62, .70, .765]; EY = Pchip(_ez, [.418, .473, .520, .558, .592, .622, .640, .636, .612, .598, .581, .569]); ED = Pchip(_ez, [.070, .072, .076, .084, .093, .101, .107, .111, .111, .105, .101, .102]); flare = lambda z: .023 * sm(.60, .765, z)
BY = lambda z: np.interp(z, *BD.T)


def ledge(sx):
    """top of the arm rest: a = along the car, b = 0 at the trim ... .055 at the inner edge"""
    def S(z, b): z = np.asarray(z, float); t = np.asarray(b, float) / .055; y = BY(z) * (1 - t) + EY(z) * t; d = (.057 + flare(z)) * (1 - t) + ED(z) * t; return np.c_[sx * (W(y, z) - d), y + .003 * np.sin(np.pi * np.clip(t, 0, 1)), z]
    return S


def button(C, S, a, b, w, h, out, ic=None, cls='key', dep=.004):
    """small rocker switch on a surface"""
    P, R = frame(S, a, b, out); C.box('hole', P - R[2] * .0008, (w + .003, h + .003, .002), R=R, lr=False); C.box(cls, P + R[2] * dep / 2, (w, h, dep + .002), .0014, R, lr=False)
    if ic: C.disc(cls, P + R[2] * (dep + .0011), R, box(-w * .42, -h * .42, w * .42, h * .42), d=3., lr=False, ink=[icon(ic, (0, 0), min(w, h) * .52, LITE)])


def front_door(C, sx):
    o = (-sx, 0, 0); d = lambda z, y: .050 + flare(z) + .010 * sm(0, .16, belt(z) - y) + .004 * sm(.16, .30, belt(z) - y); S = wall(sx, d); zz = np.linspace(.762, -.240, 40); top = np.c_[zz, belt(zz)]; low = np.array(LineString(BD).segmentize(.02).coords); low = low[(low[:, 0] > -.2399) & (low[:, 0] < .7619)]
    H = smooth_outline([(.4505, .735), (.453, .759), (.464, .766), (.500, .763), (.537, .758), (.557, .746), (.5615, .724), (.555, .707), (.520, .700), (.480, .695), (.459, .703)], .005); D = smooth_outline([(.284, .663), (.267, .697), (.245, .738), (.222, .767), (.203, .781), (.158, .795), (.097, .805), (.043, .807), (.011, .799), (-.009, .784), (-.021, .769), (-.023, .744), (-.015, .713), (.003, .642), (.024, .588)], .01, {0, 14})
    D = D[:np.argmin(np.hypot(*(D - (.024, .588)).T)) + 1]; P = Polygon(np.r_[top, [(-.240, .43)], low]).buffer(0); C.panel('beige', P.difference(Polygon(H)), S, o, .006, .020, .028, d=.6, ink=[groove(D, .0026, .42)])
    C.sheet('beige', [[S(np.array([q]), np.array([belt(q)]))[0] + np.array([sx * a, b, 0]) for q in zz] for a, b in ((.004, .0005), (.016, .003), (.030, .001), (.032, -.012))], lambda c: np.c_[c[:, 0] * 0 - sx * .5, c[:, 0] * 0 + 1, c[:, 0] * 0], d=.6); C.sheet('black', [[S(np.array([q]), np.array([belt(q)]))[0] + np.array([sx * a, b, 0]) for q in zz] for a, b in ((.030, .000), (.0305, .009), (.036, .013), (.044, .010), (.045, -.01))], lambda c: np.c_[c[:, 0] * 0 - sx * .5, c[:, 0] * 0 + 1, c[:, 0] * 0], d=.4, angle=60)
    # inner handle in its bowl
    bowl = wall(sx, lambda z, y: d(z, y) - .017); C.panel('dark', Polygon(H).buffer(.004), bowl, o, .002, .004, skirt=False, d=.6); P0, R = frame(S, .522, .732, o); T = np.array([[0, 0, 1.], R[1], R[2]]); T[0] = unit(R[0] * (1 if R[0][2] > 0 else -1)); T[1] = np.cross(T[2], T[0]); T[1] *= np.sign(T[1][1]); T[0] = np.cross(T[1], T[2])
    C.box('ring', P0 - R[2] * .0045 + T[0] * .000, (.062, .030, .009), .0042, T, 3, d=.8); C.box('hole', P0 - R[2] * .013, (.012, .040, .006), .001, T, lr=False); C.box('grey', P0 - R[2] * .012 + T[0] * -.052 + T[1] * .002, (.016, .010, .008), .002, T, lr=False)
    # dark lower part: arm rest with pull cup and switches, pocket below
    z = np.linspace(.764, -.243, 60); pk = sm(.70, .64, z) * sm(-.14, -.06, z) if False else (1 - sm(.62, .70, z)) * sm(-.16, -.05, z); L = ledge(sx); q = lambda y, dd: np.c_[sx * (W(y, z) - dd), y, z]; e, ed, bd = EY(z), ED(z), BY(z); f = lambda a, b, k: a * (1 - k) + b * k
    rows = [q(e + .0025, ed - .004), q(e, ed), q(e - .004, ed + .0025), q(e - .016, ed + .002), q(e - .05, ed - .008), q(f(e, .47, .75), f(ed, .078, .8)), q(np.full(60, .455), .074 + 0 * z), q(np.full(60, .425), .070 + 0 * z), q(np.full(60, .375), .068 + 0 * z), q(np.full(60, .374), .069 + .038 * pk), q(np.full(60, .409), .070 + .044 * pk), q(np.full(60, .4125), .071 + .046 * pk), q(np.full(60, .409), .072 + .049 * pk), q(np.full(60, .30), .074 + .049 * pk), q(np.full(60, .235), .074 + .036 * pk), q(np.full(60, .205), .066 + .010 * pk), q(np.full(60, .198), .030 + 0 * z)]
    rows = [row + np.c_[-sx * flare(z) * k, 0 * z, 0 * z] for row, k in zip(rows, [0] * 5 + [.5] + [1.] * 20)]
    C.sheet('dark', rows, lambda c: np.c_[c[:, 0] * 0 - sx, c[:, 0] * 0 + .15, c[:, 0] * 0], d=.6, angle=50); zl = np.linspace(.762, -.2395, 50); cup = poly([(.212, .010), (.336, .010), (.336, .046), (.212, .046)], .012); lp = Polygon(np.r_[np.c_[zl, 0 * zl - .002], np.c_[zl[::-1], 0 * zl + .0545]]).buffer(0); U = (0, 1, 0)
    C.panel('dark', lp.difference(cup), L, U, .0025, .012, .02, d=.6); deep = lambda a, b: L(a, b) - (0, .036, 0); C.panel('hole', cup.buffer(.002), deep, U, .001, .003, skirt=False, d=.5); r = np.array(cup.exterior.coords)[:-1]; C.sheet('dark', [L(r[:, 0], r[:, 1]) - (0, h, 0) for h in (.003, .012, .037)], lambda c: L(np.array([.274]), np.array([.028]))[0] - c, True, d=.6)
    if sx > 0: button(C, L, .430, .029, .030, .017, U, 'window')
    else:
        for a, b, w, h, ic in ((.415, .017, .026, .014, 'window'), (.415, .036, .026, .014, 'window'), (.462, .017, .026, .014, 'window'), (.462, .036, .026, .014, 'window'), (.498, .026, .016, .022, 'lock')): button(C, L, a, b, h, w, U, ic)
        P0, R = frame(L, .560, .026, U); C.lathe('key', [(-.001, .0125), (.003, .0125), (.0045, .0105), (.0115, .0098), (.0125, .0085), (.0125, .0004)], 28, P0, R, out='solid', lr=False); C.disc('key', P0 + R[2] * .0128, R, Point(0, 0).buffer(.008), ink=[icon('mirror', (0, 0), .0055, LITE)], d=3., lr=False); button(C, L, .600, .025, .015, .013, U, 'mirror')
    # black corner of the mirror
    M = poly([(.668, 1.034), (.712, .872), (.845, .852), (.893, .866), (.826, .990), (.752, 1.046)], .008); C.panel('dark', M, wall(sx, .046), o, .004, .020, .03, d=.6, ink=[groove([(.735, .885), (.860, .875)], .0016, .7)])


def rear_door(C, sx):
    o = (-sx, 0, 0); d = lambda z, y: .050 + .012 * sm(0, .18, belt(z) - y); S = wall(sx, d); zz = np.linspace(-.326, -1.015, 24); top = np.c_[zz, belt(zz)]; bd = np.array([(-1.015, .700), (-.96, .672), (-.90, .660), (-.80, .652), (-.70, .648), (-.60, .640), (-.50, .628), (-.40, .616), (-.326, .608)])
    H = Polygon(ell((-.470, .795), .054, .034, 40, 4.)); P = Polygon(np.r_[top, bd]).buffer(0).difference(H); seam = smooth_outline([(-.90, .662), (-.915, .720), (-.895, .775), (-.84, .800), (-.76, .805), (-.69, .790), (-.655, .740), (-.635, .645)], .01, {0, 7}); seam = seam[:np.argmin(np.hypot(*(seam - (-.635, .645)).T)) + 1]
    C.panel('beige', P, S, o, .006, .018, .035, d=.6, ink=[groove(seam, .0026, .42)]); C.panel('dark', H.buffer(.003), wall(sx, lambda z, y: d(z, y) - .016), o, .001, .003, skirt=False, d=.6); P0, R = frame(S, -.462, .794, o); s = 1 if R[0][2] > 0 else -1; T = np.array([R[0] * s, R[1] * s, R[2]]); C.box('ring', P0 - R[2] * .0045, (.060, .030, .009), .0042, T, 3, d=.8)
    C.sheet('black', [[S(np.array([q]), np.array([belt(q)]))[0] + np.array([sx * a, b, 0]) for q in zz] for a, b in ((.004, .000), (.012, .006), (.030, .010), (.044, .008), (.045, -.01))], lambda c: np.c_[c[:, 0] * 0 - sx * .5, c[:, 0] * 0 + 1, c[:, 0] * 0], d=.4, angle=60)
    z = np.linspace(-.322, -1.022, 30); yb = np.interp(-z, -bd[::-1, 0], bd[::-1, 1]); bulge = np.sin(np.pi * np.clip((-z - .36) / .52, 0, 1)) ** .6; q = lambda y, dd: np.c_[sx * (W(y, z) - dd), y, z]
    C.sheet('dark', [q(yb + .004, .052 + 0 * z), q(yb - .002, .060 + .006 * bulge), q(yb - .012, .066 + .034 * bulge), q(yb - .022, .068 + .040 * bulge), q(yb - .034, .067 + .038 * bulge), q(yb - .07, .064 + .022 * bulge), q(.50 + 0 * z, .064 + .006 * bulge), q(.36 + 0 * z, .064 + 0 * z), q(.24 + 0 * z, .062 + 0 * z), q(.198 + 0 * z, .030 + 0 * z)], (-sx, .15, 0), d=.6, angle=50); P0, R = frame(wall(sx, .072), -.585, .600, o); C.lathe('hole', [(.0, .024), (.004, .022), (.0045, .0004)], 24, P0, R, out=R[2], lr=False)


def pillars(C, s):
    """bare sheet metal of the front pillars and roof rails (the covers are taken out in the real car), centre pillars with belts, rear side trims, roof felt - cut from the outer skin"""
    c, n = s.centre(), s.fnormal(); q = s.copy(); up = np.isin(s.L, ('paint', 'doorf', 'bump')) & (c[:, 1] > .925) & (c[:, 2] < 1.12) & (n[:, 1] > -.5) & ~((c[:, 2] > .98) & (n[:, 1] > .85)); q.L[up] = 'in_all'
    q.cut(np.array([(-.05, -1.40), (.465, -1.40), (.500, -1.10), (.520, -.60), (.505, -.36), (.465, -.30), (.465, .28), (.430, .70), (-.05, .70)]), (0, 2), lambda c, n: (c[:, 1] > 1.2) & (n[:, 1] > .3), 'in_felt', ('in_all',)); q.cut(box(-.34, .9, 1.2, 1.6), (2, 1), lambda c, n: c[:, 0] > .2, 'in_metal', ('in_all',))
    for lab, cls, dp, dn in (('in_felt', 'roof', .022, .35), ('in_metal', 'bare', .024, .6), ('in_all', 'beige2', .026, .5)):
        v, t, _ = q.part(lab); m = shape.normal(v); w = v - m * dp
        for sg in (1, -1): C.add(cls, w * (sg, 1, 1), t[:, ::-1] if sg > 0 else t, None, 'keep', 50, dn)
    for lab in ('dseal', 'qseal', 'rseal', 'wseal'):
        v, t, _ = s.part(lab); m = shape.normal(v)
        for sg in (1, -1): C.add('black', (v - m * .0045) * (sg, 1, 1), t[:, ::-1] if sg > 0 else t, None, 'keep', 50, .25)
    R_ = wall(1, .0245)
    for sx in (1, -1):
        S = wall(sx, .0245); o = (-sx, -.2, 0)
        for poly_, lo in ((body.DOORW, .036), (body.QUART, .030)):                                                  # frames of the door windows
            g = Polygon(poly_).buffer(0); r = g.buffer(.013, quad_segs=6).difference(g.buffer(-lo, quad_segs=6)); r = r.intersection(Polygon([(z, belt(z) - .012) for z in np.linspace(-1.09, .80, 60)] + [(.80, 1.5), (-1.4, 1.5), (-1.4, 1.05)])); C.panel('black', r, wall(sx, .036), (-sx, 0, 0), .004, .016, .03, d=.35)
        if True: C.panel('black', body.BAR.buffer(.008).intersection(box(-1.2, .985, 0, 1.345)), wall(sx, .034), (-sx, 0, 0), .003, .014, .04, d=.35)
        rail = [(1.315, .219, 'c'), (1.309, .123, 'c'), (1.333, .060, 'h'), (1.300, .010, 'c'), (1.318, -.070, 'h'), (1.300, -.140, 'c'), (1.322, -.215, 'h'), (1.296, .275, 'h'), (1.268, .385, 'h'), (1.245, .455, 'c'), (1.228, .505, 'h'), (1.196, .580, 'c'), (1.163, .640, 'h'), (1.114, .714, 'c'), (1.085, .770, 'h'), (1.050, .815, 'h'), (1.005, .868, 'c'), (.965, .915, 'h')]
        for y, z, k in rail:                                                               # clips and holes of the taken-out covers
            z0 = z - (0 if sx > 0 else .018); y0 = y
            if not body.Polygon(body.DOORW).buffer(.016).contains(Point(z0, y0)):
                X = np.array([[float(W(y0, z0)), y0, z0]]); nn = shape.normal(X)[0]; P0 = (X[0] - nn * .0242) * (sx, 1, 1); q_ = -nn * (sx, 1, 1); a_ = unit(np.array([0, 0, 1.]) - q_[2] * q_); R = np.array([a_, np.cross(q_, a_), q_])          # lies on the sheet metal of the pillar
                if k == 'c': C.box('white', P0 + R[2] * .003, (.017, .028, .010), .002, R, lr=False); C.box('hole', P0 + R[2] * .0072, (.008, .014, .003), R=R, lr=False)
                else: C.lathe('bare', [(-.002, .0150), (.0012, .0140), (.0014, .0112), (-.001, .0104)], 20, P0, R, out=R[2], lr=False); C.lathe('hole', [(.0004, .0106), (.0006, .0003)], 20, P0, R, out=R[2], lr=False)
        # centre pillar with its belt
        P = Polygon([(-.330, .200), (-.236, .200), (-.236, .950), (-.246, 1.292), (-.316, 1.292), (-.330, .950)]).buffer(-.01).buffer(.01); C.panel('beige2', P, wall(sx, lambda z, y: .062 - .010 * sm(1.0, 1.28, y)), (-sx, 0, 0), .010, .045, .03, d=.5, ink=[groove([(-.34, .955), (-.22, .955)], .0026, .4)]); w = wall(sx, .070)
        q0 = np.array([(.330, .080), (.60, .074), (.90, .073), (1.10, .070), (1.215, .068)]); z = np.full(5, -.281); mid = np.c_[sx * (W(q0[:, 0], z) - q0[:, 1]), q0[:, 0], z]; C.sheet('belt2', [mid + (0, 0, a) for a in (-.0235, .0235)], (-sx, 0, 0), d=.5); C.box('black', mid[-1] + (-sx * .004, .010, 0), (.022, .040, .066), .006, d=.6); C.box('black', mid[0] + (0, -.02, 0), (.030, .050, .062), .006, d=.6); C.box('dark', mid[2] + (-sx * .005, -.02, 0), (.010, .050, .052), .003, d=.8, lr=False); C.box('steel', mid[2] + (-sx * .007, -.070, 0), (.0025, .050, .046), .001, lr=False)
        # side of the body behind the rear doors, dark filling between door and dashboard, sill
        z = np.linspace(-1.018, -1.545, 14); C.sheet('beige2', [np.c_[sx * (W(y + 0 * z, z) - dd), y + 0 * z, z] for y, dd in ((1.075, .024), (1.04, .040), (.99, .052), (.94, .060), (.80, .066), (.66, .070), (.655, .085))], (-sx, 0, 0), d=.4); C.sheet('dark', [np.c_[sx * (W(y + 0 * z, z) - dd), y + 0 * z, z] for y, dd in ((.66, .075), (.60, .085), (.45, .090), (.33, .10), (.20, .11))], (-sx, 0, 0), d=.4)
        z = np.array([.70, .80, .92, 1.02]); yt = np.minimum(.93, shape.top(np.full(4, .60), z) - .035); C.sheet('hole', [np.c_[sx * (W(.19 + (yt - .19) * f, z) - .026), .19 + (yt - .19) * f, z] for f in np.linspace(0, 1, 7)], (-sx, 0, 0), d=.25); z = np.linspace(.76, -1.0, 24); C.sheet('metal', [np.c_[sx * (W(.2 + 0 * z, z) - a), b + 0 * z, z] for a, b in ((.020, .235), (.055, .238), (.075, .230), (.082, .180))], (-sx, 1, 0), d=.4); C.sheet('black', [np.c_[sx * (W(.2 + 0 * z, z) - a), b + 0 * z, z] for a, b in ((.030, .236), (.031, .246), (.038, .249), (.044, .244), (.045, .236))], (-sx, 1, 0), d=.25, angle=60)


def ceiling(C):
    """sun visors, clips, lamp, foot of the mirror, sticker"""
    y0 = lambda x, z: above(x, z) - .036 - .010 * sm(.36, .46, z)
    for sx in (1, -1):
        P = poly([(sx * .105, .335), (sx * .120, .432), (sx * .30, .446), (sx * .455, .430), (sx * .474, .366), (sx * .462, .318), (sx * .30, .312)], .016); S = lambda x, z: np.c_[x, y0(x, z), z]; C.panel('visor', P, S, (0, -1, 0), .008, .016, .03, d=.6, ink=[('seam', [(sx * .135, .340), (sx * .145, .418), (sx * .30, .430), (sx * .440, .416), (sx * .455, .366), (sx * .445, .330), (sx * .30, .325), (sx * .135, .340)])])
        P0, R = frame(S, sx * .118, .342, (0, -1, 0)); C.box('black', P0 + R[2] * .004, (.030, .014, .014), .003, R, lr=False); P0, R = frame(S, sx * .468, .338, (0, -1, 0)); C.box('visor', P0 - R[2] * .004, (.040, .030, .020), .005, R, d=.6, lr=False)
    S = lambda x, z: np.c_[x, y0(x, z) - .0004, z]; C.panel('white', poly([(.165, .336), (.245, .336), (.245, .392), (.165, .392)], .003), S, (0, -1, 0), .0003, .001, .03, d=1.2, skirt=False, lr=False, ink=[('poly', [(.165, .378), (.245, .378), (.245, .392), (.165, .392)], (226, 186, 40)), icon('noseat', (.186, .358), .013, (70, 70, 72)), ('line', [(.205, .368), (.238, .368)], .0022, (150, 150, 148)), ('line', [(.205, .361), (.238, .361)], .0022, (150, 150, 148)), ('line', [(.205, .354), (.232, .354)], .0022, (150, 150, 148)), ('line', [(.205, .347), (.238, .347)], .0022, (150, 150, 148))])
    c = np.array([0, float(above(0., .262)[0]) - .040, .262]); R = np.array([(-1, 0, 0), (0, .12, .993), (0, -.993, .12)]); C.box('roof', c, (.160, .100, .030), .008, R, 3, d=.6); C.box('lens', c + R[2] * .0155, (.092, .052, .004), .0018, R, lr=False); C.box('grey', c + R[2] * .0155 + R[0] * .060, (.014, .022, .006), .002, R, lr=False)
    for sx in (1, -1):
        z = np.array([-.42, -.40, -.33, -.24, -.17, -.15]); y = above(np.full(6, .43), z) - np.array([.024, .045, .066, .066, .045, .024]); C.tube('roof', np.c_[sx * np.full(6, .435), y, z], .0105, 10, d=.6)


# ---------------------------------------------------------------- floor, console, pedals
def low(C):
    U = (0, 1, 0); xs = np.r_[-.665, -.40, np.linspace(-.15, .15, 9), .40, .665]; z = np.r_[np.linspace(.98, .72, 7), np.linspace(.62, -.62, 9), np.linspace(-.70, -1.56, 10)]; fl = lambda q: np.interp(q, [-1.56, -1.05, -.90, -.70, -.60, .72, .80, .90, .98], [.40, .40, .33, .24, .195, .190, .225, .345, .47]); tun = lambda x, q: .095 * (1 - sm(.075, .135, abs(x))) * np.interp(q, [-.9, -.7, .8, .98], [.3, 1, 1, .6])
    C.sheet('carpet', [np.c_[xs, fl(q) + tun(xs, q), 0 * xs + q] for q in z], U, d=.35); X = np.linspace(-.645, .645, 60)[None] * 0
    for x0, x1, cls in ((.150, .640, 'sheet'), (-.640, -.150, 'carpet')):                                                      # bare sheet with beads on the passenger's side, mat for the driver
        gx, gz = np.linspace(x0, x1, 50), np.linspace(.30, .905, 46); G, Q = np.meshgrid(gx, gz); bead = sum(np.exp(-((G - a) / .017) ** 4) for a in np.linspace(x0 + .07, x1 - .07, 5)) * sm(.31, .35, Q) * (1 - sm(.68, .72, Q)) + sum(np.exp(-((Q - a) / .012) ** 4) for a in (.775, .835)) * sm(x0 + .03, x0 + .06, G) * (1 - sm(x1 - .06, x1 - .03, G)); Y = fl(Q) + .006 + (.0085 * bead if cls == 'sheet' else 0); C.sheet(cls, np.stack([G, Y, Q], -1), U, d=.6, angle=60)
    C.sheet('hole', [[(e * min(.67, float(W(y, q)) - .03), y, q) for e in (-1, 0, 1)] for y, q in ((.46, .97), (.60, 1.0), (.84, 1.03), (.880, 1.05))], (0, 0, -1), d=.2); C.tube('red', [(.315, .462, .80), (.315, .458, .90)], .0135, 14, d=.5, lr=False); C.tube('black', [(.315, .462, .79), (.315, .460, .82)], .0150, 14, d=.5, lr=False)          # emergency torch under the glove box
    # buckles of the standard belts
    for x, zc, tl in ((.088, -.015, -.10), (-.089, .019, .10)): R = RZ(tl) @ RX(np.radians(20)); C.box('dark', (x, .432, zc), (.030, .070, .048), .006, R, 3, d=.8); C.box('red', np.array([x, .432, zc]) + np.array([0, .0355, 0]) @ R, (.018, .004, .036), .0015, R, lr=False); C.tube('dark', [(x, .405, zc), (x * .86, .27, zc - .05)], .011, 8, lr=False)
    # pedals
    for x, w, h, y, z0, tl in ((-.215, .058, .052, .372, .795, 30), (-.330, .062, .054, .378, .790, 30), (-.465, .046, .090, .380, .800, 26)):
        R = RX(np.radians(-tl)); c = np.array([x, y, z0]); C.box('black', c, (w, h, .012), .004, R, 3, d=1.)
        for k in np.linspace(-h / 2 + .008, h / 2 - .008, 5 if h < .08 else 8): C.box('black', c + np.array([0, k, -.0068]) @ R, (w - .010, .0036, .0028), .001, R, d=.7, lr=False)
        C.tube('sheet', [c + (0, .0, .008), c + (0, .07, .035), c + (0, .16, .055), c + (0, .26, .06)], .0075, 8, d=.5, lr=False)
    C.box('black', (-.590, .285, .775), (.075, .150, .014), .005, RX(np.radians(-32)), d=.6)


def console(C):
    """console, hand brake, boot and gear lever (old frame)"""
    U = (0, 1, 0)
    # console: dark grey, its middle stands 9 mm towards the driver; outline, holders and opening thrown from three in-car videos onto its top
    ax = -.009; O = np.array([(.0840, .6945), (.0915, .680), (.0935, .660), (.0925, .632), (.0840, .609), (.0690, .590), (.0565, .567), (.0500, .538), (.0450, .483), (.0405, .425), (.0370, .386), (.0270, .3625)]); O = smooth_outline(np.r_[O, O[::-1] * (-1, 1) + (2 * ax, 0)], .012, {0, 23}); rise = lambda q: .065 * (np.asarray(q) - .612 + np.hypot(np.asarray(q) - .612, .012)); top = lambda x, q: np.c_[x, .3540 - .0040 * sm(.40, .60, q) - .10 * (np.asarray(x) - ax) ** 2 + rise(q), q]
    rec = np.array([(.0330, .561), (.0440, .535), (.0405, .483), (.0350, .425), (.0290, .392), (.0150, .3735)]); rec = smooth_outline(np.r_[rec, rec[::-1] * (-1, 1) + (2 * ax, 0)], .012, set()); bt = poly([(-.0530, .412), (.0305, .412), (.0305, .5465), (-.0530, .5465)], .017); cups = [(.0387, .6465), (-.0567, .6465)]; P = Polygon(O).difference(Polygon(rec))
    for c in cups: P = P.difference(Point(c).buffer(.0428, quad_segs=14))
    low_ = lambda x, q: top(x, q) - np.array([0, 1., 0]) * (.0065 * (1 - .75 * sm(.405, .372, np.asarray(q))))[:, None]; C.panel('cons', P, top, U, .004, .012, .02, d=.8, sk=.8); q = O[:-1] if np.allclose(O[0], O[-1]) else O; t = unit(np.roll(q, -1, 0) - np.roll(q, 1, 0)); m = np.c_[t[:, 1], -t[:, 0]]; m = m * np.sign(((q - q.mean(0)) * m).sum()); h = top(q[:, 0], q[:, 1]); k = sm(.68, .64, q[:, 1]); C.sheet('cons', [h + np.c_[m[:, 0] * w * k, 0 * k - v, m[:, 1] * w * k] for v, w in ((.0045, -.0004), (.030, .0045), (.060, .0085), (.130, .0110))], lambda c, a=q.mean(0): (c - (a[0], 0, a[1])) * (1, 0, 1), True, d=.6); C.panel('cons', Polygon(rec).buffer(.0030).difference(bt), low_, U, .003, .020, .015, d=.9, sk=.8)
    for c in cups: P0 = top(np.array([c[0]]), np.array([c[1]]))[0]; R = np.array([(-1., 0, 0), (0, .124, .992), (0, .992, -.124)]); C.lathe('cons', [(-.062, .0004), (-.062, .031), (-.058, .0355), (-.004, .0412), (.0006, .0436)], 36, P0, R, out=lambda k, p=P0: p + (0, .02, 0) - k, d=.6, angle=35)
    g = poly([(.690, .225), (.690, .365), (.684, .43), (.678, .50), (.684, .60), (.79, .62), (.79, .225)], .008)
    for f, xo in ((1, lambda y: .1045 - .055 * (y - .35)), (-1, lambda y: .1085 - .075 * (y - .35))):          # cheeks from the console up behind the centre shield, narrower towards the front; between them a dark tray with a small grey box
        C.panel('cons', g, lambda a, b, f=f, xo=xo: np.c_[f * xo(np.asarray(b)), b, a], (f, 0, 0), .003, .004, .03, d=.6); C.panel('cons', g, lambda a, b, f=f, xo=xo: np.c_[f * (xo(np.asarray(b)) - .006 - .17 * (np.asarray(a) - .678)), b, a], (-f, 0, 0), .003, .004, .03, d=.6)
    C.sheet('hole', [[(x, y, q) for x in (-.100, 0, .097)] for y, q in ((.356, .690), (.306, .694), (.292, .74), (.300, .788), (.58, .792))], (0, .5, -1), d=.4); C.box('grey', (-.002, .343, .782), (.042, .068, .016), .002, d=.8, lr=False); C.box('black', (.006, .290, .347), (.050, .114, .020), .003, d=.6, lr=False)
    # hand brake on the bare tunnel (the rear console is taken out)
    C.box('black', (-.030, .287, .055), (.052, .140, .150), .012, d=.6)
    C.tube('dark', [(-.0355, .4225, .322), (-.0355, .4225, .310), (-.035, .421, .285), (-.032, .418, .21), (-.028, .412, .165), (-.028, .409, .150)], [.0125, .0142, .0150, .0148, .0138, .0120], 16, d=1.); C.tube('black', [(-.0355, .4225, .333), (-.0355, .4225, .318)], .0072, 14, lr=False); C.box('dark', (-.026, .372, .050), (.020, .030, .215), .006, RX(np.radians(-18)), d=.8)
    # leather boot of the gear lever: its foot stays in the frame, its neck follows the lever (own group: the game bends it between two joints)
    q = np.array(bt.buffer(.0015).exterior.coords)[:-1]; q = np.array([LineString(np.r_[q, q[:1]]).interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, 72, endpoint=False)]); c0 = np.array([PIVOT0[0], PIVOT0[2]]); an = np.arctan2(q[:, 1] - c0[1], q[:, 0] - c0[0]); d = lever_axis(0, 0); neck = PIVOT0 + d * (LEVER0 - .0815); foot = np.array([(ax * 0 - .0112), .3445, .4790]); rows = []
    for f, r in ((-.06, 1.), (0., .995), (.045, .970), (.10, .915), (.17, .845), (.25, .760), (.34, .660), (.44, .555), (.55, .450), (.67, .345), (.80, .255), (.92, .195), (1., .180)):
        m = foot + (neck - foot) * f; w = 1 + .045 * np.sin(an * 7 + f * 9) * sm(.0, .25, f) * (1 - sm(.75, 1., f)) + .030 * np.sin(f * 34 + .6 * np.sin(an * 2)) * sm(.05, .2, f) * (1 - sm(.6, .95, f)); b = sm(.05, .60, f); e = np.c_[np.cos(an), np.sin(an)] * .047 * r; g = (q - (foot[0], foot[2])) * r; h = (g * (1 - b) + e * b) * w[:, None]; t = d[2] * sm(.1, 1., f); rows.append(np.c_[m[0] + h[:, 0], m[1] - h[:, 1] * t, m[2] + h[:, 1]])
    C.sheet('boot', rows, lambda c: c - np.c_[np.interp(c[:, 1], [foot[1], neck[1]], [foot[0], neck[0]]), c[:, 1] * .7 + .10, np.interp(c[:, 1], [foot[1], neck[1]], [foot[2], neck[2]])], True, d=1., angle=70, g='boot'); lever(C)


def lever_axis(u, v):
    """direction of the gear lever: u = 1 front, -1 back; v = 1 row of 1-2, 0 row of 3-4, -1 row of 5-R (angles measured in the in-car videos)"""
    return unit(np.array([np.tan(SHIFT[2] + SHIFT[3] * v), 1., np.tan(SHIFT[0] + SHIFT[1] * u)]))


def lever_turn(u, v):
    """turn (column form) of the lever from its resting place (u = v = 0) to the place of a gear"""
    a, b = lever_axis(0, 0), lever_axis(u, v); w = np.cross(a, b); K_ = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); return np.eye(3) + K_ + K_ @ K_ / (1 + a @ b)


def boot_weight(v):
    """how far the points of the boot go with the lever: 0 at its foot, 1 at its neck"""
    y0, y1 = cab([[0, .3445, 0], PIVOT0 + lever_axis(0, 0) * (LEVER0 - .0815)])[:, 1]; return np.clip((v[:, 1] - y0) / (y1 - y0), 0, 1) ** 1.15


def lever(C):
    """rod and knob of the gear lever: own group, it moves when the gear is changed. The knob is a plain turned aluminium cylinder with a flat, satin top and a polished edge"""
    d = lever_axis(0, 0); t = PIVOT0 + d * LEVER0; e = unit(np.cross((1., 0, 0), d)); R = np.array([np.cross(e, d), e, d]); R[0] = np.cross(R[1], R[2]); k = dict(g='lever', out='solid'); r = .0138
    C.tube('steel', [t - d * .100, t - d * .070], .0055, 12, g='lever'); C.lathe('boot', [(-.0930, .0070), (-.0925, .0086), (-.0835, .0082), (-.0805, .0074)], 24, t, R, **k); C.lathe('steel', [(-.0905, .0088), (-.0905, .0093), (-.0888, .0093), (-.0888, .0088)], 24, t, R, lr=False, **k)
    C.lathe('knob', [(-.0800, .0080), (-.0800, .0108), (-.0790, .0117), (-.0680, .0117), (-.0672, .0122), (-.0660, r), (-.0018, r)], 48, t, R, g='lever', out=lambda c: c - (t - d * .040), angle=35, d=1.3); C.lathe('silver', [(-.0018, r), (0., r - .0016), (0., r - .0024)], 48, t, R, g='lever', out=lambda c: c - (t - d * .02), angle=50, d=1.5); C.disc('knob', t, R, ell((0, 0), r - .0024, r - .0024, 48), d=1.5, g='lever', ink=[('ring', (0, 0), r - .0026, .0005, .75)])


# ---------------------------------------------------------------- seats
def recline(c, a): a = np.radians(a); return lambda v: np.asarray(c) + v @ np.array([(1, 0, 0), (0, np.cos(a), -np.sin(a)), (0, np.sin(a), np.cos(a))])


def standard_seat(C, x):
    """standard front seat: ribbed cloth, side seams, head rest on two posts, dark base"""
    w, hy = .47, .150
    def cush(v):
        p = v + (x - .010, .423, .0955); u = v[:, 0] / .265; t = np.clip(v[:, 1] / (hy / 2), 0, 1); z = p[:, 2]; p[:, 1] += t * (.016 * np.exp(-((abs(u) - .80) / .16) ** 2) - .010 * np.exp(-(u / .45) ** 4) - .060 * sm(.30, -.16, z) * 0 - .030 * (.358 - z) / .5 - .034 * sm(.27, .373, z) ** 2); p[:, 0] = x - .010 + v[:, 0] * (1 - .03 * sm(.20, .37, z)); return p
    X = lambda q: -(q); sea = lambda *p: ('seam', list(p)); s1 = .155 - .315 + x; s2 = .457 - .315 + x
    C.pillow('cloth', (.530, hy, .525), .040, cush, (13, 3, 14), 4, d=.55, ink=[('top', [sea((s1, .30), (s1, -.15)), sea((s2, .30), (s2, -.15)), sea((s1, .0), (s2, .0))])]); C.box('dark', (x, .305, .085), (w - .03, .110, .44), .02, d=.5); B = recline((x, .455, -.175), 21); H, D = .60, .135
    def back(v):
        q = v + (0, H / 2, 0); h = q[:, 1] / H; u = v[:, 0] / (w / 2); f = np.clip(v[:, 2] / (D / 2), 0, 1); q[:, 0] = v[:, 0] * (1 - .05 * sm(0, .5, h) - .12 * sm(.55, 1.02, h)); q[:, 2] += f * (.020 * np.exp(-((abs(u) - .80) / .17) ** 2) * (1 - sm(.70, .95, h)) + .012 * np.exp(-((h - .28) / .18) ** 2)) - .012 * sm(.7, 1., h); return B(q)
    C.pillow('cloth', (w, H, D), .050, back, (12, 16, 3), 4, d=.55); hr = lambda v: B(v * np.c_[1 - .10 * sm(-.05, .10, v[:, 1]), np.ones(len(v)), np.ones(len(v))] + (0, H + .125, .006)); C.pillow('cloth', (.262, .165, .092), .040, hr, (8, 5, 3), 4, d=.55)
    for a in (-.052, .052): C.tube('steel', B(np.array([(a, H - .02, 0), (a, H + .07, .003)])), .0062, 10, d=.5, lr=False)
    for a in (-1, 1): C.tube('steel', [(x + a * .17, .205, .31), (x + a * .17, .205, -.15)], .012, 6, d=.4, lr=False)
    C.box('dark', (x + .232, .325, -.03), (.022, .040, .20), .006, RX(np.radians(-6)), d=.6)


UP = EYES[1] - 1.105                                                                         # the seat was measured for eyes at 1.105 m; it goes up and down with the driver
SEATH = np.array([EYES[0], .243 + UP, .070])                                                        # lowest point of the bucket seat under the driver figure (driver.py)
# middle line of the bucket seat from the front edge over the back to the head: forward, up, half width, height of the wings, thickness of the wings
BUCKET = np.array([(0.374, 0.082, 0.205, 0.05, 0.03), (0.362, 0.102, 0.208, 0.08, 0.036), (0.3, 0.096, 0.203, 0.125, 0.04), (0.205, 0.07, 0.195, 0.155, 0.042), (0.1, 0.034, 0.188, 0.172, 0.042), (0.02, 0.004, 0.184, 0.18, 0.042), (-0.045, 0.01, 0.182, 0.178, 0.042), (-0.085, 0.058, 0.18, 0.17, 0.042), (-0.106, 0.13, 0.178, 0.158, 0.042), (-0.124, 0.23, 0.18, 0.145, 0.042), (-0.152, 0.353, 0.188, 0.13, 0.042), (-0.194, 0.464, 0.2, 0.118, 0.042), (-0.222, 0.554, 0.212, 0.108, 0.042), (-0.243, 0.626, 0.2, 0.085, 0.038), (-0.254, 0.676, 0.165, 0.06, 0.034), (-0.263, 0.727, 0.138, 0.052, 0.032), (-0.27, 0.788, 0.13, 0.054, 0.032), (-0.274, 0.849, 0.122, 0.048, 0.03), (-0.276, 0.89, 0.105, 0.03, 0.026), (-0.276, 0.908, 0.085, 0.01, 0.02)])
SLOT = .655                                                                                    # height of the belt slots over the lowest point


def bucket(C):
    """full bucket seat: black fabric, high side wings, slots for the belts, glossy shell, side brackets"""
    H = SEATH; K_ = BUCKET; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K_[:, :2], axis=0), axis=1))]
    t = np.linspace(0, s[-1], 64); z, y, w, h, tk = [Pchip(s, K_[:, i])(t) for i in range(5)]; js = int(np.argmin(abs(y - SLOT) + (z > 0))); d = np.gradient(np.c_[z, y], t, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.c_[d[:, 1], -d[:, 0]]; n = n * np.sign(n @ np.array([.3, .7]))[:, None]; n[n[:, 1] < -.2] *= -1
    def row(i, L): return [H + np.array([a, y[i] + n[i, 1] * b, z[i] + n[i, 0] * b]) for a, b in L]
    half = lambda i: [(w[i] + tk[i] + .004, h[i] - .010), (w[i] + tk[i] - .002, h[i] + .002), (w[i] + tk[i] * .55, h[i] + .006), (w[i] + tk[i] * .22, h[i] - .001), (w[i] + tk[i] * .02, h[i] * .84), (w[i] - .006, h[i] * .55), (w[i] - .018, h[i] * .25), (w[i] - .042, h[i] * .07), (w[i] * .62, .004), (w[i] * .30, .0)]
    ins = [row(i, half(i) + [(0., 0.)] + [(-a, b) for a, b in half(i)[::-1]]) for i in range(64)]; out = lambda i: [(w[i] + tk[i] + .004, h[i] - .010), (w[i] + tk[i] + .005, h[i] - .022), (w[i] + tk[i] - .006, h[i] * .45), (w[i] + tk[i] * .3, -.004), (w[i] * .72, -.022), (w[i] * .3, -.026)]; shell_ = [row(i, out(i) + [(0., -.026)] + [(-a, b) for a, b in out(i)[::-1]]) for i in range(64)]
    ax = lambda c: np.c_[np.full(len(c), H[0]), np.interp(c[:, 1], [H[1], H[1] + .2, H[1] + .9], [H[1] + .30, H[1] + .42, H[1] + .92]), np.interp(c[:, 1], [H[1], H[1] + .2, H[1] + .9], [H[2] + .22, H[2] + .20, H[2] + .10])] - c
    cs = lambda u, v: [('seam', [(u[k], v[0]), (u[k], v[-1])]) for k in (6, 14)] + [('seam', [(u[7], v[k]), (u[13], v[k])]) for k in (12, 22, 30, 37)] + [('poly', [(m - .042, v[js] - .014), (m + .042, v[js] - .014), (m + .036, v[js] + .016), (m - .036, v[js] + .016)], (5, 5, 6)) for m in (u[10] - .088, u[10] + .088)] + [('stitch', [(u[k] + e, v[0]), (u[k] + e, v[-1])], (120, 24, 28)) for k, e in ((6, -.006), (14, .006))]
    C.sheet('bucket', ins, ax, d=.6, angle=70, ink=cs); C.sheet('shell', shell_, lambda c: -ax(c), d=.35, angle=70); m = len(ins[0])
    for a, b in ((ins[0], shell_[0]), (ins[-1], shell_[-1])): r = [np.array(a), np.array([np.array(b)[np.argmin(abs(np.array(b)[:, 0] - p[0]) + abs(np.array(b)[:, 1] - p[1]) * .3)] for p in a])]; C.sheet('shell', r, (0, 0, 1) if a is ins[0] else (0, 1, -.2), d=.3, lr=False)
    for sx in (1, -1):
        f = -.034 - UP; P = poly([(.22, f), (.30, f), (.30, .040), (.24, .080), (.00, .070), (-.07, .050), (-.07, f), (.00, f), (.03, -.006), (.19, -.006)], .012)
        for e in (1, -1): C.panel('sheet', P, lambda a, b, e=e, sx=sx: np.c_[np.full(np.shape(a), H[0] + sx * .236 + e * .002), H[1] + b, H[2] + np.asarray(a)], (e, 0, 0), .001, .002, .05, d=.35, lr=False)
        C.tube('steel', [(H[0] + sx * .236, .206, H[2] + .32), (H[0] + sx * .236, .206, H[2] - .12)], .013, 6, d=.35, lr=False)
    return H


def rear_bench(C):
    w = 1.16
    def cush(v): p = v + (0, .430, -.800); u = v[:, 0] / (w / 2); t = np.clip(v[:, 1] / .07, 0, 1); p[:, 1] += t * (-.030 * (-.58 - p[:, 2]) / .44 - .02 * sm(-.63, -.56, p[:, 2]) ** 2 - .008 * np.exp(-((abs(u) - .5) / .24) ** 4)); return p
    C.pillow('cloth', (w, .14, .46), .045, cush, (24, 3, 10), 4, d=.4); B = recline((0, .47, -1.055), 24)
    def back(v): q = v + (0, .275, 0); h = q[:, 1] / .55; u = v[:, 0] / (w / 2); q[:, 0] = v[:, 0] * (1 - .06 * sm(.4, 1., h)); q[:, 1] += -.018 * abs(u) ** 6 * sm(.5, 1, h); q[:, 2] += np.clip(v[:, 2] / .06, 0, 1) * (.010 * np.exp(-((h - .35) / .22) ** 2) - .012 * np.exp(-((abs(u) - .5) / .24) ** 4) * (1 - sm(.7, .95, h))); return B(q)
    C.pillow('cloth', (w, .55, .125), .045, back, (24, 12, 3), 4, d=.4); C.box('dark', (0, .325, -.80), (1.12, .09, .40), .02, d=.3)
    for x in (-.20, .20): C.box('black', (x, .515, -.975), (.050, .022, .070), .005, RX(np.radians(-15)), d=.6, lr=False)
    for sx in (1, -1): p = np.array([(sx * .585, 1.02, -1.30), (sx * .55, .965, -1.245), (sx * .40, .80, -1.118), (sx * .30, .60, -1.025), (sx * .235, .525, -.985)]); e = unit(np.array([.75, .66 * sx, 0])); C.sheet('belt2', [p - e * .0235 + (0, .004, .012), p + e * .0235 + (0, .004, .012)], (0, .4, 1), d=.4)
    C.sheet('carpet', [[(x, y, z) for x in np.linspace(-.60, .60, 7)] for y, z in ((.985, -1.33), (.50, -1.24), (.47, -1.30), (.47, -1.56), (.62, -1.60), (.93, -1.60))], (0, .4, 0), d=.25, both=False)


# ---------------------------------------------------------------- mirror, wheel, dials
def mirror_frame():
    """axes of the inside mirror (rows: right, up, towards the driver), measured in the video still: turned 17.4 deg to the driver, 6.8 deg down. The driver sees the rear window in its middle (within 2 deg)"""
    a, b = np.radians((17.4, 6.8)); n = np.array([-np.sin(a) * np.cos(b), -np.sin(b), -np.cos(a) * np.cos(b)]); r = unit(np.cross((0, 1., 0), n)); return np.array([r, np.cross(n, r), n])


MIRW, MIRH = .1083, .0315          # half width and half height of the inside mirror, measured in the same still
CABLE = [(0.0880, 1.2360, 0.5420), (0.0983, 1.2503, 0.5320), (0.1255, 1.2435, 0.5160), (0.1565, 1.2419, 0.5010), (0.1954, 1.2469, 0.4850), (0.2263, 1.2537, 0.4720), (0.2577, 1.2640, 0.4600), (0.2724, 1.2706, 0.4510)]          # power cable of the front recorder, hanging from the roof edge (left) to the recorder, from the video still


def mirror(C):
    """inside mirror on its stem and the cable of the front recorder (all black; places from the video still, old frame)"""
    R = mirror_frame(); g = Polygon(rounded([(-MIRW + .0012, -MIRH + .0012), (MIRW - .0012, -MIRH + .0012), (MIRW - .0012, MIRH - .0012), (-MIRW + .0012, MIRH - .0012)], .0175))
    def f(b, h): q = np.array(LineString(g.buffer(b, quad_segs=8).exterior.coords).segmentize(.004).coords); return IM + q @ R[:2] + R[2] * (h * np.where(h < -.005, 1 - .5 * (q[:, :1] / MIRW) ** 2, 1))          # the back is flatter at the ends
    L = [np.array([LineString(q).interpolate(a, normalized=True).coords[0] for a in np.linspace(0, 1, 90, endpoint=False)]) for q in (f(-.0040, .0002), f(-.0033, .0018), f(-.0010, .0020), f(.0012, -.0010), f(.0010, -.0090), f(-.007, -.0180), f(-.022, -.0208))]; C.sheet('black', L, lambda c: c - (IM - R[2] * .009), True, angle=50, d=1.); r = L[-1]; C.add('black', np.r_[r, [r.mean(0)]], [(i, (i + 1) % 90, 90) for i in range(90)], None, -R[2], d=.6)
    # foot at the roof edge and stem: ellipses along a bent line (middle, half width across the car, half depth, tilt of the ellipse in degrees)
    E = [((-.0115, 1.3215, .4000), .0330, .0300, 22), ((-.0115, 1.3020, .4020), .0330, .0300, 22), ((-.0160, 1.2905, .4080), .0335, .0290, 4), ((-.0190, 1.2800, .4210), .0285, .0230, -32), ((-.0148, 1.2713, .4470), .0193, .0150, -66), ((-.0133, 1.2660, .4740), .0137, .0110, -72), ((-.0124, 1.2565, .4980), .0096, .0092, -56), ((-.0120, 1.2400, .5130), .0090, .0088, -50)]; P = np.array([e[0] for e in E]); w = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    C.sheet('black', [np.array(p) + np.outer(np.cos(w) * a, (1, 0, 0)) + np.outer(np.sin(w) * b, (0, -np.sin(np.radians(q)), np.cos(np.radians(q)))) for p, a, b, q in E], lambda c: c - P[np.linalg.norm(c[:, None] - P, axis=2).argmin(1)], True, angle=60, d=.8)
    C.box('black', (-.0555, 1.2945, .394), (.006, .012, .042), .002, RX(np.radians(22)), d=.8, lr=False); C.box('black', (-.0358, 1.2655, .460), (.028, .027, .020), .005, RX(np.radians(25)), d=.8, lr=False)
    C.tube('black', smooth_line([(.0885, 1.2535, .5160), (.0775, 1.2600, .5100), (.0640, 1.2632, .5050), (.0530, 1.2635, .5010), (.0350, 1.2620, .4950)], 24), .0016, 6, d=.4, lr=False); C.box('black', (.0530, 1.2632, .5010), (.0050, .0062, .0050), .001, d=.4, lr=False); C.tube('black', smooth_line([(.0240, 1.2555, .5040), (.0100, 1.2585, .5010), (-.0040, 1.2620, .4900)], 8), .0012, 6, d=.4, lr=False)
    C.tube('black', smooth_line(CABLE, 48), .0012, 6, d=.4, lr=False)


LENS = np.array([.0500, 1.2350, .5060])          # front recorder: place of its lens, solved on 29 Dec 2026 from monitor, rev counter, end of the pad and rear edge of the bonnet in its own picture


def recorder(C):
    """front recorder on its arm behind the mirror, looking 14.4 deg down and 4.4 deg to the right"""
    q = RY(np.radians(-4.4)) @ RX(np.radians(14.4)); F = np.array([-q[:, 0], q[:, 1], q[:, 2]]); c = LENS - F[2] * .0300
    C.tube('black', [(.0124, 1.3190, .3545), (.0124, 1.3005, .3559), (.0181, 1.2806, .3740), (.0217, 1.2701, .4072), (.0281, 1.2654, .4319), (.0330, 1.2610, .4530), (.0420, 1.2520, .4700)], [.0162, .0162, .0151, .0143, .0103, .0092, .0087], 14, d=.8); C.box('black', (.0350, 1.2590, .4560), (.024, .012, .019), .004, d=.8, lr=False)
    C.box('black', c, (.066, .034, .028), .006, F, 3, d=.8); C.lathe('black', [(.000, .0125), (.0100, .0120), (.0115, .0105), (.0112, .0080)], 28, c + F[2] * .0135, F, out=lambda x: x - c, d=.8, lr=False); C.lathe('gloss', [(.0110, .0082), (.0122, .0050), (.0126, .0003)], 24, c + F[2] * .0135, F, out=F[2], lr=False)
    C.tube('black', smooth_line([(.0845, 1.2400, .4850), (.0900, 1.2440, .4790), (.0893, 1.2500, .4720), (.0841, 1.2563, .4642)], 16), .0015, 6, d=.4, lr=False)          # its cable: loop over the end of the mirror (goes on in mirror())


def smooth_line(k, n):
    """n places on a smooth line through the places k"""
    k = np.array(k, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))]; return Pchip(s, k)(np.linspace(0, s[-1], n))


def mirror_mesh():
    R = mirror_frame(); w, h = MIRW - .0040, MIRH - .0040; q = np.concatenate(tri_poly(Polygon(rounded([(-w, -h), (w, -h), (w, h), (-w, h)], .0150)))); V = cab(IM + q @ R[:2] + R[2] * .0004); return V, np.repeat(R[2][None], len(V), 0), np.c_[.5 + q[:, 0] / (2 * w), .5 - q[:, 1] / (2 * h)], facing(V, np.arange(len(V)).reshape(-1, 3), R[2])


def wheel(C):
    """classic sport wheel of 360 mm: black leather, three flat black spokes with a long hole, black horn button without a mark. Made in the frame of the wheel (x left, y up, z along the column away from the driver), stored at its place"""
    M = steer_matrix(); w = lambda v: np.asarray(v, float) @ M + STEER; a = np.linspace(0, 2 * np.pi, 121); th = np.linspace(0, 2 * np.pi, 23) - np.pi / 2; g = 1. + .05 * np.clip(1 - ((abs(abs((a + np.pi) % (2 * np.pi) - np.pi) - np.pi / 2)) / .30) ** 2, 0, None)
    # section starts and ends at the seam on the inner side
    th = np.linspace(np.pi, 3 * np.pi, 23); V = [[((SR + .0140 * k * np.cos(p)) * np.sin(q), (SR + .0140 * k * np.cos(p)) * np.cos(q), .0150 * k * np.sin(p)) for q, k in zip(a, g)] for p in th]; ctr = lambda c: (lambda l: c - ((lambda r: r / np.linalg.norm(r, axis=1, keepdims=True) * SR)(l * (1, 1, 0)) @ M + STEER))((c - STEER) @ M.T)
    C.sheet('rim', [w(r) for r in V], ctr, g='wheel', angle=80, d=1.05, ink=lambda u, v: [('seam', [(0, .0004), (u[-1], .0004)]), ('seam', [(0, v[-1] - .0004), (u[-1], v[-1] - .0004)])] + [('stitch', [(0, x), (u[-1], x)], (128, 128, 130)) for x in (.0036, v[-1] - .0036)] + [groove([(q * u[-1], 0), (q * u[-1], v[-1])], .0012, .45) for q in (.125, .375, .625, .875)])
    z = lambda r: np.interp(r, [.040, .060, .150, .166], [.036, .036, .002, .000]); S = lambda x, y: w(np.c_[x, y, z(np.hypot(x, y))]); n = -M[2]; P = Point(0, 0).buffer(.0500, quad_segs=24)
    for q in (np.pi / 2, -np.pi / 2, np.pi):
        d, e = np.array([np.sin(q), np.cos(q)]), np.array([np.cos(q), -np.sin(q)]); r = np.linspace(.030, SR - .004, 40); hw = np.interp(r, [.040, .058, .085, .125, .150, .166], [.0330, .0245, .0175, .0165, .0190, .0265]); ed = np.r_[r[:, None] * d + hw[:, None] * e, r[::-1, None] * d - hw[::-1, None] * e]; P = P.union(Polygon(ed)); 
    for q in (np.pi / 2, -np.pi / 2, np.pi): d = np.array([np.sin(q), np.cos(q)]); P = P.difference(LineString([d * .080, d * .136]).buffer(.0066, quad_segs=8))
    P = P.buffer(-.004, quad_segs=6).buffer(.004, quad_segs=6); C.panel('pad2', P, S, n, .0008, .0034, .012, g='wheel', d=.8); C.panel('pad2', P, lambda x, y: S(x, y) + M[2] * .0034, -n, .0005, .001, .02, g='wheel', d=.4, skirt=False)
    F = np.array([-M[0], M[1], -M[2]]); p0 = w((0, 0, .036)); up = lambda c: c - (p0 - F[2] * .02); C.lathe('pad2', [(.0004, .0365), (.0040, .0360), (.0052, .0345), (.0052, .0325)], 56, p0, F, out=F[2], g='wheel', angle=35); C.lathe('gloss', [(.0030, .0322), (.0068, .0300), (.0112, .0250), (.0142, .0180), (.0154, .0090), (.0156, .0003)], 56, p0, F, out=F[2], g='wheel', angle=40); C.lathe('pad2', [(-.0040, .0500), (-.0150, .0480), (-.055, .040), (-.062, .036)], 40, p0, F, out=up, g='wheel', angle=40, d=.5)
    for i in range(6): q = np.pi / 6 + i * np.pi / 3; C.lathe('silver', [(.0002, .0036), (.0024, .0034), (.0030, .0024), (.0030, .0003)], 16, p0 + F[0] * .0435 * np.sin(q) + F[1] * .0435 * np.cos(q), F, out=F[2], g='wheel', lr=False); C.lathe('hole', [(.0031, .0014), (.00312, .0002)], 6, p0 + F[0] * .0435 * np.sin(q) + F[1] * .0435 * np.cos(q), F, out=F[2], g='wheel', lr=False)


def steer_matrix():
    """rows = axes of the steering wheel node: x left, y up, z forward and down"""
    c, s = np.cos(TILT), np.sin(TILT); return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


# face of the speedometer, metres from the middle of the plate, x to the driver's right: needle axis, white oval, small oval with the display
HUB, BIG, SMALL = (-.018, .0), ((-.018, .0067), (.0745, .0386)), ((.0645, .0150), (.0277, .0172))


def needle(L, w, tail=.012):
    """pointer along +y in the plane z = 0 looking to +z"""
    v, t = loft([[(-w, -tail, 0), (0, -tail, .0016), (w, -tail, 0)], [(-w * .9, 0, 0), (0, 0, .0022), (w * .9, 0, 0)], [(-w * .25, L, 0), (0, L, .0008), (w * .25, L, 0)]]); c, tc = lathe([(0, .0060), (.0030, .0056), (.0036, .0004)], 18, 'z'); return (v, facing(v, t, (0, 0, 1))), (c, tc)


def needle_speed():
    """pointer of the speedometer: orange, straight, no tail; cap: grey ring with a lighter middle and a bar along the pointer (uv: upper half of the picture = ring, lower half = middle)"""
    v, t = loft([[(-.0007, .0060, 0), (0, .0060, .0007), (.0007, .0060, 0)], [(-.00045, .0454, 0), (0, .0454, .0005), (.00045, .0454, 0)]]); L = [(lathe([(-.0010, .0066), (.0030, .0066), (.0036, .0061), (.0036, .0034)], 36, 'z'), .25), (lathe([(.0032, .0037), (.0042, .0036), (.0045, .0032), (.0045, .0003)], 28, 'z'), .75)]
    b = np.array([(x, y, z) for z in (.0030, .0043) for x, y in ((-.0013, -.0076), (.0013, -.0076), (.0011, .0066), (-.0011, .0066))]); q = [(4, 5, 6), (4, 6, 7)] + [f for i in range(4) for f in ((i, (i + 1) % 4, 4 + (i + 1) % 4), (i, 4 + (i + 1) % 4, 4 + i))]; L.append(((b, np.array(q)), .75)); return (v, facing(v, t, (0, 0, 1))), L


def needle60():
    """pointer of the added rev counter: red, from the edge of the wide black cap to 23.8 mm, no tail"""
    v, t = loft([[(-.00105, .0045, 0), (0, .0045, .0007), (.00105, .0045, 0)], [(-.00025, .0238, 0), (0, .0238, .0003), (.00025, .0238, 0)]]); c, tc = lathe([(-.0015, .0054), (.0018, .0054), (.0024, .0050), (.0026, .0043), (.0026, .0004)], 40, 'z'); return (v, facing(v, t, (0, 0, 1))), (c, tc)


def dials():
    """picture plates: speedometer (with plate to both sides) and rev counter; frames for the needles: rows right, up, towards the driver"""
    def fr(tilt, yaw=0.): R = RY(yaw) @ RX(tilt); return np.array([R @ (-1, 0, 0), R @ (0, 1, 0), R @ (0, 0, -1)])
    out = {}; F = fr(DT); parts = []; ov = lambda c, a, b, n=72: ell(c, a, b, n)
    def plane(P, h): q = np.concatenate(tri_poly(Polygon(P))); V = DIAL + (q[:, :1] * F[0] + q[:, 1:] * F[1]) * DS + F[2] * h; parts.append((V, np.repeat(F[2][None], len(V), 0), np.c_[.5 + q[:, 0] / .30, .5 - (q[:, 1] - .005) / .15], facing(V, np.arange(len(V)).reshape(-1, 3), F[2])))
    plane(rounded([(-.140, -.058), (.146, -.058), (.146, .066), (-.140, .066)], .010), 0.); plane(ov(BIG[0], *BIG[1]), .0030); plane(ov(SMALL[0], *SMALL[1], 48), .0070)
    for c, ab, h in ((BIG[0], BIG[1], .0030), (SMALL[0], SMALL[1], .0070)):                 # raised rims round both ovals
        R = [np.c_[ov(c, ab[0] + d, ab[1] + d, 72), np.full(72, z)] for d, z in ((-.0012, h), (.0000, h + .0036), (.0014, h + .0036), (.0032, -.0002))]; v, t = loft([DIAL + (r[:, :1] * F[0] + r[:, 1:2] * F[1]) * DS + r[:, 2:] * F[2] for r in R], True); a = body.fnorm(v, facing(v, t, F[2])); parts.append((a[0], a[1], np.tile([[.02, .06]], (len(a[0]), 1)), a[2]))
    o = 0; L = [[], [], [], []]
    for v, n, u, t in parts: L[0].append(v); L[1].append(n); L[2].append(u); L[3].append(np.asarray(t) + o); o += len(v)
    out['speed'] = tuple(np.concatenate(q) for q in L); out['speed_frame'] = (DIAL + (F[0] * HUB[0] + F[1] * HUB[1]) * DS + F[2] * .0030, F)
    F = TR; q = np.concatenate(tri_poly(Polygon(ell((0, 0), .0276, .0276, 64)))); c = TACHO; V = c + q[:, :1] * F[0] + q[:, 1:] * F[1]; out['tacho'] = (V, np.repeat(F[2][None], len(V), 0), np.c_[.5 + q[:, 0] / .0560, .5 - q[:, 1] / .0560], facing(V, np.arange(len(V)).reshape(-1, 3), F[2]))
    for nm, xs in (('shift_g', (0.,)), ('shift_r', (-.0072, .0072))):                       # three oval shift lamps a little in front of the dial
        q = np.concatenate([np.concatenate(tri_poly(Polygon(ell((x, .0121), .0021, .00125, 20)))) for x in xs]); V = c + F[2] * .0003 + q[:, :1] * F[0] + q[:, 1:] * F[1]; x = np.array(xs)[abs(q[:, :1] - np.array(xs)).argmin(1)]; out[nm] = (V, np.repeat(F[2][None], len(V), 0), np.c_[.5 + (q[:, 0] - x) / .0044, .5 - (q[:, 1] - .0121) / .0027], facing(V, np.arange(len(V)).reshape(-1, 3), F[2]))
    O = mon_face(); q = np.concatenate(tri_poly(Polygon(O))); V = mon(q[:, 0], q[:, 1], mon_z(q[:, 1])); n = unit(np.cross(MA[0], MA[1] * 21 + MA[2] * 2.4)); n = n if n @ MA[2] < 0 else -n; out['tpms'] = (V, np.repeat(n[None], len(V), 0), np.c_[.5 + q[:, 0] / 90, (25.75 - q[:, 1]) / 45], facing(V, np.arange(len(V)).reshape(-1, 3), n))          # its picture: 90 x 22.5 mm = upper half of tpms.dds
    out['tacho_frame'] = (c, F); return out


def build(s):
    """all parts of the cabin at their places in the car"""
    C = Cab(fixed=[k for k, c in COL.items() if c[1] == 'cloth']); dash(C); stack(C); meter(C); console(C); mirror(C)
    for p in C.P: p['v'] = cab(p['v'])                                                      # so far everything stands in the old frame
    tacho(C); tpms(C); column(C); recorder(C)
    for sx in (1, -1): front_door(C, sx); rear_door(C, sx)
    pillars(C, s); ceiling(C); low(C); standard_seat(C, .315); bucket(C); rear_bench(C); wheel(C); return C


if __name__ == '__main__':
    import time; t0 = time.time(); s = body.surface(); C = build(s); n = {}
    for p in C.P: n[p['c']] = n.get(p['c'], 0) + len(p['t'])
    print(n, sum(n.values()), len(C.P), 'parts', round(time.time() - t0, 1), 's'); print('scale', pack(C.P), list(dials()))
