"""body.py : outside of the car. Cuts the smooth surface of shape.py along measured outlines and adds lamps, grille, mirrors, wipers ...
parts(): dict name -> list of (V, N, UV, T); every part is given for the whole car. Paint uses one picture (atlas) shared by both sides."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from shapely.geometry import Polygon, box, LineString, Point
import shape, textures
from meshkit import *

S, W = 560., 2048.
OBL = np.radians(40); MF = np.array([[np.cos(OBL), 0, -np.sin(OBL)], [0, 1, 0]]); MR = np.array([[np.cos(OBL), 0, np.sin(OBL)], [0, 1, 0]])      # slanted views of head and tail lamp
CH = dict(side=((0, 0, 1), lambda p: (4 + (p[..., 2] + 1.72) * S, 4 + (1.47 - p[..., 1]) * S)), top=((0, 1, 0), lambda p: (4 + (p[..., 2] + 1.72) * S, 780 + p[..., 0] * S)),
          front=((0, 0, 1), lambda p: (8 + p[..., 0] * S, 1205 + (.95 - p[..., 1]) * S)), rear=((0, 0, -1), lambda p: (440 + p[..., 0] * S, 1205 + (1.47 - p[..., 1]) * S)))
ell = lambda c, a, b, n=36, p=2.: np.c_[c[0] + a * np.sign(np.cos(t := np.linspace(0, 2 * np.pi, n, endpoint=False))) * abs(np.cos(t)) ** (2 / p), c[1] + b * np.sign(np.sin(t)) * abs(np.sin(t)) ** (2 / p)]
turn2 = lambda P, c, deg: (np.asarray(P) - c) @ np.array([[np.cos(k := np.radians(deg)), np.sin(k)], [-np.sin(k), np.cos(k)]]) + c
# measured outlines (m) of the 5-door car, read from photos thrown onto the surface (tools/photo_s.py) -----------------------
HEAD = smooth_outline([(-.772, .566), (-.756, .598), (-.7353, .6533), (-.720, .678), (-.700, .701), (-.667, .729), (-.6267, .7525), (-.580, .7715), (-.533, .7865), (-.480, .7990), (-.4267, .8065), (-.404, .8065), (-.390, .8005), (-.386, .790), (-.3885, .766), (-.3975, .735), (-.4115, .700), (-.4345, .660), (-.467, .618), (-.509, .589), (-.545, .5765), (-.587, .5667), (-.633, .5650), (-.667, .5680), (-.700, .5705), (-.735, .5685)], corner={0})
TAILL = smooth_outline([(-.521, 1.317), (-.495, 1.315), (-.471, 1.309), (-.453, 1.288), (-.445, 1.222), (-.443, 1.111), (-.446, 1.022), (-.449, .994), (-.436, .967), (-.419, .939), (-.409, .911), (-.406, .880), (-.412, .845), (-.430, .795), (-.452, .745), (-.469, .718), (-.488, .698), (-.5156, .683), (-.554, .675), (-.613, .672), (-.609, .711), (-.602, .7556), (-.5956, .811), (-.599, .850), (-.608, .878), (-.613, .9056), (-.610, .933), (-.591, .961), (-.580, .978), (-.5656, 1.0556), (-.549, 1.144), (-.532, 1.244)], corner={0, 19})
TRED, TWHITE = ((-.552, .911), .061), ((-.549, .780), .0435)                       # round lamps in the tail lamp
WS = smooth_outline([(0, .8965), (.35, .8955), (.47, .8945), (.602, .8925), (.580, .992), (.566, 1.093), (.548, 1.190), (.527, 1.255), (.503, 1.285), (.470, 1.298), (.34, 1.305), (.20, 1.309), (0, 1.311), (-.05, 1.311), (-.05, .8965)], corner={0, 3, 12, 13, 14})
FOOT = [(-.05, 1.121), (0, 1.121), (.10, 1.119), (.20, 1.113), (.30, 1.101), (.40, 1.084), (.50, 1.060), (.55, 1.046), (.601, 1.031)]                                 # foot of the windscreen seen from above (x, z); in front of it the black cowl panel up to the rear edge of the bonnet (shape.EDGE)
GAPM = [(-.298, 1.385), (-.283, 1.34), (-.268, 1.27), (-.262, 1.19), (-.255, 1.06), (-.248, .93), (-.243, .86), (-.234, .78), (-.224, .674), (-.217, .55), (-.2165, .47), (-.221, .42), (-.232, .36), (-.246, .281), (-.256, .222)]      # joint between the doors
GAPF = [(.785, .2075), (.8045, .216), (.823, .2425), (.845, .3175), (.8655, .4425), (.8725, .5675), (.870, .70), (.8685, .7863), (.860, .86), (.8375, .955), (.812, 1.0136)]                          # front end of the front door
TOPF = [(.812, 1.0136), (.773, 1.065), (.684, 1.122), (.612, 1.165), (.487, 1.228), (.344, 1.281), (.166, 1.335), (-.013, 1.371), (-.191, 1.385), (-.298, 1.385)]; TOPR = [(-.298, 1.385), (-.46, 1.383), (-.62, 1.380), (-.906, 1.364), (-1.10, 1.343), (-1.163, 1.330)]
GAPR = [(-1.163, 1.330), (-1.190, 1.305), (-1.206, 1.25), (-1.215, 1.16), (-1.2175, 1.05), (-1.2205, .905), (-1.163, .808), (-1.11, .715), (-1.055, .611), (-.98, .492), (-.918, .38), (-.882, .299), (-.855, .243), (-.835, .223), (-.805, .216)]      # rear end of the rear door
BOTR = [(-.805, .216), (-.50, .2145), (-.256, .213)]; BOTF = [(-.256, .213), (.30, .210), (.785, .2075)]
DOORW = smooth_outline([(.998, .815), (.982, .838), (.940, .880), (.900, .914), (.860, .948), (.820, .988), (.764, 1.036), (.685, 1.087), (.523, 1.171), (.344, 1.249), (.166, 1.306), (0, 1.338), (-.110, 1.3495), (-.220, 1.350), (-.171, .940), (.186, .903), (.543, .862), (.811, .8225), (.93, .810), (.985, .805)], corner={13, 14})
QUART = smooth_outline([(-.326, 1.350), (-.52, 1.352), (-.727, 1.345), (-.975, 1.325), (-1.10, 1.305), (-1.150, 1.288), (-1.167, 1.262), (-1.160, 1.235), (-1.138, 1.185), (-1.102, 1.100), (-1.066, 1.045), (-1.022, 1.006), (-.960, .989), (-.727, .973), (-.549, .958), (-.312, .938)], corner={0, 15})
DGLASS = Polygon(DOORW).buffer(-.015).intersection(Polygon([(-1, .5), (.690, .5), (.690, .845), (.772, 1.045), (.772, 2), (-1, 2)])); BAR = LineString([(-.900, 1.36), (-.876, .90)]).buffer(.0105); QGLASS = Polygon(QUART).buffer(-.015).difference(BAR)
RWIN = np.array([(-.05, 1.343), (0, 1.343), (.15, 1.342), (.30, 1.338), (.42, 1.332), (.485, 1.326), (.503, 1.318), (.512, 1.305), (.527, 1.244), (.542, 1.144), (.550, 1.0556), (.555, .982), (.552, .964), (.540, .957), (.25, .9555), (0, .955), (-.05, .955)])
ARCHF = smooth_outline([(1.553, .10), (1.553, .20), (1.548, .28), (1.533, .36), (1.505, .422), (1.455, .485), (1.385, .532), (1.32, .549), (1.25, .554), (1.17, .546), (1.085, .513), (1.01, .448), (.955, .375), (.918, .285), (.895, .20), (.885, .10)], corner={0, 1, 14, 15})
ARCHR = smooth_outline([(-.910, .10), (-.912, .19), (-.918, .250), (-.944, .320), (-.976, .400), (-1.035, .480), (-1.115, .531), (-1.180, .5455), (-1.242, .5495), (-1.360, .5235), (-1.450, .455), (-1.503, .385), (-1.540, .320), (-1.562, .262), (-1.572, .20), (-1.574, .10)], corner={0, 1, 14, 15})
GFACE = smooth_outline([(-.05, .657), (0, .657), (.20, .657), (.3600, .655), (.3500, .632), (.3375, .602), (.3245, .564), (.3010, .534), (.2600, .511), (.2020, .4935), (.12, .4835), (0, .4795), (-.05, .4795)], corner={0, 1, 3, 11, 12})
GRILLE = smooth_outline([(-.05, .572), (0, .572), (.09, .572), (.20, .578), (.313, .588), (.306, .570), (.284, .548), (.249, .529), (.197, .513), (.13, .503), (.06, .4975), (0, .496), (-.05, .496)], corner={0, 1, 4, 11, 12})
OPENG = rounded([(-.05, .357), (.345, .357), (.3575, .354), (.355, .318), (.347, .28), (.335, .255), (.313, .232), (.275, .2165), (.15, .211), (0, .2085), (-.05, .2085)], .008)
FOG = rounded([(.4875, .371), (.6125, .370), (.609, .342), (.598, .294), (.579, .267), (.551, .2525), (.4655, .2445)], .007)
HANDLE = rounded([(-.05, .7345), (.0705, .7345), (.0705, .657), (-.05, .657)], .013); STOP = rounded([(-.05, 1.3815), (.145, 1.3795), (.145, 1.3515), (-.05, 1.3535)], .008)
CUT = smooth_outline([(-.05, .449), (0, .449), (.22, .4485), (.345, .4455), (.395, .432), (.433, .388), (.4655, .307), (.487, .225), (.491, .19), (.491, .0), (-.05, .0)], corner={0, 1, 8, 9, 10})
SIGNAL = turn2(ell((.980, .7055), .0515, .0150, p=2.3), (.980, .7055), -8); HX, HY = -.0855, .797
_dh = smooth_outline([(-.0805, 0), (.0805, 0), (.0745, -.0245), (.056, -.038), (.026, -.043), (-.020, -.043), (-.050, -.038), (-.0715, -.0245)], corner={0, 1}); DHAND = _dh + (HX, HY); DHAND2 = _dh + (HX - .975, HY + .091); FLAPL = [(-.0815, .0), (-.081, .026), (-.071, .041), (-.045, .046), (.0, .0485), (.045, .044), (.071, .036), (.0815, .022), (.0815, .0)]
FLAP = [(HX + a, HY + b) for a, b in FLAPL]; FLAP2 = [(a - .975, b + .091) for a, b in FLAP]
GATE = [(0, .508), (.30, .5095), (.48, .513), (.527, .522), (.553, .548), (.563, .585), (.5655, .62), (.567, .668)]; BUMPL = [(-1.505, .742), (-1.476, .665), (-1.443, .59), (-1.39, .518)]
DOORF = Polygon(GAPM + BOTF[1:] + GAPF[1:] + TOPF[1:]).buffer(0)
# shut lines: view, points (z,y) or (x,y) or (x,z), width in mm
LINES = [('side', GAPM, 4.4), ('side', BOTR + BOTF[1:], 4.0), ('side', GAPF, 4.4), ('side', TOPF, 3.4), ('side', TOPR, 3.4), ('side', GAPR, 4.4), ('side', [(1.540, .611), (1.4325, .503)], 2.6), ('side', BUMPL, 2.8), ('side', FLAP, 1.7), ('side', FLAP2, 1.7),
         ('front', [(0, .6605), (.20, .6605), (.340, .659)], 9.), ('front', [(.330, .659), (.352, .6555), (.402, .658)], 3.2), ('top', [(.597, 1.352), (.5985, 1.30), (.600, 1.26), (.600, 1.232), (.598, 1.214), (.592, 1.200), (.582, 1.187), (.570, 1.178)], 3.4), ('rear', GATE, 5.0), ('top', [(0, -1.386), (.30, -1.384), (.490, -1.376)], 4.0), ('rear', [(.490, 1.374), (.503, 1.348), (.514, 1.320)], 4.0)]
DITCH = [(.490, .426), (.4735, .385), (.4725, .310), (.472, .113), (.470, -.097), (.467, -.30), (.466, -.44), (.477, -.731), (.494, -1.019), (.503, -1.22), (.501, -1.350)]
VISOR = (([(.792, 1.018), (.764, 1.0375), (.685, 1.089), (.523, 1.173), (.344, 1.251), (.166, 1.308), (0, 1.340), (-.11, 1.351), (-.240, 1.352)], [(.792, 1.006), (.735, 1.018), (.684, 1.038), (.487, 1.115), (.273, 1.192), (.0764, 1.246), (-.066, 1.276), (-.170, 1.288), (-.266, 1.292)]),
         ([(-.290, 1.354), (-.513, 1.358), (-.727, 1.352), (-.995, 1.331), (-1.150, 1.306), (-1.177, 1.298)], [(-.284, 1.290), (-.50, 1.287), (-.70, 1.280), (-.90, 1.273), (-1.08, 1.268), (-1.177, 1.264)]))
FLOORY = ([-1.72, -1.55, -1.45, 1.40, 1.55, 1.7], [.205, .195, .130, .130, .140, .150])


def onto(P): return shape.onto(P)


def wider(P, d): return np.array(Polygon(P).buffer(d, quad_segs=5).exterior.coords)[:-1]


def side3(p, x0=.95): p = np.asarray(p, float); return shape.cast(np.c_[np.full(len(p), x0), p[:, 1], p[:, 0]], np.c_[np.full(len(p), .15), p[:, 1], p[:, 0]])
def front3(p): p = np.asarray(p, float); return shape.cast(np.c_[np.abs(p[:, 0]), p[:, 1], np.full(len(p), 2.3)], np.c_[np.abs(p[:, 0]), p[:, 1], np.full(len(p), .9)]) * np.c_[np.where(p[:, 0] < 0, -1., 1.), np.ones(len(p)), np.ones(len(p))]
def rear3(p): p = np.asarray(p, float); return shape.cast(np.c_[np.abs(p[:, 0]), p[:, 1], np.full(len(p), -2.3)], np.c_[np.abs(p[:, 0]), p[:, 1], np.full(len(p), -.9)]) * np.c_[np.where(p[:, 0] < 0, -1., 1.), np.ones(len(p)), np.ones(len(p))]


def surface(step=.026):
    s = Surf(*shape.raw_mesh(step)); al = lambda C, N: np.ones(len(C), bool); rect = lambda x0, y0, x1, y1: np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float); pa = ('paint', 'low')
    dens = lambda p, d=.02: np.array(Polygon(p).segmentize(d).exterior.coords)[:-1]; side = lambda C, N: (N[:, 0] > .25) & (C[:, 1] > .75)
    z = np.linspace(.95, -1.0, 70); cr = np.c_[z, shape.CREASE(z)]; s.cut(np.r_[cr, [(-1.0, .02), (.95, .02)]], (2, 1), lambda C, N: (N[:, 0] > .5) & (C[:, 0] > .4), 'low', onto=onto); z = np.linspace(-1.50, -.47, 50); z2 = np.linspace(-.47, -.95, 20); s.cut(np.r_[np.c_[z, shape.SWAGE(z)], np.c_[z2, shape.CREASE(z2) + .0002], [(-1.50, .485)]], (2, 1), lambda C, N: (N[:, 0] > .5) & (C[:, 0] > .4), 'low', pa, onto)
    for a in (ARCHF, ARCHR):
        s.cut(a, (2, 1), lambda C, N: (N[:, 0] > .02) & (C[:, 0] > .45) & (N[:, 1] > -.75), 'arch', pa, onto); z0, z1 = (a[a[:, 1] < .12, 0].min(), a[a[:, 1] < .12, 0].max()); s.cut(rect(.44, z0, .9, z1), (0, 2), lambda C, N: N[:, 1] < -.3, 'arch', pa, onto)
    z = np.linspace(-1.9, 1.9, 153)
    for d, lab in ((.026, 'low'), (.013, 'low'), (.005, 'under')): s.cut(np.r_[np.c_[z, shape.low(z) + d], [(1.9, -.2), (-1.9, -.2)]], (2, 1), lambda C, N: C[:, 1] < .26, lab, pa, onto)        # rows of points along the rounding, clean lower edge
    # rows of points along the steps of the front bumper (shape.bumper), else they look ragged
    fr = lambda C, N: (C[:, 2] > 1.3) & (N[:, 2] > .2) & (C[:, 1] < .75); y = np.linspace(.385, .715, 12); xl = np.interp(y, [.40, .655], [.312, .385])
    for d in (.016, .006, -.004, -.014): s.cut(np.r_[np.c_[xl + d, y], [(-.05, .715), (-.05, .385)]], (0, 1), fr, 'low', pa, onto)
    for q in (.262, .243, .225, .207): s.cut(rect(-.05, .05, .70, q), (0, 1), fr, 'low', pa, onto)
    for q in (.355, .375, .395, .415): s.cut(rect(q, .05, .70, .515), (0, 1), fr, 'low', pa, onto)
    for q in (.475, .495): s.cut(rect(.355, .05, .70, q), (0, 1), fr, 'low', pa, onto)
    s.L[(np.isin(s.L, pa)) & (s.fnormal()[:, 1] < -.80) & (s.centre()[:, 1] < .24)] = 'under'
    e = np.array([(x, float(shape.EDGE(x))) for x in np.r_[-.05, np.linspace(0, .54, 28), np.linspace(.55, .615, 14)]]); PAN = Polygon(np.r_[FOOT, e[::-1]]).buffer(0); top_ = lambda C, N: (N[:, 1] > .3) & (C[:, 1] > .80) & (C[:, 2] > .99)
    s.cut(PAN, (0, 2), top_, 'panel', ('paint',), onto)                          # only a hole in the paint and the lining below: cowl_panel makes the visible skin
    s.cut(WS, (0, 1), lambda C, N: (C[:, 2] > .30) & (C[:, 1] > .85) & ((N[:, 2] > .25) | ((C[:, 2] > .98) & (N[:, 1] > .8))), 'cowl', onto=onto)
    g = Polygon(WS).union(box(-.2, .8965, .02, 1.311)).buffer(-.022).intersection(box(-.05, .929, 1, 2)); s.cut(np.array(Polygon(WS).buffer(-.004).intersection(box(-.05, .905, 1, 2)).exterior.coords)[:-1], (0, 1), lambda C, N: C[:, 1] > .89, 'wseal', ('cowl',), onto); s.cut(g, (0, 1), al, 'ws', ('wseal',), onto)
    s.cut(DOORW, (2, 1), side, 'dseal', pa, onto); s.cut(DGLASS, (2, 1), al, 'dglass', ('dseal',), onto); s.cut(QUART, (2, 1), side, 'qseal', pa, onto); s.cut(QGLASS, (2, 1), al, 'qglass', ('qseal',), onto)
    r = lambda C, N: (C[:, 2] < -1.3) & (N[:, 2] < -.3); s.cut(dens(RWIN), (0, 1), lambda C, N: (N[:, 2] < -.1) & (C[:, 1] > .85), 'rseal', pa, onto); s.cut(Polygon(dens(RWIN)).union(box(-.2, .955, .02, 1.343)).buffer(-.030), (0, 1), lambda C, N: N[:, 2] < 0, 'rglass', ('rseal',), onto); s.cut(dens(STOP), (0, 1), lambda C, N: (N[:, 2] < -.15) & (C[:, 1] > 1.3), 'stop', pa, onto)
    s.cut(HEAD, MF, lambda C, N: (C[:, 2] > 1.15) & (N @ np.array([np.sin(OBL), 0, np.cos(OBL)]) > -.05) & (C[:, 0] > .2), 'head', pa, onto); s.cut(TAILL, MR, lambda C, N: (C[:, 2] < -1.2) & (N @ np.array([np.sin(OBL), 0, -np.cos(OBL)]) > -.05) & (C[:, 0] > .3), 'tail', pa, onto)
    for (c, q), lab in ((TRED, 'tail_r'), (TWHITE, 'tail_c')): s.cut(ell(c, q, q, 48), MR, lambda C, N: C[:, 0] > .3, lab, ('tail',), onto)      # red lamp and clear lamp
    f = lambda C, N: (C[:, 2] > 1.3) & (N[:, 2] > .3)
    s.cut(GFACE, (0, 1), f, 'gface', pa, onto); s.cut(GRILLE, (0, 1), f, 'grille', ('gface',), onto); s.cut(dens(wider(OPENG, .010)), (0, 1), f, 'open', pa, onto); s.cut(dens(wider(FOG, .007)), (0, 1), f, 'fog', pa, onto); s.cut(dens(HANDLE), (0, 1), r, 'hand', pa, onto); s.cut(dens(CUT), (0, 1), lambda C, N: (C[:, 2] < -1.3) & (N[:, 2] < -.05), 'cut', pa, onto)
    sd = lambda C, N: N[:, 0] > .5; s.cut(SIGNAL, (2, 1), sd, 'sig', pa, onto); s.cut(DHAND, (2, 1), sd, 'dh', pa, onto); s.cut(DHAND2, (2, 1), sd, 'dh2', pa, onto)
    # parts that may have another colour: front door, rear bumper
    s.cut(DOORF, (2, 1), lambda C, N: (N[:, 0] > .15) & (C[:, 0] > .3), 'doorf', pa, onto); s.cut(dens(Polygon(GATE + [(.567, 1.45), (-.05, 1.45), (-.05, .508)])), (0, 1), lambda C, N: (C[:, 2] < -1.3) & (N[:, 2] < -.2), 'gate', pa, onto); s.cut(dens(BUMPL + [(-1.30, .518), (-1.30, .02), (-1.9, .02), (-1.9, .742)]), (2, 1), lambda C, N: C[:, 2] < -1.2, 'bump', pa, onto)
    s.L[np.isin(s.L, ('low', 'gate'))] = 'paint'; s.drop('arch', 'cut'); return s


def chart_uv(V, T, N):
    """paint picture coordinates; vertices are doubled where the view changes"""
    n = N[T].mean(1); c = np.argmax(np.c_[abs(n[:, 0]), n[:, 1], n[:, 2] * .98, -n[:, 2] * .98], 1); Vo, No, Uo, To, o = [], [], [], [], 0
    for k, q in enumerate(('side', 'top', 'front', 'rear')):
        t = T[c == k]
        if not len(t): continue
        u, inv = np.unique(t, return_inverse=True); a, b = CH[q][1](V[u] * 1.); Vo.append(V[u]); No.append(N[u]); Uo.append(np.c_[a, b] / W); To.append(inv.reshape(-1, 3) + o); o += len(u)
    return np.concatenate(Vo), np.concatenate(No), np.concatenate(Uo), np.concatenate(To)


def fnorm(V, T):
    """flat triangles with their own normals"""
    a = V[T]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12); return a.reshape(-1, 3), np.repeat(n, 3, 0), np.arange(len(a) * 3).reshape(-1, 3)


def flat_uv(V, N, s=4.):
    """simple picture coordinates by the main direction, s repeats per metre"""
    k = np.argmax(abs(N), 1); return np.where((k == 0)[:, None], V[:, [2, 1]], np.where((k == 1)[:, None], V[:, [0, 2]], V[:, [0, 1]])) * (s, -s)


class Out(dict):
    def add(o, name, V, N=None, UV=None, T=None, both=True, angle=None):
        V = np.asarray(V, float)
        if N is None:
            if angle: from kn5car import smooth_normals; V, N, T, UV = smooth_uv(V, T, angle, UV)
            else: UV = None if UV is None else np.asarray(UV)[np.asarray(T).ravel()]; V, N, T = fnorm(V, np.asarray(T))
        UV = flat_uv(V, N) if UV is None else UV; o.setdefault(name, []).append((V, N, UV, np.asarray(T)))
        if both: o[name].append((V * (-1, 1, 1), N * (-1, 1, 1), UV, np.asarray(T)[:, ::-1]))


def smooth_uv(V, T, angle, UV=None):
    from kn5car import smooth_normals
    T = np.asarray(T); r = smooth_normals(V, T, angle); V2, N2, T2 = r[:3]
    if UV is None: return V2, N2, T2, None
    UV = np.asarray(UV); u = np.zeros((len(V2), 2)); u[T2.ravel()] = UV[T.ravel()]; return V2, N2, T2, u


def inset(o, s, labels, name, depth, wall, direction=None, wname=None, uv=None, start=0.):
    """moves a part of the surface inwards and closes the step; depth: number or function(points, normals); start: where the step begins"""
    V, T, idx = s.part(*labels); N = shape.normal(V); d = depth(V, N) if callable(depth) else np.full(len(V), depth); D = -N if direction is None else np.broadcast_to(np.asarray(direction, float), N.shape); V2 = V + D * d[:, None]; V = V + D * start; bd = s.border(*labels); m = {a: i for i, a in enumerate(idx)}
    if name: o.add(name, V2, N, None if uv is None else uv(V, N), T)
    w, t = [], []
    for a, b in bd:
        a, b = m[a], m[b]
        if max(V[a, 0], V[b, 0]) < 1e-5: continue
        k = len(w); w += [V[a], V[b], V2[b], V2[a]]; t += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    if len(t) and wall: o.add(wname or name, np.array(w), None, None, np.array(t)[:, ::-1])
    return V2


def build(step=.026):
    s = surface(step); o = Out(); V, T, _ = s.part('paint', 'doorf', 'bump'); o.half = chart_uv(V, T, shape.normal(V))
    for lab, name in (('paint', 'paint'), ('bump', 'paint_bump')): V, T, _ = s.part(lab); o.add(name, *chart_uv(V, T, shape.normal(V)))
    V, T, _ = s.part('doorf'); V, N, U, T = chart_uv(V, T, shape.normal(V)); o.add('paint', V, N, U, T, both=False); o['paint_door'] = [(V * (-1, 1, 1), N * (-1, 1, 1), U, T[:, ::-1])]            # the driver's door has its own colour
    floor(o, s)
    # glass and its black edges, 4 mm lower than the paint
    cowl_panel(o); cowl_parts(o)
    inset(o, s, ('cowl',), 'black', .012, True); inset(o, s, ('wseal', 'ws'), None, .003, True, wname='seal')
    for lab, name in (('wseal', 'seal'), ('dseal', 'seal'), ('qseal', 'seal'), ('rseal', 'seal'), ('ws', 'glass_front'), ('dglass', 'glass'), ('qglass', 'glass_rear'), ('rglass', 'glass_rear')): V, T, _ = s.part(lab); N = shape.normal(V); o.add(name, V - N * .003, N, None, T)
    for l in (('dseal', 'dglass'), ('qseal', 'qglass'), ('rseal', 'rglass')): inset(o, s, l, None, .003, True, wname='seal')
    face_front(o, s); face_rear(o, s)
    # side signal, door handles, key hole
    V, T, _ = s.part('sig'); N = shape.normal(V); u = turn2(V[:, [2, 1]], (.980, .7055), 8) - (.980, .7055); q = np.hypot(u[:, 0] / .0515, u[:, 1] / .0150).clip(0, 1); o.add('orange', V + N * (.008 * (1 - q ** 4))[:, None], N, None, T)
    for lab, dz, dy in (('dh', 0, 0), ('dh2', -.975, .091)):
        n0 = len(o.get('handle', []))
        low = lambda V, N: .021 * np.clip((V[:, 1] - HY - dy + .043 * np.clip(1 - (abs(V[:, 2] - HX - dz) / .0815) ** 3.2, 0, 1) ** .6) / .034, 0, 1) ** .8; inset(o, s, (lab,), 'handle', low, True, wname='black')
        z = np.linspace(-.078, .078, 13); q = side3(np.c_[z + HX + dz, np.full(13, HY + dy)]); v, t = loft([q + (.0012, .004, 0), q + (.0030, 0, 0), q + (.0010, -.0045, 0), q + (-.010, -.0040, 0)]); o.add('handle', v, None, None, t if loft_out(v, t, (1, 0, 0)) > 0 else t[:, ::-1], angle=60)
        if lab == 'dh': new = o['handle'][n0:]; o['handle'][n0:] = [q for q in new if q[0][:, 0].mean() > 0]; o['handle_door'] = [q for q in new if q[0][:, 0].mean() < 0]           # handle of the driver's door in the colour of that door
    c = side3([(-.169, .742)])[0]; v, t = lathe([(-.002, .0145), (.0015, .0140), (.0030, .0118), (.0032, .0004)][::1], 20, 'x', c); v = v * (-1, 1, 1); o.add('chrome', v, None, None, t[:, ::-1], both=False, angle=40); v, t = boxm(c * (-1, 1, 1) + (-.0034, 0, 0), (.0008, .0095, .0022)); o.add('black', v, None, None, t, both=False)
    lamps(o, s, step < .05); mirrors(o); wipers(o); badges(o); arches(o, s); visors(o); inner(o); antenna(o)
    v, t = strip3(DITCH, .0055, lambda p: np.c_[p[:, 0], shape.top(p[:, 0], p[:, 1]), p[:, 1]], .0012); o.add('trim', v, None, None, t)
    ring3(o, (-1.311, .767), .0715, 1, side3); ring3(o, (.441, .3735), .0240, -1, front3); return o, s


def antenna(o):
    """foot of the pull-out aerial (rod pushed in) on the front pillar of the driver's side, beside the front end of the roof moulding; place and size from pictures of the same model"""
    a, b = np.array(DITCH[0]), np.array(DITCH[1]); d = (a - b) / np.linalg.norm(a - b); w = np.array([d[1], -d[0]]); c = a + .029 * w - .012 * d; n = 28; f = np.linspace(0, 2 * np.pi, n, endpoint=False)
    def put(L, W, h, u0=0.):                                        # long oval on the skin, h above it
        u, q = np.cos(f), np.sin(f); u = u0 + np.sign(u) * abs(u) ** .75 * L; q = np.sign(q) * abs(q) ** .85 * W; P = c + u[:, None] * d + q[:, None] * w; P = onto(np.c_[P[:, 0], shape.top(P[:, 0], P[:, 1]), P[:, 1]]); return P + shape.normal(P) * h
    def cap(name, R, angle):
        v = np.concatenate(R + [R[-1].mean(0)[None]]); t = [q for k in range(len(R) - 1) for i in range(n) for q in ((k * n + i, k * n + (i + 1) % n, k * n + n + i), (k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i))] + [((len(R) - 1) * n + i, (len(R) - 1) * n + (i + 1) % n, len(v) - 1) for i in range(n)]; t = np.array(t); t = t if loft_out(v, t, shape.normal(v[-1:])[0]) > 0 else t[:, ::-1]
        o.add(name, v * (-1, 1, 1), None, None, t[:, ::-1], both=False, angle=angle)
    cap('black', [put(.031, .0085, -.001), put(.030, .0078, .0036), put(.0275, .0058, .0052)], 50); cap('trim', [put(.0060, .0050, .0040, .017), put(.0056, .0046, .0078, .017), put(.0036, .0030, .0090, .017)], 60)


def inner(o):
    """dark inner side of the painted shell: without it one looks through the sheet metal from inside (the game draws only the front of a triangle)"""
    s = surface(.06); c = s.centre(); s.L[(c[:, 1] < .62) | (c[:, 2] > 1.17)] = 'none'; V, T, _ = s.part('paint', 'doorf', 'bump', 'wseal', 'dseal', 'qseal', 'rseal', 'stop', 'hand', 'cowl', 'panel'); N = shape.normal(V); o.add('inner', V - N * .007, -N, None, T[:, ::-1])


def ring3(o, c, r, sg, f, w=.0030):
    """thin round joint on one side of the car: fuel flap, cap of the towing eye"""
    a = np.linspace(0, 2 * np.pi, 41); R = np.array([(lambda P: P + shape.normal(P) * .0007)(f(np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a)])) for q in (r, r + w)]); v, t = loft(R); n = shape.normal(v).mean(0); t = t if loft_out(v, t, n) > 0 else t[:, ::-1]; v, t = (v, t) if sg > 0 else mirror(v, t); o.add('gap', v, None, None, t, both=False)


def face_front(o, s):
    """grille with the painted upper part, bright bar and black net, lower opening, side blanks, the one fog lamp"""
    net = lambda V, N: V[:, [0, 1]] / (3 * textures.NET[0], -3 * textures.NET[1]); ghex = lambda V, N: V[:, [0, 1]] * (14., -14.); back = (0, 0, -1); inset(o, s, ('gface', 'grille'), None, .009, True, back, 'handle'); V, T, _ = s.part('gface'); o.add('handle', V + (0, 0, -.009), shape.normal(V), None, T)
    inset(o, s, ('grille',), 'net', .030, True, back, 'black', net, start=.009); inset(o, s, ('fog',), 'mesh', .022, True, back, 'black', ghex); inset(o, s, ('open',), 'black', .100, True, back)
    for P, w, d in ((GFACE, .0125, .0100), (wider(OPENG, .010), .0100, .0150), (wider(FOG, .007), .0070, .0100)): bevel(o, P, w, d)
    # bright bar: it widens downwards into a smooth boss under the emblem (photo of the real car), heights over the body's own surface
    sm = lambda a, b, q: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(q, float) - a) / (b - a), 0, 1))
    e = np.r_[np.linspace(.057, .317, 34), np.linspace(.319, .331, 9)]
    for x in (-e[::-1], np.linspace(-.057, .057, 69), e):
        k = abs(x) / .331; yt, yb = .601 + .0090 * k, .5665 + .0180 * k - .0255 * (1 - sm(.018, .092, abs(x))); R = []
        for i, (dy, h) in enumerate(((0, -10), (-.001, 2), *((None, 0),) * 25, (.001, 1), (0, -12))):
            if dy is None: q = (i - 2) / 24; y = (yt - .004) * (1 - q) + (yb + .004) * q; r = np.hypot(x / .060, (y - .589) / .0385); h = 5.5 - q + 10 * q * (1 - q) + 3.5 * (1 - sm(1., 1.22, r)) * (y < .589) - 9 * (1 - sm(.84, .95, r))
            else: y = (yt if i < 2 else yb) + dy
            R.append(np.c_[x, y, front3(np.c_[x, y])[:, 2] + (h - 20 * (1 - np.sqrt(np.clip((.331 - abs(x)) / .009, 0, 1)))) / 1000])
        v, t = loft(R); o.add('chrome', v, None, None, t if loft_out(v, t, (0, 0, 1)) > 0 else t[:, ::-1], both=False, angle=50)
    for y, h, dz in ((.2945, .019, .016), (.3480, .010, .060), (.2540, .006, .060), (.2280, .006, .060)): x = np.linspace(-.352 + (.35 - y) * .25, .352 - (.35 - y) * .25, 19); o.add('trim', *tube_flat(np.c_[x, np.full(19, y), front3(np.c_[x, np.full(19, y)])[:, 2] - dz], h, .040), both=False)
    for q in (.145, .300): v, t = boxm((q, .285, 1.632), (.008, .14, .02)); o.add('trim', v, None, None, t)
    v, t = boxm((0, .285, 1.600), (.62, .14, .012)); o.add('radiator', v, None, v[:, [0, 1]] * (6., -6.), t, both=False)
    c = front3([(-.556, .306)])[0] + (0, 0, -.006)                                # round fog lamp in the driver's side blank only
    for name, prof, n in (('black', [(-.030, .0530), (.0, .0530), (.004, .0505), (.004, .0465), (-.004, .0455)], 40), ('chrome', [(-.004, .0455), (-.012, .040), (-.022, .028), (-.028, .001)], 36)): v, t = lathe(prof[::-1], n, 'z', c); o.add(name, v, None, None, t if loft_out(v, t, (0, 0, 1)) > 0 else t[:, ::-1], both=False, angle=45)
    v, t = lathe([(-.026, .012), (-.012, .011), (-.008, .001)], 14, 'z', c); o.add('bulb', v, None, None, t, both=False, angle=60); v, t = lathe([(-.002, .0456), (.004, .036), (.0075, .020), (.0085, .0004)], 36, 'z', c); o.add('lens', v, None, None, t, both=False, angle=70)
    plate(o, (-.145, .2555), front3([(-.145, .2555)])[0, 2] + .016, 1, -2.)


def bevel(o, P, w, d, n=6):
    """round painted edge of an opening in the bumper: from the surface inwards by w, down by d"""
    P = np.array(Polygon(P).segmentize(.012).exterior.coords)[:-1]; P = P if Polygon(P).exterior.is_ccw else P[::-1]; t = np.roll(P, -1, 0) - np.roll(P, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); m = np.c_[-t[:, 1], t[:, 0]]; k = P[:, 0] > -1e-6; closed = k.all()
    if not closed: i = int(np.flatnonzero(k & ~np.roll(k, 1))[0]); P, m, k = np.roll(P, -i, 0), np.roll(m, -i, 0), np.roll(k, -i); P, m = P[k], m[k]; m[[0, -1], 0] = 0
    R = []
    for a in np.linspace(0, np.pi / 2, n): q = front3((P + m * w * np.sin(a)) * (1, 1)); q[:, 2] -= d * (1 - np.cos(a)); R.append(q)
    q = R[-1].copy(); q[:, 2] -= .006; R.append(q); v, t = loft(R, closed); o.add('handle', v, None, None, t if loft_out(v, t, (0, 0, 1)) > 0 else t[:, ::-1], angle=70)


def plate(o, c, z, sg, lean=0.):
    """plain yellow number plate of a small car, without any number"""
    a = np.radians(lean); R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); v, t = rbox((0, 0, 0), (.330, .165, .0024), .001, R=None); o.add('plate', v @ R.T + (c[0], c[1], z), None, np.c_[.5 + v[:, 0] * sg / .33, .5 - v[:, 1] / .165], t, both=False, angle=50)


def face_rear(o, s):
    """gate handle, stop lamp, cut out bumper with the silencer, plate"""
    inset(o, s, ('hand',), 'handle', lambda V, N: np.where(V[:, 1] > .697, .003, .024), True, (0, 0, 1), 'black'); V, T, _ = s.part('stop'); o.add('stop', V + shape.normal(V) * .002, shape.normal(V), V[:, [0, 1]] * (3.4, -20.) + (.5, 0), T)
    v, t = rbox((0, .713, -1.660), (.128, .036, .014), .006); o.add('handle', v, None, None, t, both=False, angle=50)
    c = np.array([q for q in CUT if q[1] > .205 and q[0] > -.001]); c = c[np.argsort(-np.arctan2(c[:, 1] - .2, c[:, 0] + .001))]; P = rear3(c); zb = -1.478; R = [P, P + (0, 0, .012), np.c_[P[:, :2], np.full(len(P), zb)]]; v, t = loft(R); ctr = np.array([.0, .25, -1.58]); f = v[t].mean(1); nn = np.cross(v[t][:, 1] - v[t][:, 0], v[t][:, 2] - v[t][:, 0]); t = t if ((ctr - f) * nn).sum() > 0 else t[:, ::-1]; o.add('black', v, None, None, t)
    g = Polygon(np.r_[[(0, .449)], c, [(.491, .135), (0, .135)]]).buffer(0); v, t = flat(g, lambda q: np.c_[q, np.full(len(q), zb)]); o.add('black', v, None, None, t if loft_out(v, t, (0, 0, -1)) > 0 else t[:, ::-1])
    v, t = boxm((0, .40, -1.500), (.86, .055, .030)); o.add('trim', v, None, None, t, both=False)                    # beam of the body behind the cut
    m = np.array([-.287, .205, -1.605]); prof = [(.360, .0400), (.0, .0425), (-.001, .0415), (.0, .0390), (.200, .0390)]; v, t = lathe(prof, 32, 'z', m); ax = v[t].mean(1) - m; nn = np.cross(v[t][:, 1] - v[t][:, 0], v[t][:, 2] - v[t][:, 0]); r = (nn[:, :2] * ax[:, :2]).sum(1); t = t if r[: 2 * 1].sum() > 0 else t[:, ::-1]; o.add('pipe', v, None, None, t, both=False, angle=40); v, t = lathe([(.150, .0390), (.151, .001)], 24, 'z', m); o.add('black', v, None, None, t if loft_out(v, t, (0, 0, -1)) > 0 else t[:, ::-1], both=False)
    v, t = tube([m + (0, 0, .30), m + (.02, .0, .42), m + (.12, -.01, .52)], .034, 14); o.add('pipe', v, None, None, t, both=False, angle=60); plate(o, (-.012, .352), -1.703, -1, 3.)


def visors(o):
    """smoked rain guards over the side windows"""
    for up, lo in VISOR:
        n = 34; f = lambda p: np.array([LineString(p).interpolate(k, normalized=True).coords[0] for k in np.linspace(0, 1, n)]); u, l = f(up), f(lo); R = []
        for k, h in ((0, .001), (.03, .009), (.22, .0145), (.60, .0195), (.96, .0235), (1., .0225), (.97, .0205), (.60, .0170), (.22, .0120), (.05, .0065)): R.append(side3(u * (1 - k) + l * k) + (h, 0, 0))
        v, t = loft(R); c = v[t].mean(1); m = (R[3] + R[7]) / 2; o.add('visor', v, None, None, t if loft_out(v, t[: 6 * (n - 1)], (1, .2, 0)) > 0 else t[:, ::-1], angle=60)
        for e in (0, -1): r = np.array([q[e] for q in R]); g = np.r_[r, [r.mean(0)]]; k = np.arange(len(r)); t = np.c_[k, (k + 1) % len(r), np.full(len(r), len(r))]; d = (0, 0, 1 if e == 0 else -1); o.add('visor', g, None, None, t if loft_out(g, t, d) > 0 else t[:, ::-1])


def floor(o, s):
    """flat underside with few triangles, bounded by the edge of the painted shell; open behind the cut bumper"""
    V, T, idx = s.part('under'); g = shapely.union_all([Polygon(q) for q in V[T][:, :, [0, 2]] if Polygon(q).area > 1e-10]).buffer(1e-5).simplify(.002).difference(box(-1, -2, .491, -1.478)); h = lambda q: np.c_[q[:, 0], np.interp(q[:, 1], *FLOORY), q[:, 1]]
    for a, b in ((-2, -1.45), (-1.45, 1.4), (1.4, 2)): v, t = flat(g.intersection(box(-1, a, 1, b)), h); o.add('black', v, None, None, t if loft_out(v, t, (0, -1, 0)) > 0 else t[:, ::-1])


def loft_out(v, t, d): a = v[t]; return float((np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) @ np.asarray(d, float)).sum())


def tube_flat(P, h, d):
    """bar with a flat front: height h, depth d, along P"""
    r = np.array([(h / 2 - .003, 0), (h / 2, -.004), (h / 2, -d), (-h / 2, -d), (-h / 2, -.004), (-h / 2 + .003, 0)]); R = np.array([[(p[0], p[1] + a, p[2] + b) for a, b in r] for p in P]); v, t = loft(R, True); t = t if loft_out(v, t[np.abs(v[t][:, :, 2].mean(1) - v[t][:, :, 2].max()) < 9], (0, 0, 1)) >= 0 else t[:, ::-1]; return v, None, None, t


def strip3(pts, w, f, lift):
    p = np.array(LineString(pts).segmentize(.03).coords); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); n = np.c_[-t[:, 1], t[:, 0]]; R = []
    for k in (-1, 1): q = f(p + n * w * k); R.append(q + shape.normal(q) * lift)
    v, t = loft(R); return v, (t if loft_out(v, t, (0, 1, 0)) > 0 else t[:, ::-1])


def lamps(o, s, fine=True):
    hp, tp = Polygon(HEAD), Polygon(TAILL)
    V, T, _ = s.part('head'); N = shape.normal(V); db = lambda V, M, P: np.array([P.exterior.distance(shapely.Point(q)) for q in V @ M.T]); d = db(V, MF, hp); o.add('lens', V + N * (.004 * (1 - np.exp(-d / .010)))[:, None], N, (V @ MF.T) * (3, -3), T);
    if fine: import lamp; lamp.head(o, HEAD)
    else: B = V - N * (.004 + .040 * (1 - np.exp(-d / .018)))[:, None] - np.array([.10, 0, .35]) * (.055 * (1 - np.exp(-d / .035)))[:, None]; o.add('bucket', B, None, (V @ MF.T) * (5, -5), T, angle=50)          # far away: only a bright hollow
    for lab in ('tail', 'tail_r', 'tail_c'): V, T, _ = s.part(lab); N = shape.normal(V); d = db(V, MR, tp); o.add(lab, V + N * (.009 * (1 - np.exp(-d / .012)))[:, None], N, tail_uv(V), T)


TU = (-.625, .660, .68)          # corner and size of the tail lamp picture in the slanted view


def tail_uv(V): a = V @ MR.T; return np.c_[(a[:, 0] - TU[0]) / TU[2] * 2, 1 - (a[:, 1] - TU[1]) / TU[2]]


def mirrors(o):
    """black door mirrors of the van; outline seen from the front measured in photos"""
    q = smooth_outline([(.6640, .888), (.6625, .930), (.6660, .974), (.6800, .996), (.7100, 1.005), (.7600, 1.003), (.8050, .991), (.8360, .969), (.8510, .942), (.8490, .922), (.8350, .908), (.7900, .893), (.7300, .881), (.6850, .8765)], .012); m, n = 11, len(q); c0 = np.array([.745, .944]); rim = .716; V = []
    for i in range(m): p = (i + .02) / (m - 1 + .02) * np.pi / 2; r = np.sin(p) ** .62; V.append(np.c_[c0 + (q - c0) * r, rim + .086 * np.cos(p) ** 1.05 + 0 * q[:, 0]])
    E = V[-1]; c3 = np.r_[c0, 0]; sc = lambda k, z: np.c_[c0 + (q - c0) * k, np.full(n, z)]; tilt = lambda g: g + np.c_[0 * g[:, 0], 0 * g[:, 0], (g[:, 0] - .745) * -.10]; R = np.array(V + [sc(1., rim - .016), sc(.965, rim - .020), sc(.935, rim - .014), sc(.925, rim - .002)]); R = np.array([tilt(g) for g in R]); v, t = loft(R, True); t = t if loft_out(v, t[: n * 6], (0, 0, 1)) > 0 else t[:, ::-1]; o.add('mirror_shell', v, None, None, t, angle=50)
    e = R[-1]; g = np.r_[e, [e.mean(0)]]; k = np.arange(n); t = np.c_[k, np.full(n, n), (k + 1) % n]; t = t if loft_out(g, t, (0, 0, -1)) > 0 else t[:, ::-1]; o.mirror_glass = (g, t); v, t = loft([V[0], np.repeat([[*c0, rim + .0866]], n, 0)], True); v = tilt(v); o.add('mirror_shell', v, None, None, t if loft_out(v, t, (0, 0, 1)) > 0 else t[:, ::-1], angle=50)
    v, t = rbox((.690, .8655, .772), (.090, .030, .074), .010); o.add('mirror_shell', v, None, None, t, angle=50); v, t = rbox((.712, .884, .757), (.050, .026, .046), .010); o.add('mirror_shell', v, None, None, t, angle=50)


def on_top(p, lift):
    """points (x, z) seen from above -> on the windscreen or the cowl panel, lift above it"""
    p = np.asarray(p, float); P = np.c_[abs(p[:, 0]), shape.top(p[:, 0], p[:, 1]), p[:, 1]]; n = shape.normal(P); P = P + n * lift; P[:, 0] *= np.where(p[:, 0] < 0, -1, 1); return P


def wipers(o):
    """arms on the cowl panel, blades at the foot of the glass (places: two outside photos and the front recorder)"""
    for arm, blade in ((((-.395, 1.128), (-.25, 1.140), (-.10, 1.130)), ((-.36, 1.099), (-.24, 1.117), (-.12, 1.125), (0, 1.119), (.12, 1.098))), (((-.055, 1.160), (.10, 1.150), (.28, 1.112)), ((.06, 1.138), (.20, 1.124), (.33, 1.101), (.46, 1.060), (.585, 1.003)))):
        a = on_top(np.array(LineString(arm).segmentize(.05).coords), .020); b = on_top(np.array(LineString(blade).segmentize(.05).coords), .009); v, t = tube(a, np.linspace(.0075, .0045, len(a)), 6); o.add('black', v, None, None, t, both=False, angle=70); v, t = tube(b, .0055, 6); o.add('black', v, None, None, t, both=False, angle=70); v, t = lathe([(-.03, .013), (.008, .012), (.012, .001)], 12, 'y', a[0]); o.add('black', v, None, None, t, both=False, angle=50)


def cowl_panel(o):
    """black cowl panel between the foot of the windscreen and the bonnet, one smooth skin from side to side: rows of points from its rounded front edge back to the glass; its outer ends dive under the paint at the foot of the pillars"""
    def along(p, step):                                                         # curve p (x, z) from the middle outwards -> places along it, function(place)
        s = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]; return s[-1], (lambda q: np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])])
    xe = np.linspace(0, .6185, 700); F = np.array(FOOT[1:]); L, edge = along(np.c_[xe, gaussian_filter1d(shape.EDGE(np.linspace(-.6185, .6185, 1399)), 5, mode='nearest')[699:]], 1); xf = np.linspace(0, F[-1, 0], 400); M, foot = along(np.c_[xf, PchipInterpolator(F[:, 0], F[:, 1])(xf)], 1)
    s = np.r_[np.linspace(0, .50, 34), np.arange(.510, L, .0062), L]; w = s / L; c, f = edge(s), foot(w * M); sink = np.zeros(len(s))
    for k, d in ((.0035, .0012), (.0080, .0045), (.0130, .0100)): c = np.r_[c, [edge(L)[0] + k * np.array([.30, -.954])]]; f = np.r_[f, [F[-1] + k * np.array([.50, -.866])]]; sink = np.r_[sink, d]          # past the end: goes down under the paint of the pillar
    t = np.gradient(c, axis=0); n = np.c_[-t[:, 1], t[:, 0]]; n = gaussian_filter1d(n / np.linalg.norm(n, axis=1)[:, None], 1.2, axis=0, mode='nearest'); n[0] = (0, 1); n /= np.linalg.norm(n, axis=1)[:, None]          # outwards, over the bonnet
    e = f - c; W = np.linalg.norm(e, axis=1); e /= W[:, None]; cs = np.clip(-(e * n).sum(1), .55, 1); ye = on_top(c, 0.)[:, 1]; R = []; H = lambda q: shape.top(q[:, 0], q[:, 1], False)
    for d, g, l in ((-.0030, 0, -.0055), (.0002, .04, 0), (.0008, .30, 0), (.0018, .57, 0), (.0034, .79, 0), (.0058, .93, 0), (.0090, 1, 0), (.0140, 1, 0)):
        q = c + e * np.minimum(d / cs, W * .8 * max(d, 0) / .014)[:, None] if d > 0 else c + n * -d; R.append(np.c_[q[:, 0], ye + (H(q) - ye) * g + l - sink, q[:, 1]])
    q0 = c + e * np.minimum(.0140 / cs, W * .8)[:, None]
    for v in np.linspace(0, 1, 15)[1:]: q = q0 + (f - q0) * v; R.append(np.c_[q[:, 0], H(q) - sink, q[:, 1]])
    a = R[-1] - R[-2]; a /= np.linalg.norm(a[:, [0, 2]], axis=1)[:, None].clip(1e-9); R += [R[-1] + a * .0025, R[-1] + a * .0030 - (0, .009, 0)]          # a little over the black edge of the glass
    R = [np.r_[r[:0:-1] * (-1, 1, 1), r] for r in R]; v, t = loft(R, False); t = t if loft_out(v, t, (0, 1, .3)) > 0 else t[:, ::-1]; o.add('trim', v, None, None, t, both=False, angle=70)


def cowl_parts(o):
    """on the cowl panel: rubber stoppers of the bonnet, washer nozzle in the middle (places from the front recorder and a photo from the side)"""
    c = on_top([(.302, 1.152)], 0.)[0]; v, t = lathe([(-.010, .019), (.004, .0185), (.011, .0150), (.014, .0080), (.0145, .0004)], 20, 'y', c); o.add('black', v, None, None, t, angle=50)
    R = []
    for z, w, h in ((1.222, .0095, .002), (1.232, .0095, .008), (1.285, .0078, .010), (1.300, .0070, .009), (1.303, .0060, .002)): y = float(shape.top(np.zeros(1), np.array([z]))[0]); R.append([(-w - .003, y - .003, z), (-w, y + h - .002, z), (-w + .002, y + h, z), (w - .002, y + h, z), (w, y + h - .002, z), (w + .003, y - .003, z)])
    v, t = loft(R); o.add('black', v, None, None, t if loft_out(v, t, (0, 1, 0)) > 0 else t[:, ::-1], both=False, angle=40); y = float(shape.top(np.zeros(1), np.array([1.306]))[0]); v, t = boxm((0, y + .006, 1.306), (.009, .008, .010)); o.add('chrome', v, None, None, t, both=False)


def badges(o):
    """the maker's emblem (emblem.py: ring, black field, a D with an upper and a lower face); in front it sits in a painted collar (photo of the real car)"""
    import emblem as EM
    G = Polygon(*(lambda a, h: (a, [h]))(*EM.outline())).buffer(0); TOP = G.buffer(-.55, join_style=2); fold = LineString(EM.FOLD + [(60, 6)]); LOW = Polygon(EM.FOLD + [(60, 6), (60, -40), (-34, -40), (-31.2, -27.2)])
    for cy, k, sg, face in ((.589, 1., 1, front3), (.8845, .858, -1, rear3)):       # mm of the emblem -> car; seen from outside the D points to the right
        b = 9. if sg > 0 else .3; put = lambda q, l: (lambda p: np.c_[p, face(p)[:, 2] + sg * np.asarray(l) * k / 1000])(np.asarray(q) * (sg * k / 1000, k / 1000) + (0, cy))
        out = lambda v, t: t if loft_out(v, t, (0, 0, sg)) > 0 else t[:, ::-1]; add = lambda n, v, t, angle=40: o.add(n, v, None, None, out(v, t), both=False, angle=angle); oval = lambda r: ell((0, 0), r[0], r[1], 72)
        if sg > 0: w = np.radians(np.linspace(-28, 208, 81)); add('handle', *loft([put(np.c_[(59.5 + 10. * q) * np.cos(w), (38. + 8.7 * q) * np.sin(w)], -12 + (b + 11.5) * np.sqrt(1 - q ** 2.2)) for q in np.sin(np.linspace(0, np.pi / 2, 12))]))
        w = np.linspace(0, np.pi, 9); add('chrome', *loft([put(oval(EM.RING), b - 7)] + [put(oval(np.array(EM.RING) + (np.array(EM.FIELD) - EM.RING) * (1 - np.cos(a)) / 2), b + 3.4 * np.sin(a)) for a in w], True))
        add('seal', *loft([put(oval(np.array(EM.FIELD) * f + .2), b + .5) for f in (1, .7, .4, .1, .001)], True))
        P = [np.array(r.coords)[:-1] for r in [G.exterior, *G.interiors]]; hgt = lambda q: np.array([4.4 - fold.distance(Point(p)) * (.055 if not LOW.contains(Point(p)) else .11) - (.8 if G.boundary.distance(Point(p)) < 1e-6 else 0) for p in q])
        for r in P: v, t = loft([put(r, b + .4), put(r, b + hgt(r))], True); f = v[t].mean(1); nn = np.cross(v[t][:, 1] - v[t][:, 0], v[t][:, 2] - v[t][:, 0]); m = np.array([G.contains(Point(*(q[:2] - (0, cy)) * (sg * 1000 / k, 1000 / k) + d)) for q, d in zip(f[:40], nn[:40, :2] / np.linalg.norm(nn[:40, :2], axis=1, keepdims=True).clip(1e-12) * (sg, 1) * .2)]); o.add('chrome', v, None, None, t[:, ::-1] if m.mean() > .5 else t, both=False, angle=40)
        q = np.concatenate(tri_poly(G.difference(TOP))); add('chrome', put(q, b + hgt(q)), np.arange(len(q)).reshape(-1, 3), 50)
        n0 = (lambda g: np.array([0, -sg * (g[1] - g[0]) / .04, sg]))(face(np.array([(0., cy - .02), (0., cy + .02)]))[:, 2]); n0 /= np.linalg.norm(n0); up = np.array([0, 1., 0]) - n0 * n0[1]; up /= np.linalg.norm(up)
        for g, tilt in ((TOP.difference(LOW), 17), (TOP.intersection(LOW), -19)): q = np.concatenate(tri_poly(g)); v = put(q, b + hgt(q)); a = np.radians(tilt); o.add('chrome', v, np.tile(n0 * np.cos(a) + up * np.sin(a), (len(v), 1)), None, out(v, np.arange(len(v)).reshape(-1, 3)), both=False)


def arches(o, s):
    """black wheel houses"""
    for a, low in ((ARCHF, .200), (ARCHR, .240)):
        p = a[a[:, 1] > low + .01]; y = p[:, 1]; k = np.argsort(np.arctan2(y - .1, p[:, 0] - a[:, 0].mean())); p = p[k]; ys = p[:, 1]; x = np.array([shape.cast(np.array([.8, q[1], q[0]]), np.array([.2, q[1], q[0]]))[0] for q in p]); b = np.r_[[p[0] * (1, 0) + (0, low)], p, [p[-1] * (1, 0) + (0, low)]]; x = np.r_[x[0], x, x[-1]]
        R = [np.c_[x, b[:, 1], b[:, 0]], np.c_[x - .022, b[:, 1], b[:, 0]], np.c_[np.full(len(b), .43), b[:, 1] + .03 * (b[:, 1] > .3), b[:, 0]]]; v, t = loft(R); c = np.array([.58, .2, a[:, 0].mean()]); f = v[t].mean(1); nn = np.cross(v[t][:, 1] - v[t][:, 0], v[t][:, 2] - v[t][:, 0]); t = t if ((c - f) * nn).sum() > 0 else t[:, ::-1]; o.add('black', v, None, None, t, angle=60)
        i = R[-1]; q = np.r_[i, [(.43, low, a[:, 0].mean())]]; n = len(i); k = np.arange(n - 1); t = np.c_[k, k + 1, np.full(n - 1, n)]; t = t if loft_out(q, t, (1, 0, 0)) > 0 else t[:, ::-1]; o.add('black', q, None, None, t)


if __name__ == '__main__':
    import time; t0 = time.time(); o, s = build(); print('%.0f s' % (time.time() - t0), {k: sum(len(p[3]) for p in v) for k, v in o.items()}, 'total', sum(len(p[3]) for v in o.values() for p in v)); u, c = np.unique(s.L, return_counts=True); print(dict(zip(u.tolist(), c.tolist())))
