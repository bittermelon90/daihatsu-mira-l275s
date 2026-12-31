"""physics.py : numbers of the car -> data/*.ini, *.lut of Assetto Corsa. Sources and guesses are explained in README_JA.md.
Coordinates of the suspension points: from the wheel centre, x toward the car centre, y up, z forward (metres)."""
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import fsolve
warnings.filterwarnings('ignore', category=RuntimeWarning)

NAME = 'bm_daihatsu_mira_l275s'; TITLE = 'Daihatsu Mira L275S'          # folder in the game (author_maker_car) and the name shown there
P = dict(
    wheelbase=2.490, track_f=1.310, track_r=1.305,            # catalogue
    mass=780.,                                                 # without fuel, with a 75 kg driver (740 kg with full tank, no power steering any more, bucket seat, harness, rear bar)
    cg_front=.600, cg_h=.485,                                  # 450/290 kg, battery moved, driver; height guessed for a car lowered by about 70 mm
    r_f=.2475, r_r=.2750,                                      # height of the wheel centres = rolling radius: 175/50R13 in front, 165/55R15 behind
    R_f=.2600, R_r=.2835,                                      # radius in tyres.ini (the game takes the pressed-in radius for rolling)
    gears=(3.416, 1.947, 1.250, .916, .750), rev=3.142, final=4.933,
    eff=.88,                                                   # driveline efficiency: catalogue torque x .88 = wheel torque measured on the straights
    # part of power.lut that reaches the road in the game (slip of the tyres and so on), worked out from laps in the game with the same formula as for the real car (tools/engine_check.py): 3rd gear .966, 2nd gear .952
    arrives=((6300, .966), (6700, .952)),
    # the game rolls the tyre on RADIUS (.2605 m measured in the replay), the real 175/50R13 on .245 (engine sound against GPS on the road, 2026): the final drive in the game makes up for it
    roll_game=.2605, roll_real=.245,
    hub_f=28., hub_r=52.,
    # front springs: MAQs 10 kgf/mm = 98 N/mm on top of an Eibach ERS 40-60-0060 tender (maker's data: 60 N/mm, 42 mm travel, pressed flat at 2514 N).
    # The front leg carries only about 2070 N when the car stands: both springs work in series (37 N/mm) until 2514 N, then the main spring alone (98 N/mm).
    k_main=98000., k_tender=60000., flat=2514., arb_f=0.,      # this model never had a front bar
    main_max=.051,                                             # greatest stroke the maker allows the main spring (MAQs 10 kgf/mm, 100 mm long, inner diameter 62-63: 51.0 mm, 509.7 kg): the front leg stops there
    k_helper=19613., helper=.0255,                             # ordinary helper for comparison (front_sets): MAQs, inner diameter 62-63, 50 mm long: 2 kgf/mm, 25.5 mm of travel, flat at 51 kg (maker's table, https://item.rakuten.co.jp/maqscoil/helperset/)
    # rear: NAVIC 8 kgf/mm = 78.5 N/mm on the torsion beam, lever about .87 -> 59 N/mm at the wheel; added solid 16 mm bar (Cusco 780 311 B16 type, about 3.2 N/mm at the wheel) + the beam's own twist (about 3)
    k_r=59400., arb_r=6200.,
    camber_f=-2.0, camber_r=-3.0, caster=6.2, toe_f=10 / 60., toe_r=.0,        # degrees per wheel, toe > 0 = outwards; rear camber: estimated by eye with the shims (2026-12-25: 'about 3')
    lock=558., steer_ratio=16.5,                               # half of 3.1 turns; slower than the 15.3 measured before the change of the knuckles
    # AR-1 in front a little better than AD09 behind. Level: set so that side and braking g in the game fit those of real laps
    mu_f=1.27, mu_r=1.24, tyre_k=165000.,
    stop=-.02,                                                 # BRAKE_DX_MOD: grip while braking against grip while pulling (was +.04)
    brake_f=1125., brake_r=194.,                               # torque per wheel at full pedal (front wheels lock at about three quarters of the pedal)
    fuel=20., fuel_max=36.,
)
# engine torque in N m at the crankshaft: 65 N m at 4000, 58 PS (42.7 kW) at 7200 = 56.6 N m
TORQUE = [(0, 30), (500, 38), (1000, 46), (1500, 51), (2000, 55), (2500, 58.5), (3000, 61.5), (3500, 63.8), (4000, 65), (4500, 64.8), (5000, 64.2), (5500, 63.2), (6000, 61.8), (6500, 60), (7000, 57.6), (7200, 56.6), (7500, 53), (7800, 47.5), (8000, 43), (8300, 34), (8600, 20)]
# what the real engine gives at the wheels, N m at the engine side of the gears: engine sound and GPS speed of 107 laps of 2026 (tools/driving/engine/power_curve.py; 795 kg all up assumed, +-4 %, +10 kg = +1 %; corrected on 27 Dec 2026: the earlier values above 7500 rpm were too low; 7800 and 7900 are continued from very few laps, nothing is known above)
WHEEL = [(4400, 48.9), (4500, 49.1), (4750, 49.4), (5000, 49.7), (5250, 49.7), (5500, 49.5), (5750, 48.8), (6000, 47.9), (6250, 46.8), (6500, 45.6), (6750, 44.3), (7000, 43.0), (7250, 41.6), (7500, 40.7), (7600, 40.1), (7700, 39.2), (7800, 38.2), (7900, 37.3)]


def engine():
    """power.lut: the measured curve, made up for what gets lost in the game; below and above the measured range the shape of the catalogue curve"""
    r, t = np.array(WHEEL, float).T; cat = lambda x: np.interp(x, *zip(*TORQUE)) * P['eff']; k = t / np.interp(r, *zip(*P['arrives'])) / cat(r); x = np.unique(np.r_[0:4400:500, r, 8000, 8300, 8600]); return [(float(a), round(float(cat(a) * np.interp(a, r, k)), 2)) for a in x]


P['pull'] = tuple((r, t / float(np.interp(r, *zip(*TORQUE)) * P['eff'])) for r, t in engine())      # power.lut against catalogue torque x .88 (used by tools/driving/engine)

# front strut, from the wheel centre
DROP = .045      # the body sits this much lower on its front wheels than in the standard car: strut top, arm and rack go down with it
STRUT = dict(car=(.190, .520 - DROP, -.003 - (.490 - DROP) * np.tan(np.radians(P['caster']))), tyre=(.118, .030, -.003), bf=(.372, -.117 - DROP, .020), br=(.372, -.112 - DROP, -.270), bt=(.078, -.127, .006), sc=(.3886, -.0685 - DROP, -.128), st=(.084, -.075, -.122))
# rear torsion beam as an axle with trailing links: from the axle centre line
BUSH = (.0925, -.040, .400)   # bush of the trailing arm on the body, from the wheel centre: toward the car centre, up, forward
BEAM = .45                    # the cross beam sits at this part of the way from the bush to the wheel centre


def strut_state(dz, S=STRUT, rack=0.):
    """position of the hub for a wheel travel dz (up, metres): unknown rotation vector and x, z of the wheel centre -> camber, toe in degrees, contact point side shift"""
    g = {k: np.array(v, float) for k, v in S.items()}

    def rot(w):
        a = np.linalg.norm(w); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); return np.eye(3) if a < 1e-12 else np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K
    ax0 = (g['car'] - g['tyre']); ax0 /= np.linalg.norm(ax0); e1 = np.cross(ax0, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax0, e1); rk = np.array([rack, 0, 0])

    def f(u):
        R, c = rot(u[:3]), np.array([u[3], dz, u[4]]); bt, st, ty = c + R @ g['bt'], c + R @ g['st'], c + R @ g['tyre']; d = g['car'] - ty
        return [np.linalg.norm(bt - g['bf']) - np.linalg.norm(g['bt'] - g['bf']), np.linalg.norm(bt - g['br']) - np.linalg.norm(g['bt'] - g['br']), np.linalg.norm(st - g['sc'] - rk) - np.linalg.norm(g['st'] - g['sc']), d @ (R @ e1), d @ (R @ e2)]
    u = fsolve(f, np.zeros(5), xtol=1e-12); R = rot(u[:3]); c = np.array([u[3], dz, u[4]]); a = R @ [1., 0, 0]   # axle direction toward the car centre
    con = c + R @ np.array([0, -P['r_f'], 0]); strut = np.linalg.norm(g['car'] - (c + R @ g['tyre']))
    return dict(camber=np.degrees(np.arcsin(a[1])), toe=np.degrees(np.arctan2(a[2], a[0])), y=con[0], strut=strut)   # camber<0: top toward the car; toe>0: nose toward the car


def roll_centre():
    d = .002; a, b = strut_state(-d), strut_state(d); s = (b['y'] - a['y']) / (2 * d); return -s * P['track_f'] / 2   # in bump the contact point moves away from the car centre when the roll centre is above the ground


def front_spring():
    """rate of both springs together, length pressed at rest, further way until the tender is flat, rate gained there"""
    k = 1 / (1 / P['k_main'] + 1 / P['k_tender']); F = ((P['mass'] + P['fuel'] * .75) * 9.81 * P['cg_front'] / 2 - P['hub_f'] * 9.81) / strut_ratio(); return k, F / k, (P['flat'] - F) / k, P['k_main'] - k


ROD_F = (167, 13)          # front height in the setup screen: unit 0.1 mm, kept in setup files as a number of clicks. Click 30 has to stay 55.7 mm (167 + 30 x 13 = 557): saved setups count on it


def front_sets():
    """front springs to choose from in the setup screen (tools/spring_setups.py writes the files): items SPRING_RATE, BUMP_STOP_RATE (N/mm), PACKER_RANGE (mm), ROD_LENGTH (clicks); the car stands equally high with all of them.
    The game bends the spring curve only once, from PACKER_RANGE on by BUMP_STOP_RATE. The single spring uses that for its greatest stroke, the other two for the point where the short spring is flat; the end of the
    travel is then BUMPSTOP_UP (right for the car as it is, 7.5 mm late for the helper). A spring never pulls in the game: below zero it is simply loose, as in the real car"""
    k, rod, gap, k2 = front_spring(); F, K = k * rod, P['k_main'] / 1000; ks = round(1 / (1 / K + 1000 / P['k_helper'])); low = F / round(k / 1000) - round(rod * 1e4) / 10; R = {}
    for name, a, packer in (('10k_tender_standard', round(k / 1000), round(P['flat'] / round(k / 1000))), ('10k_single', round(K), round(P['main_max'] * 1000)), ('10k_helper', ks, round(P['k_helper'] * P['helper'] / ks))):
        b = 500 if name == '10k_single' else round(K) - a; x = F / a; x = x if x <= packer else (F + b * packer) / (a + b); click = round(((x - low) * 10 - ROD_F[0]) / ROD_F[1])
        R[name] = dict(SPRING_RATE=a, BUMP_STOP_RATE=b, PACKER_RANGE=packer, ROD_LENGTH=click, squeeze=x, sits=x - (ROD_F[0] + ROD_F[1] * click) / 10)          # squeeze = mm at rest, sits = mm lower than the drawn place
    return R


def strut_ratio(d=.02): return (strut_state(-d)['strut'] - strut_state(d)['strut']) / (2 * d)


def swing(s):
    """point on the line about which one rear wheel swings when the body rolls: bush of the arm (s=0) -> twisting centre of the cross beam in the middle of the car (s=1)"""
    b = np.array(BUSH); m = np.array([P['track_r'] / 2, b[1] * (1 - BEAM), b[2] * (1 - BEAM)]); return b + s * (m - b)


# torsion beam written as a double wishbone whose five body points all lie on that line: exact swing of a trailing arm, camber and toe can be set (the game's own AXLE type ignores STATIC_CAMBER)
def beam(): return dict(tf=swing(-.12), tr=swing(.70), bf=swing(-.12), br=swing(.70), sc=swing(.85), tt=np.array([.070, .125, -.004]), bt=np.array([.070, -.125, .004]), st=np.array([.070, -.030, -.150]))


def beam_state(dz):
    """camber, toe in degrees (toe > 0: nose toward the car) and side shift of the contact point for a wheel travel dz"""
    g = beam()
    def rot(w):
        a = np.linalg.norm(w); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); return np.eye(3) if a < 1e-12 else np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K
    L = [('tt', 'tf'), ('tt', 'tr'), ('bt', 'bf'), ('bt', 'br'), ('st', 'sc')]
    u = fsolve(lambda u: [np.linalg.norm(np.array([u[3], dz, u[4]]) + rot(u[:3]) @ g[a] - g[b]) - np.linalg.norm(g[a] - g[b]) for a, b in L], np.r_[dz * 2.4 * (swing(1) - swing(0)) / np.linalg.norm(swing(1) - swing(0)), 0, 0], xtol=1e-12); R = rot(u[:3]); a = R @ [1., 0, 0]; c = np.array([u[3], dz, u[4]]) + R @ np.array([0, -P['r_r'], 0]); return dict(camber=np.degrees(np.arcsin(a[1])), toe=np.degrees(np.arctan2(a[2], a[0])), y=c[0], z=u[4])


def rear_rc(): d = .002; a, b = beam_state(-d), beam_state(d); return -(b['y'] - a['y']) / (2 * d) * P['track_r'] / 2


def lean(ay, full=False):
    """steady cornering at ay (in g): roll of the body against the ground and the four wheel loads; springs, bars, roll centres, tyres; a wheel may lift"""
    from scipy.optimize import least_squares
    m = P['mass'] + P['fuel'] * .75; g = 9.81; hf, hr = P['hub_f'], P['hub_r'] / 2; ms = m - 2 * hf - 2 * hr; mr = strut_ratio(); kt = P['tyre_k'] + 20000; hu = (P['r_f'] * 2 * hf + P['r_r'] * 2 * hr) / (2 * hf + 2 * hr); hs = (m * P['cg_h'] - (2 * hf + 2 * hr) * hu) / ms; t = (P['track_f'], P['track_r']); W = (m * g * P['cg_front'], m * g * (1 - P['cg_front'])); mu = (hf, hr); S0 = [W[i] / 2 - mu[i] * g for i in (0, 1)]; rc = (roll_centre(), rear_rc()); Fy = [W[i] * ay for i in (0, 1)]; kf, x0, gap, k2 = front_spring()
    def F(i, s):
        if i == 0: x = max(x0 + s * mr, 0); return mr * (kf * x + k2 * max(x - x0 - gap, 0))
        return P['k_r'] * max(S0[1] / P['k_r'] + s, 0) + 50000 * max(s - .06, 0)
    arb = (P['arb_f'], P['arb_r'])
    def state(u):
        r, zf, zr, w = u[0] * .01, u[1] * .01, u[2] * .01, u[3:] * .01; out, N = [], []; M = 0
        for i, z in ((0, zf), (1, zr)):
            so, si = z + r * t[i] / 2 - w[2 * i], z - r * t[i] / 2 - w[2 * i + 1]; b = arb[i] * (so - si); G = (Fy[i] - 2 * mu[i] * g * ay) * rc[i] / t[i] + 2 * mu[i] * g * ay * (P['r_f'], P['r_r'])[i] / t[i]; fo, fi = F(i, so) + b, F(i, si) - b; No, Ni = max(W[i] / 2 + kt * w[2 * i], 0), max(W[i] / 2 + kt * w[2 * i + 1], 0); N += [No, Ni]; out += [(No - mu[i] * g - fo - G) / 100, (Ni - mu[i] * g - fi + G) / 100, (No + Ni - W[i]) / 100]; M += (No - Ni) * t[i] / 2
        out.append((M - m * g * ay * P['cg_h'] - ms * g * (hs - (rc[0] + (rc[1] - rc[0]) * (1 - P['cg_front']))) * r) / 100); return out, N
    u = least_squares(lambda u: state(u)[0], np.r_[1.5 * ay, np.zeros(6)], x_scale=.1).x; N = state(u)[1]; return (np.degrees(u[0] * .01), N, u, rc, hs) if full else np.degrees(u[0] * .01)


def grip(front, N, base, cam=None, ex=.88):
    """grip of a tyre at the load N as the game works it out (load, camber)"""
    c = np.radians(abs(P['camber_f'] if front else P['camber_r'])) if cam is None else cam; return base * (N / 2000.) ** (ex - 1) * (1 + 1.1 * c - 13 * c * c)


def summary():
    m = P['mass'] + P['fuel'] * .75; st = [strut_state(x) for x in (-.04, 0, .04)]; print('total %.0f kg, front strut ratio %.3f, roll centres %.3f %.3f' % (m, strut_ratio(), roll_centre(), rear_rc()), 'camber -40/0/+40 mm: %s, toe: %s' % (['%.2f' % q['camber'] for q in st], ['%.3f' % q['toe'] for q in st]))
    st = [beam_state(x) for x in (-.03, 0, .03)]; print('rear beam: camber -30/0/+30 mm: %s, toe: %s' % (['%.2f' % q['camber'] for q in st], ['%.3f' % q['toe'] for q in st]))
    for ay in (.3, .6, .9, 1.0, 1.05): r, N, u, rc, hs = lean(ay, True); print('inner rear wheel in the air: %.0f mm |' % max(-(u[6] * 10 + (P['mass'] + P['fuel'] * .75) * 9.81 * (1 - P['cg_front']) / 2 / (P['tyre_k'] + 20000) * 1000), 0), end=' '); print('ay %.2f g: roll %.2f deg (%.2f deg/g), loads outer/inner front %.0f %.0f rear %.0f %.0f, needed grip front %.3f rear %.3f' % (ay, r, r / ay, *N, ay * (N[0] + N[1]) / sum(n * grip(1, max(n, 1), 1., None if j == 0 else 0., .815) for j, n in enumerate(N[:2])), ay * (N[2] + N[3]) / sum(n * grip(0, max(n, 1), 1., None if j == 0 else 0., .815) for j, n in enumerate(N[2:]))))
    print('rack: %.2f deg per 10 mm -> LINEAR_STEER_ROD_RATIO %.5f, toe 10 minutes = %.5f m' % (rack_gain() * .01, 1 / rack_gain(), P['toe_f'] / rack_gain()))
    for f in (1., .9): q = brake_lock(f); print('grip x %.1f: pedal at which front / rear wheels lock %.2f %.2f, slowing at the front lock %.2f g' % (f, *q))


def rack_gain():
    """degrees of steering of the wheel per metre of the rack near the middle"""
    d = .004; return abs(strut_state(0, rack=d)['toe'] - strut_state(0, rack=-d)['toe']) / (2 * d)


def brake_lock(f=1.):
    """pedal positions at which the front and the rear wheels stop turning on a straight road (iterated with the load that moves forward)"""
    m = P['mass'] + P['fuel'] * .75; W = m * 9.81; b = P['cg_front'] * P['wheelbase']; h = P['cg_h']; L = P['wheelbase']; out = []; ax_f = 0
    for who in (0, 1):
        lo, hi = 0., 4.
        for _ in range(50):
            p = (lo + hi) / 2; ax = 2 * p * (P['brake_f'] / P['r_f'] + P['brake_r'] / P['r_r']) / m / 9.81; Nf = W * (P['cg_front'] + h / L * ax) / 2; Nr = max(W / 2 - Nf, 1.); cap = (Nf * grip(1, Nf, P['mu_f'] * .985 * f), Nr * grip(0, Nr, P['mu_r'] * .985 * f))[who]; need = p * (P['brake_f'] / P['r_f'], P['brake_r'] / P['r_r'])[who]; lo, hi = (lo, p) if need > cap else (p, hi)
        out.append(p); ax_f = ax if who == 0 else ax_f
    return (*out, ax_f)




def ini(**secs):
    return ''.join('[%s]\n%s\n' % (s.replace('__', ' '), ''.join('%s=%s\n' % (k, (','.join('%g' % q if not isinstance(q, str) else q for q in v) if isinstance(v, (tuple, list)) else ('%.6g' % v if isinstance(v, float) else v))) for k, v in d.items())) for s, d in secs.items())


def tyre(front, name, short, mu, wear, i):
    p = 'FRONT' if front else 'REAR'; s = '_%d' % i if i else ''; w, r, rim, J = (.175, P['R_f'], .1651, .47) if front else (.165, P['R_r'], .1905, .60)
    return {p + s: dict(NAME=name, SHORT_NAME=short, WIDTH=w, RADIUS=r, RIM_RADIUS=rim, ANGULAR_INERTIA=J, DAMP=420, RATE=P['tyre_k'], DY0=mu, DY1=-.05, DX0=mu * .985, DX1=-.05, WEAR_CURVE=wear,
                        SPEED_SENSITIVITY=.0030, RELAXATION_LENGTH=.10, ROLLING_RESISTANCE_0=11, ROLLING_RESISTANCE_1=.00055, ROLLING_RESISTANCE_SLIP=4400, FLEX=.00105, CAMBER_GAIN=.11, DCAMBER_0=1.1, DCAMBER_1=-13, FRICTION_LIMIT_ANGLE=8.8 if i != 1 else 9.6, XMU=.27,
                        PRESSURE_STATIC=28, PRESSURE_SPRING_GAIN=5200, PRESSURE_FLEX_GAIN=.5, PRESSURE_RR_GAIN=.8, PRESSURE_D_GAIN=.0045, PRESSURE_IDEAL=33, FZ0=2000, LS_EXPY=.815, LS_EXPX=.88, DX_REF=mu * .985, DY_REF=mu, FLEX_GAIN=.031, FALLOFF_LEVEL=.87, FALLOFF_SPEED=3, CX_MULT=1.03, RADIUS_ANGULAR_K=.01, BRAKE_DX_MOD=P['stop'])}


def thermal(front, i, curve='tcurve.lut'):
    return {'THERMAL_%s%s' % ('FRONT' if front else 'REAR', '_%d' % i if i else ''): dict(SURFACE_TRANSFER=.0170, PATCH_TRANSFER=.00027, CORE_TRANSFER=.0012, INTERNAL_CORE_TRANSFER=.0070, FRICTION_K=.066, ROLLING_K=.23, PERFORMANCE_CURVE=curve, GRAIN_GAMMA=1, GRAIN_GAIN=.3, BLISTER_GAMMA=1, BLISTER_GAIN=.3, COOL_FACTOR=2.2, SURFACE_ROLLING_K=1.2)}


def lut(pts): return ''.join('%g|%g\n' % q for q in pts)


LENS = (.0500, 1.2350, .5060)                                              # place of the front recorder's lens, used when the shape gives none


def write(out, look):
    """look: numbers from the shape (driver eyes, cameras, graphics offset ...)"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); m = P['mass']; h = P['cg_h']; a = P['wheelbase'] * (1 - P['cg_front']); W = (m + P['fuel'] * .75) * 9.81; Ff, Fr = W * P['cg_front'] / 2, W * (1 - P['cg_front']) / 2
    zcg = P['wheelbase'] / 2 - a; w = lambda n, t: (out / n).write_text(t, encoding='utf-8', newline='\r\n'); c = lambda p: (p[0], p[1] - h - drop, p[2] - zcg)   # model coordinates -> from the centre of gravity
    mr = strut_ratio(); kf, rod_f, gap, k2 = front_spring(); rod_r = (Fr - P['hub_r'] / 2 * 9.81) / P['k_r']; drop = ((look['hub'][0] - P['r_f']) + (look['hub'][1] - P['r_r'])) / 2          # the drawn body is this much lower on its wheels than its own ground line
    w('car.ini', ini(HEADER=dict(VERSION=2), INFO=dict(SCREEN_NAME=TITLE, SHORT_NAME='Mira L275S'), BASIC=dict(GRAPHICS_OFFSET=(0., -h - drop, -zcg), GRAPHICS_PITCH_ROTATION=0, TOTALMASS=m, INERTIA=(1.475, 1.35, 3.45)),
                     GRAPHICS=dict(DRIVEREYES=look['eyes'], ONBOARD_EXPOSURE=22, OUTBOARD_EXPOSURE=31, ON_BOARD_PITCH_ANGLE=look.get('pitch', -3.), BUMPER_CAMERA_POS=c((0, .55, 1.80)), BONNET_CAMERA_POS=c(look.get('lens', LENS)), MIRROR_POSITION=(0., 1.285, .40), VIRTUAL_MIRROR_ENABLED=1, SHAKE_MUL=2.0, USE_ANIMATED_SUSPENSIONS=0, FUEL_LIGHT_MIN_LITERS=5, BONNET_CAMERA_PITCH=-9.0, BUMPER_CAMERA_PITCH=-1.0),
                     CONTROLS=dict(FFMULT=P.get('ff', 3.4), STEER_ASSIST=1, STEER_LOCK=P['lock'], STEER_RATIO=-P['steer_ratio'], LINEAR_STEER_ROD_RATIO=1 / rack_gain()), FUEL=dict(CONSUMPTION=.0008, FUEL=P['fuel'], MAX_FUEL=P['fuel_max']), FUELTANK=dict(POSITION=c((0, .30, -.72))), RIDE=dict(PICKUP_FRONT_HEIGHT=.150 - h, PICKUP_REAR_HEIGHT=.150 - h),
                     PIT_STOP=dict(TYRE_CHANGE_TIME_SEC=10, FUEL_LITER_TIME_SEC=.6, BODY_REPAIR_TIME_SEC=20, ENGINE_REPAIR_TIME_SEC=2, SUSP_REPAIR_TIME_SEC=30)))
    # NON_LINEARITY must stay 0: with .1 the game made an engine brake more than ten times the 15 Nm (revs fell 7700 -> 1800 in 0.25 s, front wheels dragged at every shift; found 2026-12-25)
    # without this file the game thinks a lap needs 0.04 L, gives computer drivers that little and they all go to the pits on lap 1 (measured use at race pace 0.20 L per lap; found 2026-12-25)
    w('fuel_cons.ini', ini(FUEL_EVAL=dict(KM_PER_LITER=4.6)))
    w('engine.ini', ini(HEADER=dict(VERSION=1, POWER_CURVE='power.lut', COAST_CURVE='FROM_COAST_REF'), ENGINE_DATA=dict(ALTITUDE_SENSITIVITY=.1, INERTIA=.075, LIMITER=8000, LIMITER_HZ=30, MINIMUM=850), COAST_REF=dict(RPM=7200, TORQUE=15, NON_LINEARITY=0), COAST_DATA=dict(COAST0=0, COAST1=0, COAST=.0000015), COAST_CURVE=dict(FILENAME='coast.lut'), DAMAGE=dict(TURBO_BOOST_THRESHOLD=1.4, TURBO_DAMAGE_K=5, RPM_THRESHOLD=8700, RPM_DAMAGE_K=1), THROTTLE_RESPONSE=dict(RPM_REFERENCE=6500, LUT='throttle.lut')))
    w('power.lut', lut(engine())); w('coast.lut', lut([(0, 0), (8000, 15)])); w('throttle.lut', lut([(0, 0), (10, 13), (20, 26), (30, 39), (40, 51), (50, 62), (60, 72), (70, 81), (80, 89), (90, 95), (100, 100)]))
    w('drivetrain.ini', ini(HEADER=dict(VERSION=3), TRACTION=dict(TYPE='FWD'), GEARS=dict(COUNT=5, GEAR_R=-P['rev'], **{'GEAR_%d' % (i + 1): g for i, g in enumerate(P['gears'])}, FINAL=round(P['final'] * P['roll_game'] / P['roll_real'], 3)), DIFFERENTIAL=dict(POWER=.02, COAST=.02, PRELOAD=6), GEARBOX=dict(CHANGE_UP_TIME=260, CHANGE_DN_TIME=280, AUTO_CUTOFF_TIME=200, SUPPORTS_SHIFTER=1, VALID_SHIFT_RPM_WINDOW=900, CONTROLS_WINDOW_GAIN=.5, INERTIA=.012), CLUTCH=dict(MAX_TORQUE=130),
                            AUTOCLUTCH=dict(UPSHIFT_PROFILE='NONE', DOWNSHIFT_PROFILE='DOWNSHIFT_PROFILE', USE_ON_CHANGES=1, MIN_RPM=1200, MAX_RPM=2200, FORCED_ON=0), DOWNSHIFT_PROFILE=dict(POINT_0=50, POINT_1=250, POINT_2=600), AUTOBLIP=dict(ELECTRONIC=0, POINT_0=20, POINT_1=180, POINT_2=230, LEVEL=.8), DAMAGE=dict(RPM_WINDOW_K=100), AUTO_SHIFTER=dict(UP=7750, DOWN=4300, SLIP_THRESHOLD=.95, GAS_CUTOFF_TIME=.26)))
    S = {k: tuple(float(q) for q in v) for k, v in STRUT.items()}; B = {k: tuple(float(q) for q in v) for k, v in beam().items()}
    # the tender going flat: BUMP_STOP_RATE works from PACKER_RANGE on (travel + ROD_LENGTH). BUMPSTOP_UP is a fixed hard stop in the game (measured about 500 N/mm, 2026-12-25), so it only marks the end of the travel
    w('suspensions.ini', ini(HEADER=dict(VERSION=1), BASIC=dict(WHEELBASE=P['wheelbase'], CG_LOCATION=P['cg_front']), ARB=dict(FRONT=P['arb_f'], REAR=P['arb_r']),
        FRONT=dict(TYPE='STRUT', BASEY=P['r_f'] - h, TRACK=P['track_f'], ROD_LENGTH=rod_f, HUB_MASS=P['hub_f'], RIM_OFFSET=0, STRUT_CAR=S['car'], STRUT_TYRE=S['tyre'], WBCAR_BOTTOM_FRONT=S['bf'], WBCAR_BOTTOM_REAR=S['br'], WBTYRE_BOTTOM=S['bt'], WBCAR_STEER=S['sc'], WBTYRE_STEER=S['st'], TOE_OUT=P['toe_f'] / rack_gain(), STATIC_CAMBER=P['camber_f'], SPRING_RATE=kf, PROGRESSIVE_SPRING_RATE=0, BUMP_STOP_RATE=k2, BUMPSTOP_UP=round((P['flat'] / P['k_tender'] + P['main_max'] - rod_f) / mr, 4), BUMPSTOP_DN=.055, PACKER_RANGE=rod_f + gap / mr, DAMP_BUMP=2200, DAMP_FAST_BUMP=1500, DAMP_FAST_BUMPTHRESHOLD=.10, DAMP_REBOUND=4200, DAMP_FAST_REBOUND=2800, DAMP_FAST_REBOUNDTHRESHOLD=.12),
        REAR=dict(TYPE='DWB', BASEY=P['r_r'] - h, TRACK=P['track_r'], ROD_LENGTH=rod_r, HUB_MASS=P['hub_r'] / 2, RIM_OFFSET=0, WBCAR_TOP_FRONT=B['tf'], WBCAR_TOP_REAR=B['tr'], WBCAR_BOTTOM_FRONT=B['bf'], WBCAR_BOTTOM_REAR=B['br'], WBTYRE_TOP=B['tt'], WBTYRE_BOTTOM=B['bt'], WBCAR_STEER=B['sc'], WBTYRE_STEER=B['st'], TOE_OUT=P['toe_r'], STATIC_CAMBER=P['camber_r'], SPRING_RATE=P['k_r'], PROGRESSIVE_SPRING_RATE=0, BUMP_STOP_RATE=50000, BUMPSTOP_UP=.060, BUMPSTOP_DN=.060, PACKER_RANGE=.130, DAMP_BUMP=1600, DAMP_FAST_BUMP=1100, DAMP_FAST_BUMPTHRESHOLD=.10, DAMP_REBOUND=3200, DAMP_FAST_REBOUND=2100, DAMP_FAST_REBOUNDTHRESHOLD=.12),
        GRAPHICS_OFFSETS={k: 0 for k in ('WHEEL_LF', 'SUSP_LF', 'WHEEL_RF', 'SUSP_RF', 'WHEEL_LR', 'SUSP_LR', 'WHEEL_RR', 'SUSP_RR')}, DAMAGE=dict(MIN_VELOCITY=40, GAIN=.0004, MAX_DAMAGE=.05, DEBUG_LOG=0)))
    # three sets: as on the car now | weaker road tyres | the front tyre's grip on the rear axle too (sizes stay the same in the game)
    sets = [('Semislicks 175/50R13 + 165/55R15', 'SM', P['mu_f'], P['mu_r']), ('Street', 'ST', P['mu_f'] - .16, P['mu_r'] - .08), ('Semislicks front and rear', 'SM2', P['mu_f'], P['mu_f'])]; T = {}
    for i, (n, sh, mf, mr_) in enumerate(sets): T.update(tyre(1, n, sh, mf, 'wear.lut', i)); T.update(tyre(0, n, sh, mr_, 'wear.lut', i)); T.update(thermal(1, i)); T.update(thermal(0, i))
    w('tyres.ini', ini(HEADER=dict(VERSION=10), COMPOUND_DEFAULT=dict(INDEX=0), **T))
    w('wear.lut', lut([(0, 98), (.5, 100), (3, 100), (10, 99), (25, 97.5), (50, 95), (100, 90)])); w('tcurve.lut', lut([(0, .93), (20, .955), (40, .98), (60, .995), (75, 1), (95, 1), (110, .985), (130, .955), (160, .91), (220, .85)]))
    w('brakes.ini', ini(HEADER=dict(VERSION=1), DATA=dict(MAX_TORQUE=P['brake_f'] + P['brake_r'], FRONT_SHARE=round(P['brake_f'] / (P['brake_f'] + P['brake_r']), 4), HANDBRAKE_TORQUE=900, COCKPIT_ADJUSTABLE=0, ADJUST_STEP=0)))
    Z = lambda **k: dict(ZONE_FRONT_CL=0, ZONE_FRONT_CD=k.get('f', 0), ZONE_REAR_CL=0, ZONE_REAR_CD=k.get('r', 0), ZONE_LEFT_CL=0, ZONE_LEFT_CD=0, ZONE_RIGHT_CL=0, ZONE_RIGHT_CD=0)
    w('aero.ini', ini(HEADER=dict(VERSION=2), WING_0=dict(NAME='BODY', CHORD=1.30, SPAN=1.475, POSITION=(0, .12, 0), LUT_AOA_CL='wing_body_AOA_CL.lut', LUT_GH_CL='', CL_GAIN=1, LUT_AOA_CD='wing_body_AOA_CD.lut', LUT_GH_CD='', CD_GAIN=1, ANGLE=0, **Z(f=.002, r=.002)), WING_1=dict(NAME='REAR_LIFT', CHORD=1, SPAN=1, POSITION=(0, .75, -1.35), LUT_AOA_CL='wing_rear_AOA_CL.lut', LUT_GH_CL='', CL_GAIN=1, LUT_AOA_CD='wing_rear_AOA_CD.lut', LUT_GH_CD='', CD_GAIN=1, ANGLE=0, **Z())))
    w('wing_body_AOA_CL.lut', lut([(-10, -.02), (0, -.02), (10, -.02)])); w('wing_body_AOA_CD.lut', lut([(-30, .5), (-10, .35), (0, .3285), (10, .35), (30, .5)])); w('wing_rear_AOA_CL.lut', lut([(-10, -.10), (0, -.08), (10, -.06)])); w('wing_rear_AOA_CD.lut', lut([(-10, 0), (0, 0), (10, 0)]))
    w('ai.ini', ini(GEARS=dict(UP=7750, DOWN=3100, SLIP_THRESHOLD=.98, GAS_CUTOFF_TIME=.26), PEDALS=dict(GASGAIN=2.0, BRAKE_HINT=1.0, TRAIL_HINT=.4), STEER=dict(STEER_GAIN=2.0), LOOKAHEAD=dict(BASE=21, SPEED_GAIN=.8, GAS_BRAKE_LOOKAHEAD=0), ULTRA_GRIP=dict(VALUE=1.2), PHYSICS_HINTS=dict(AERO_HINT=1)))
    E = lambda s: dict(SLIP_RATIO_LIMIT=s, CURVE='', PRESENT=0, ACTIVE=0, RATE_HZ=80); w('electronics.ini', ini(ABS=E(.12), TRACTION_CONTROL=dict(E(.12), MIN_SPEED_KMH=20)))
    # places in cameras.ini, dash_cam.ini, DRIVEREYES and MIRROR_POSITION are model coordinates; only the bonnet and bumper cameras count from the centre of gravity (seen in the game and in the stock cars, 26 Dec 2026)
    # F6 cameras: 1 = the real in-cabin recorder (place, direction and lean measured from the April video with the lens checked against far scenery, 27 Dec 2026; solved again with the corrected cabin, 29 Dec 2026), 2 over the shoulder, 3 = the real front recorder: its lens (interior.LENS) hangs behind the glass in front of the inside mirror and looks 14.4 deg down and 4.4 deg to the right, 4 front wheel, 5 rear wheel seen from the front, 6 the driver from the dashboard. (place, looks at, height of the picture in degrees, sound from outside, lean: which way is up)
    lens = np.array(look.get('lens', LENS), float); cam = [((.0398, 1.1714, -.2642), (.0921, .8293, .6740), 78, 0, (.0788, .9380, .3376)), ((.13, 1.235, -.47), (-.21, .82, .50), 62, 0), (tuple(lens), tuple(lens + (-.0743, -.2487, .9657)), 60, 0), ((.95, .55, -.5), (.90, .50, .5), 60, 1), ((.95, .62, .35), (.95, .54, -.65), 60, 1), ((.03, 1.090, .565), (-.27, .98, -.20), 62, 0)]
    def camsec(p, to, fov, snd, up=(0, 1., 0)): f = np.array(to, float) - p; f /= np.linalg.norm(f); rgt = np.cross(up, f); rgt /= np.linalg.norm(rgt); return dict(POSITION=tuple(p), FORWARD=tuple(f), UP=tuple(np.cross(f, rgt)), FOV=fov, EXPOSURE=40 if snd else 27, EXTERNAL_SOUND=snd)
    w('cameras.ini', ini(**{'CAMERA_%d' % i: camsec(*q) for i, q in enumerate(cam)})); w('dash_cam.ini', ini(DASH_CAM=dict(POS=(look['eyes'][0], 1.100, .449), EXP=27)))
    w('colliders.ini', ini(COLLIDER_0=dict(CENTRE=(0, .115 - h, .02 - zcg), SIZE=(1.1, .02, 2.0)))); w('escmode.ini', ini(SETTINGS=dict(POSITION=(0, 1.4, 3.6), FOV=60))); w('flames.ini', ini(HEADER=dict(EDIT_MODE=0, INTENSITY=0))); w('wing_animations.ini', '')
    w('ambient_shadows.ini', ini(SETTINGS=dict(WIDTH=look.get('shadow', (.92, 1.95))[0], LENGTH=look.get('shadow', (.92, 1.95))[1]))); w('lods.ini', ini(COCKPIT_HR=dict(DISTANCE_SWITCH=8), **{'LOD_%d' % i: dict(FILE=f, IN=a_, OUT=b_) for i, (f, a_, b_) in enumerate(look['lods'])}))
    w('mirrors.ini', ini(**{'MIRROR_%d' % i: dict(NAME=q) for i, q in enumerate(look['mirrors'])})); w('lights.ini', ini(HEADER=dict(VERSION=3), **look['lights'])); w('analog_instruments.ini', ini(**look['gauges'])); w('digital_instruments.ini', ini(**look.get('leds', {}))); w('driver3d.ini', ini(**look['driver3d'])); w('blurred_objects.ini', ini(**look['blur']))
    w('sounds.ini', ini(ENGINE=dict(POSITION='front'), SKIDS=dict(ENTRY_POINT=.45, MIX_VOLUME=.5, PITCH_BASE=.6, PITCH_GAIN=.25, DISTANCE_SCALE=30), WIND=dict(SPEED_GAIN_0=.0062, SPEED_GAIN_1=.000025, VOLUME_GAIN=.98, PITCH_REFERENCE=95, PITCH_GAIN=.58, DISTANCE_SCALE=9), TYRE_ROLLING=dict(SPEED_GAIN_0=0, SPEED_GAIN_1=.000035, VOLUME_GAIN=.95, PITCH_REFERENCE=105, PITCH_GAIN=.45, DISTANCE_SCALE=14), BACKFIRE=dict(MAXGAS=.0, MINRPM=20000, MAXRPM=20001, TRIGGERGAS=1.1, VOLUME_IN=0, VOLUME_OUT=0, VOLUME_SCALE_OUT=1), BODY_WORK=dict(MIN=.03, GAIN=.35)))
    w('damage.ini', ini(SCRATCHES=dict(MIN_SPEED=0, MAX_SPEED=20), OSCILLATIONS=dict(ENABLED=0), DAMAGE=dict(INITIAL_LEVEL=20)))
    st = {'DISPLAY_METHOD': dict(SHOW_CLICKS=0)}
    def item(sec, tab, name, lo, hi, step, x, y, clicks=0, help_=None): st[sec] = dict(SHOW_CLICKS=clicks, TAB=tab, NAME=name, MIN=lo, MAX=hi, STEP=step, POS_X=x, POS_Y=y, HELP=help_ or 'HELP_' + sec)
    item('FUEL', 'GENERIC', 'Fuel', 3, int(P['fuel_max']), 1, .5, 0, help_='HELP_FUEL'); item('FRONT_BIAS', 'GENERIC', 'Brake Bias', 65, 95, 1, .5, 1, help_='HELP_FRONT_BIAS'); item('BRAKE_POWER_MULT', 'GENERIC', 'Brake Power', 60, 100, 5, .5, 2)
    for w_, x, y in (('LF', 0, 0), ('RF', 1, 0), ('LR', 0, 1), ('RR', 1, 1)): item('PRESSURE_' + w_, 'TYRES', 'Pressure ' + w_, 20, 45, 1, x, y * 2 + 2, help_='HELP_%s_PRESSURE' % w_)
    for w_, x, y in (('LF', 0, 0), ('RF', 1, 0), ('LR', 0, 1), ('RR', 1, 1)):
        rod = int(round(rod_r * 1e4)); lo, hi, st_ = (ROD_F[0], ROD_F[0] + 55 * ROD_F[1], ROD_F[1]) if y == 0 else (rod - 300, rod + 300, 10); q = (10, 120, 1) if y == 0 else (23, 101, 2)
        item('SPRING_RATE_' + w_, 'SUSPENSION', 'Spring ' + w_, *q, x, y * 4 + 1, help_='HELP_%s_WHEELRATE' % w_); item('ROD_LENGTH_' + w_, 'SUSPENSION', 'Height ' + w_, lo, hi, st_, x, y * 4 + 2, clicks=2, help_='HELP_%s_RODLENGTH' % w_)   # unit 0.1 mm
        if y == 0: item('PACKER_RANGE_' + w_, 'SUSPENSION', 'Packer ' + w_, 20, 120, 1, x, 3); item('BUMP_STOP_RATE_' + w_, 'SUSPENSION', 'Packer Rate ' + w_, 10, 500, 1, x, 4)          # see front_sets
        for q, (nm, lo, hi) in enumerate((('DAMP_BUMP', 800, 5000), ('DAMP_REBOUND', 1200, 8000))): item('%s_%s' % (nm, w_), 'DAMPERS', '%s %s' % (nm.split('_')[1].title(), w_), lo, hi, 100, x, y * 3 + q + 1, help_='HELP_%s_%s' % (w_, 'BUMP' if q == 0 else 'REBOUND'))
        item('CAMBER_' + w_, 'ALIGNMENT', 'Camber ' + w_, -5, .5, 1, x, y * 2 + 1, help_='HELP_%s_CAMBER' % w_); item('TOE_OUT_' + w_, 'ALIGNMENT', 'Toe ' + w_, -100, 100, 10, x, y * 2 + 2, clicks=2, help_='HELP_%s_TOE' % w_)
    item('ARB_FRONT', 'SUSPENSION', 'ARB Front', 0, 30000, 1000, .5, 0, help_='HELP_FRONT_ARB'); item('ARB_REAR', 'SUSPENSION', 'ARB Rear', 0, 30000, 1000, .5, 7, help_='HELP_REAR_ARB')
    w('setup.ini', ini(**st))
    return dict(zcg=zcg, h=h)


if __name__ == '__main__': summary()
