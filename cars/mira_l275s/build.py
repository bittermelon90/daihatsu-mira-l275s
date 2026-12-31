"""build.py [--bake] [--install] : makes the whole car folder build/<physics.NAME> again (one command).
--bake   also lets Blender work out the soft shade pictures again (needed after changes of the shape; about 3 minutes)
--install copies the folder into the game (with the sound that is only for this PC)"""
import sys, os, json, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE / 'tools')]
import numpy as np
import kn5car as K, physics as PH, body, wheels, textures as TX, shape, interior as I
from meshkit import *
OUT = HERE / 'build' / PH.NAME; TEX = TX.TEX; BAKED = HERE / 'baked'
REFL = lambda c, e, m, **k: dict(fresnelC=c, fresnelEXP=e, fresnelMaxLevel=m, **k)


def M(name, shader, tex, blend=0, depth=0, **p):
    slots = K.SH[shader][1]; t = dict(txDiffuse=tex) if isinstance(tex, str) else dict(tex)
    for s in slots: t.setdefault(s, 'flat_nm.dds' if 'Normal' in s else t['txDiffuse'])
    return dict(name=name, shader=shader, tex=t, props=p, blend=blend, depth=depth)


def materials():
    P = dict(ksAmbient=.42, ksDiffuse=.46, ksSpecular=1., ksSpecularEXP=50, **REFL(.07, 3.2, .65, isAdditive=2), useDetail=1, detailUVMultiplier=20, sunSpecular=12, sunSpecularEXP=1500)
    pl = lambda n, t, a=.30, d=.32, s=.10, e=12, **k: M(n, 'ksPerPixelReflection', t, ksAmbient=a, ksDiffuse=d, ksSpecular=s, ksSpecularEXP=e, **{**REFL(.02, 4., .10), **k})
    pm = lambda n, ao, maps, col: M(n, 'ksPerPixelMultiMap', dict(txDiffuse=ao, txNormal='flat_nm.dds', txMaps=maps, txDetail=col), **P); big, small = ('paint_ao.dds', 'paint_maps.dds'), ('white0.dds', 'white0.dds'); BODY, DOOR, BUMP = TX.COLOURS
    ty = lambda k: M('Tyre_' + k.upper(), 'ksTyres', dict(txDiffuse='tyre_%s_d.dds' % k, txNormal='tyre_%s_nm.dds' % k, txDirty='tyre_dirty.dds', txBlur='tyre_%s_blur.dds' % k, txNormalBlur='tyre_%s_blur_nm.dds' % k), ksAmbient=.24, ksDiffuse=.40, ksSpecular=.1, ksSpecularEXP=5)
    gl = lambda n, t: M(n, 'ksPerPixelReflection', t, 1, 0, ksAmbient=.1, ksDiffuse=.1, ksSpecular=5., ksSpecularEXP=400, **REFL(.10, 2.8, .65))
    return [pm('Paint', *big, BODY), pm('Paint_Door', *big, DOOR), pm('Paint_Bump', *big, BUMP), pm('Paint_Small', *small, BODY), pm('Paint_Small_Door', *small, DOOR),
            pl('Black', 'black.dds'), pl('Trim', 'trim.dds', s=.25, e=25, **REFL(.03, 4., .18)), pl('Seal', 'seal.dds', s=1.5, e=120, **REFL(.05, 3.5, .40)), pl('Mesh', 'hexmesh.dds'), pl('Net', 'net.dds', s=.2, e=20, **REFL(.03, 4., .15)), pl('Radiator', 'radiator.dds'), pl('Orange', 'orange.dds', .4, .4, 1., 120, **REFL(.08, 3., .4)), pl('Plate', 'plate.dds', .40, .42, .3, 40, **REFL(.03, 4., .15)), pl('Pipe', 'pipe.dds', .30, .32, .5, 25, **REFL(.10, 3., .30)), pl('Stop', 'stop.dds', .45, .45, 2., 220, **REFL(.08, 3., .45)),
            pl('Chrome', 'chrome.dds', .22, .22, 1.5, 120, **REFL(.55, 2., .85)), pl('Bowl', 'chrome.dds', .24, .24, 2.0, 160, **REFL(.60, 2., .90)), pl('Bowl_Lit', 'bowl.dds', .34, .36, 2.0, 160, **REFL(.50, 2., .85)), pl('Lamp_Pos', 'bowl.dds', .50, .50, 1.5, 120, **REFL(.15, 3., .40)), pl('Lamp_Rim', 'lamp_rim.dds', .36, .34, .6, 60, **REFL(.06, 3., .30)), pl('Bucket', 'bucket.dds', .26, .28, .8, 60, **REFL(.20, 2., .42)), pl('Bulb', 'bulb.dds', .5, .5, 1., 80, **REFL(.1, 3., .3)), *[pl(n, 'tail.dds', .42, .44, 2., 220, **REFL(.08, 3., .45)) for n in ('Tail', 'Tail_Red', 'Tail_Clear')],
            ty('f'), ty('r'), pl('Rim_F', 'rim_f.dds', .30, .34, .4, 30, **REFL(.03, 3., .15)), pl('Rim_R', 'rim_r.dds', .24, .30, .8, 50, **REFL(.07, 3., .35)), pl('Polish', 'polish.dds', .22, .25, 1.2, 80, **REFL(.45, 2., .75)), pl('Red', 'red.dds', .36, .40, .8, 60, **REFL(.05, 3., .3)), pl('Nut', 'hub.dds', .28, .30, .8, 40, **REFL(.15, 3., .4)), pl('Rim_In', 'rim_in.dds'), *[M(n, 'ksPerPixelReflection', t, 1, 0, ksAmbient=.26, ksDiffuse=.32, ksSpecular=.3, ksSpecularEXP=30, **REFL(.04, 3., .2)) for n, t in (('Rim_F_Blur', 'rim_f_blur.dds'), ('Rim_R_Blur', 'rim_r_blur.dds'))],
            M('Disc', 'ksBrakeDisc', dict(txDiffuse='disc.dds', txNormal='flat_nm.dds', txGlow='disc_glow.dds', txBlur='disc.dds', txNormalBlur='flat_nm.dds'), ksAmbient=.30, ksDiffuse=.35, ksSpecular=.4, ksSpecularEXP=20), pl('Hub', 'hub.dds'), pl('Caliper', 'caliper.dds'),
            gl('Glass', 'glass.dds'), gl('Glass_Front', 'glass_front.dds'), gl('Glass_Rear', 'glass_rear.dds'), M('Visor', 'ksPerPixelReflection', 'visor.dds', 1, 0, ksAmbient=.18, ksDiffuse=.20, ksSpecular=2., ksSpecularEXP=160, **REFL(.06, 3., .40)), M('Lens', 'ksPerPixelReflection', 'lens.dds', 1, 0, ksAmbient=.25, ksDiffuse=.25, ksSpecular=4., ksSpecularEXP=300, **REFL(.06, 3., .55)),
            M('Mirror', 'ksPerPixelReflection', 'chrome.dds', ksAmbient=.5, ksDiffuse=.5, ksSpecular=0., ksSpecularEXP=20, **REFL(0., 1., 0.)),
            pl('Dial_Speed', 'speed.dds', .70, .45, .0, 10, ksEmissive=.10, **REFL(.01, 4., .05)), pl('Dial_Rpm', 'rpm.dds', .60, .45, .0, 10, **REFL(.01, 4., .05)), pl('Needle', 'needle.dds', .80, .55, .0, 10, ksEmissive=.12, **REFL(0., 4., 0.)), pl('Cap', 'cap.dds', .42, .40, .5, 30, **REFL(.03, 4., .15)), pl('Needle_Red', 'needle_red.dds', .80, .55, .0, 10, ksEmissive=.12, **REFL(0., 4., 0.)), pl('Shift_G', 'lamp.dds', .45, .40, .0, 10, **REFL(.01, 4., .05)), pl('Shift_R', 'lamp.dds', .45, .40, .0, 10, **REFL(.01, 4., .05)), pl('Tpms', 'tpms.dds', .46, .32, .80, 160, **REFL(.05, 3., .45))]


def mesh(name, V, N, UV, T, mat, **k): return dict(name=name, v=V, n=N, uv=UV, t=T, mat=mat, **k)


def join(L):
    o, V, N, U, T = 0, [], [], [], []
    for v, n, u, t in L: V.append(v); N.append(n); U.append(u); T.append(np.asarray(t) + o); o += len(v)
    return np.concatenate(V), np.concatenate(N), np.concatenate(U), np.concatenate(T)


def turn(L): return [(v * (-1, 1, -1), n * (-1, 1, -1), u, t) for v, n, u, t in L]


def flip(L): return [(v * (-1, 1, 1), n * (-1, 1, 1), u, np.asarray(t)[:, ::-1]) for v, n, u, t in L]


EXT = dict(paint='Paint', paint_door='Paint_Door', paint_bump='Paint_Bump', handle='Paint_Small', handle_door='Paint_Small_Door', mirror_shell='Trim', black='Black', inner='Black', trim='Trim', seal='Seal', gap='Black', mesh='Mesh', net='Net', radiator='Radiator', orange='Orange', chrome='Chrome', bucket='Bucket', bulb='Bulb', bowl='Bowl_Lit', mirr='Bowl', pos='Lamp_Pos', lamp_rim='Lamp_Rim', plate='Plate', stop='Stop', pipe='Pipe', tail='Tail', tail_r='Tail_Red', tail_c='Tail_Clear', glass='Glass', glass_front='Glass_Front', glass_rear='Glass_Rear', visor='Visor', lens='Lens')
CLEAR = {'glass', 'glass_front', 'glass_rear', 'visor', 'lens'}


def car(o):
    root = K.node('MIRA'); B = K.node('BODY'); C = K.node('GLASS'); root['ch'] += [B, C]
    for n, L in o.items(): (C if n in CLEAR else B)['ch'].append(mesh('EXT_' + n.upper(), *join(L), EXT[n], transparent=n in CLEAR, shadow=n not in CLEAR))
    for i, s in enumerate((1, -1)): g, t = o.mirror_glass; g = g * (s, 1, 1); t = t if s > 0 else t[:, ::-1]; v, n, t2 = body.fnorm(g, t); B['ch'].append(mesh('MIRROR_' + 'LR'[i], v, n, mirror_uv(v, i), t2, 'Mirror'))
    bf, br, cal, st = wheels.brakes(); MW = dict(rim_in='Rim_In', nut='Nut', polish='Polish', red='Red'); two = dict(F=wheels.wheel_front(), R=wheels.wheel_rear())
    for s, x, z in (('LF', PH.P['track_f'] / 2, 1.245), ('RF', -PH.P['track_f'] / 2, 1.245), ('LR', PH.P['track_r'] / 2, -1.245), ('RR', -PH.P['track_r'] / 2, -1.245)):
        w, r = two[s[1]], wheels.TYRES[s[1].lower()]['hub']; f = (lambda L: L) if s[0] == 'L' else turn; g = (lambda L: L) if s[0] == 'L' else flip; W = K.node('WHEEL_' + s, K.T(x, r, z), [K.node('TYRE_' + s, ch=[mesh('TYRE_%s_SUB0' % s, *join(f(w['tyre'])), 'Tyre_' + s[1])]), K.node('RIM_' + s, ch=[mesh('RIM_%s_SUB%d' % (s, i), *join(f(w[k])), MW.get(k, 'Rim_' + s[1])) for i, k in enumerate(q for q in ('rim', 'rim_in', 'nut', 'polish', 'red') if q in w)]), K.node('RIM_BLUR_' + s, ch=[mesh('RIM_BLUR_%s_SUB0' % s, *join(f(w['rim_blur'])), 'Rim_%s_Blur' % s[1], transparent=True, shadow=False), mesh('RIM_BLUR_%s_SUB1' % s, *join(f(w['rim_in'])), 'Rim_In')])])
        root['ch'] += [W, K.node('SUSP_' + s, K.T(x, r, z), [mesh('CALIPER_' + s, *join(g(cal['caliper'])), 'Caliper'), mesh('STRUT_' + s, *join(g(st['strut'])), 'Black')] if s[1] == 'F' else []), K.node('DISC_' + s, K.T(x, r, z), [mesh('DISC_%s_SUB0' % s, *join(f(bf['disc'])), 'Disc'), mesh('DISC_%s_SUB1' % s, *join(f(bf['hub'])), 'Hub')] if s[1] == 'F' else [mesh('DISC_%s_SUB0' % s, *join(f(br['hub'])), 'Hub')])]
    return root


def mirror_uv(v, i):
    """the game draws one wide picture (u from the right side of the car to the left side, v = 0 at the top) for all mirrors; every mirror shows its part of it"""
    x = v[:, 0]; y = v[:, 1]; k = (x - x.min()) / np.ptp(x); w = (y.max() - y) / np.ptp(y); a, b = ((.500, .860), (.140, .500), (.010, .990))[i]; return np.c_[a + (b - a) * k, .10 + .80 * w if i == 2 else .02 + .96 * w]


def collider():
    V, T = shape.raw_mesh(.24); V[:, 1] = V[:, 1].clip(.20, None); V, T = merge([(V, T), mirror(V, T)]); v, n, t = body.fnorm(V, T); return K.node('collider.fbx', ch=[K.node('COLLIDER', ch=[mesh('COLLIDER', v, n, n[:, :2], t, 'Trim')])])


# how the kinds of surfaces of the cabin shine: ambient, diffuse, specular, exponent, reflection (C, EXP, max), strength of the tiled relief
KIND = dict(soft=(.58, .40, .16, 14, .02, 4., .05, 1.), hard=(.58, .40, .14, 16, .02, 4., .05, .9), sat=(.58, .38, .22, 26, .03, 4., .10, .5), cloth=(.60, .42, .02, 5, 0., 5., .0, 1.), felt=(.62, .42, .01, 4, 0., 5., .0, 1.), skin=(.54, .38, .24, 20, .025, 4., .09, 1.), metal=(.50, .34, .50, 40, .10, 3., .28, .4), gloss=(.46, .32, .80, 160, .05, 3., .45, 0.))
STEPS = (1., .6, .35)                                                       # sharpness classes of the grained surfaces in the common picture
FAR = 'Cab_Far'; ZERO_100 = '16.3s 0-100'; BOOT = 'Cab_Boot'                                            # BOOT: leather round the gear lever, bends with it


def cab_group(p): k = I.COL[p['c']][1]; return (k, min(STEPS, key=lambda q: abs(np.log(q / p['d']))) if k in ('soft', 'hard', 'cloth', 'felt', 'skin', 'metal') else 1.)
cab_name = lambda g: 'Cab_%s_%d' % (g[0].capitalize(), round(g[1] * 100))


def cabin_materials(groups, scale, tiles):
    """one material for every kind of surface; the tiled grain gets its real size from the sharpness of the part in the common picture"""
    import cabpaint as CP; L = []
    for g in groups:
        a, d, s, e, c, x, m, nb = KIND[g[0]]; L.append(M(cab_name(g), 'ksPerPixelMultiMap_NMDetail', dict(txDiffuse='cabin.dds', txNormal='cabin_nm.dds', txMaps='maps1.dds', txDetail='g_%s.dds' % g[0], txNormalDetail='g_%s_nm.dds' % g[0]), ksAmbient=a, ksDiffuse=d, ksSpecular=s, ksSpecularEXP=e, **REFL(c, x, m, isAdditive=0), useDetail=1, detailUVMultiplier=round(CP.SIZE / (scale * g[1]) / tiles[g[0]], 2), detailNormalBlend=nb))
    a, d, s, e, c, x, m, nb = KIND['skin']; L.append(M(BOOT, 'ksSkinnedMesh', dict(txDiffuse='cabin.dds', txNormal='cabin_nm.dds', txMaps='maps1.dds', txDetail='g_skin.dds'), ksAmbient=a, ksDiffuse=d, ksSpecular=s, ksSpecularEXP=e, **REFL(c, x, m, isAdditive=0), useDetail=1, detailUVMultiplier=round(CP.SIZE / scale / tiles['skin'], 2)))
    return L + [M(FAR, 'ksPerPixelReflection', 'cabin_lo.dds', ksAmbient=.58, ksDiffuse=.40, ksSpecular=.1, ksSpecularEXP=12, **REFL(.02, 4., .05))]


def cabin_light(shape):
    """soft light of the cabin from baked/cabin_light.npz: 0 .. 1"""
    import cv2; f = BAKED / 'cabin_light.npz'
    if not f.exists(): print('no light for the cabin: run with --bake'); return np.ones(shape, np.float32)
    Z = np.load(f); L = np.float32(Z['light']) / 50000; N = np.float32(Z['near']) / 255; m = np.float32(N > .002); g = lambda a, q: cv2.GaussianBlur(a * m, (0, 0), q) / np.maximum(cv2.GaussianBlur(m, (0, 0), q), 1e-3); L = np.where(m > 0, g(L, 1.3), L); N = np.where(m > 0, g(N, .8), N)
    s = (.30 + .70 * np.clip(L / .40, 0, 1) ** .55) * (.45 + .55 * N); return cv2.resize(s, shape[::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)


SHIFT = 7600          # shift point set in the added rev counter of the real car (read in the in-cabin videos: green lamp from 6600, both red lamps blink 8 times a second from 7600)


def cabin(root, s, o, bake=False):
    """dashboard, seats, trims, steering wheel, gear lever, instruments and mirrors"""
    import cv2, cabkit as CK, cabpaint as CP, dds, driver
    C = I.build(s); driver.belts(C); scale = CK.pack(C.P, CP.SIZE); col, h = CP.paint(C.P, I.COL, scale); D = I.dials()
    if bake:
        P2 = PH.P; tw = {}
        for nm, W, x, z, q_ in (('lf', wheels.wheel_front(), P2['track_f'] / 2, 1.245, 'f'), ('lr', wheels.wheel_rear(), P2['track_r'] / 2, -1.245, 'r')):
            for sg in (1, -1): tw[nm + str(sg)] = [((v if sg > 0 else v * (-1, 1, -1)) + (sg * x, wheels.TYRES[q_]['hub'], z), q if sg > 0 else q * (-1, 1, -1), u, t) for k in ('tyre', 'rim', 'rim_in') for v, q, u, t in W[k]]
        import bake as BK; BK.run(o, C.P, col, tw)
    a = col * cabin_light(col.shape[:2])[..., None]; TX.save('cabin.dds', np.dstack([a, np.zeros(a.shape[:2], np.float32)])); TX.save('cabin_lo.dds', cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_AREA)); dds.write_plain(TX.TEX / 'cabin_nm.dds', CP.relief(h)); tiles = CP.write_grains()
    R, HR, LR = I.steer_matrix(), K.node('COCKPIT_HR'), K.node('COCKPIT_LR'); root['ch'] += [HR, LR]; groups = sorted({cab_group(p) for p in C.P}); piv = {'wheel': (I.STEER, R), 'lever': (I.PIVOT, np.eye(3))}
    def put(nd, name, P, own=None):                                            # one mesh for every kind of surface
        at, B = piv.get(own, (np.zeros(3), np.eye(3)))
        for g in groups:
            L = [((p['v'] - at) @ B.T, p['n'] @ B.T, p['uv'], p['t']) for p in P if cab_group(p) == g]
            if L: nd['ch'] += [mesh('%s_%s%d' % (name, cab_name(g)[4:].upper(), i), v, n, u, t, cab_name(g)) for i, (v, n, u, t) in enumerate(split(join(L)))]
        return nd
    for nd, tag, P in ((HR, 'HR', C.P), (LR, 'LR', [p for p in C.P if p['lr']])):
        put(nd, 'COCKPIT_' + tag, [p for p in P if p['g'] == 'body' or (tag == 'LR' and p['g'] in ('lever', 'boot'))]); nd['ch'].append(put(K.node('STEER_' + tag, K.T(*I.STEER, R)), 'STEER_' + tag, [p for p in P if p['g'] == 'wheel'], 'wheel'))
    HR['ch'].append(put(K.node('SHIFTER', K.T(*I.PIVOT)), 'SHIFTER', [p for p in C.P if p['g'] == 'lever'], 'lever')); L = join([(p['v'], p['n'], p['uv'], p['t']) for p in C.P if p['g'] == 'boot']); w = I.boot_weight(L[0]); HR['ch'] += [K.node('BOOT_BASE'), mesh('SHIFTER_BOOT', *L, BOOT, bones=[('SHIFTER', K.T(*-I.PIVOT)), ('BOOT_BASE', np.eye(4))], w=np.c_[w, 1 - w])]
    for g, nm in (('belt_on', 'CINTURE_ON'), ('belt_off', 'CINTURE_OFF')):
        P = [p for p in C.P if p['g'] == g]
        if P: HR['ch'].append(put(K.node(nm), nm, P))
    HR['ch'] += [mesh('DIAL_SPEED', *D['speed'], 'Dial_Speed'), mesh('DIAL_RPM', *D['tacho'], 'Dial_Rpm'), mesh('SHIFT_G', *D['shift_g'], 'Shift_G'), mesh('SHIFT_R', *D['shift_r'], 'Shift_R'), mesh('TPMS_LCD', *D['tpms'], 'Tpms')]; g = {}
    table = '(|' + '|'.join('%g=%g' % (r, -a) for r, a in TX.RPM) + '|)'                    # the game turns the needle by this table (degrees to the left)
    for nm, key, sec, how in (('ARROW_SPEED', 'speed', 'SPEED_INDICATOR', dict(ZERO=-TX.SPEED0, STEP=-(TX.SPEED1 - TX.SPEED0) / 140)), ('ARROW_RPM', 'tacho', 'RPM_INDICATOR', dict(ZERO=0, STEP=1, LUT=table))):
        c, F = D[key + '_frame']; k = K.T(*(c + F[2] * .0025), F)
        if key == 'speed': (v, t), L = I.needle_speed(); a = body.fnorm(v * I.DS, t); q = [body.fnorm(cv * I.DS, ct) + (y,) for (cv, ct), y in L]; o = np.cumsum([0] + [len(e[0]) for e in q[:-1]]); b, cap = [np.concatenate([e[0] for e in q]), np.concatenate([e[1] for e in q]), np.concatenate([np.asarray(e[2]) + i for e, i in zip(q, o)])], np.concatenate([np.tile([[.25, e[3]]], (len(e[0]), 1)) for e in q])
        else: (v, t), (cv, ct) = I.needle60(); a, b = body.fnorm(v, t), body.fnorm(cv, ct); cap = b[1][:, :2]
        HR['ch'].append(K.node(nm, k, [mesh(nm + '_SUB0', a[0], a[1], a[1][:, :2], a[2], 'Needle' if key == 'speed' else 'Needle_Red'), mesh(nm + '_SUB1', b[0], b[1], cap, b[2], 'Cap' if key == 'speed' else 'Trim')])); g[sec] = dict(OBJECT_NAME=nm, OBJECT_NAME_MAX='', MIN_VALUE=0, **how)
    # the glass stands in BODY, so it is there with both cockpits (HR near, LR far). Until 31 Dec 2026 it stood in COCKPIT_HR behind the node ARROW_RPM: the game without the Custom Shaders Patch
    # drew it with the matrix of that needle, so the frame was empty and the glass went round outside the car with the engine speed (kn5car.py now writes all meshes before the nodes, that cures it too)
    v, q, _, t = I.mirror_mesh(); root['ch'][0]['ch'].append(mesh('MIRROR_MID', v, q, mirror_uv(v, 2), t, 'Mirror')); TX.dials(I); TX.tpms()
    return dict(eyes=I.EYES, pitch=I.PITCH, lens=tuple(I.LENS), cab_mats=cabin_materials(groups, scale, tiles), mirrors=['MIRROR_MID', 'MIRROR_L', 'MIRROR_R'], gauges=g, leds=dict(LED_0=dict(OBJECT_NAME='SHIFT_G', RPM_SWITCH=SHIFT - 1000, EMISSIVE='.4,9,2.6', DIFFUSE=.3, BLINK_SWITCH=20000, BLINK_HZ=1), LED_1=dict(OBJECT_NAME='SHIFT_R', RPM_SWITCH=SHIFT, EMISSIVE='12,.5,.35', DIFFUSE=.3, BLINK_SWITCH=SHIFT, BLINK_HZ=8)), driver3d=dict(MODEL=dict(NAME='driver_no_HANS', POSITION='0,0,0'), STEER_ANIMATION=dict(NAME='steer.ksanim', LOCK=driver.LOCK), SHIFT_ANIMATION=dict(BLEND_TIME=60, POSITIVE_TIME=230, STATIC_TIME=60, NEGATIVE_TIME=300, PRELOAD_RPM=7400, INVERT_SHIFTING_HANDS=1), HIDE_OBJECT_0=dict(NAME='DRIVER:HELMET'), HIDE_OBJECT_1=dict(NAME='DRIVER:GEO_Driver_FACE')))


def split(m, lim=60000):
    """meshes may have at most 65535 points"""
    v, n, u, t = m; out = []
    while len(t):
        if len(np.unique(t)) <= lim: k = len(t)
        else:
            lo, hi = 1, len(t)
            while hi - lo > 200: c = (lo + hi) // 2; lo, hi = (c, hi) if len(np.unique(t[:c])) <= lim else (lo, c)
            k = lo
        q, inv = np.unique(t[:k], return_inverse=True); out.append((v[q], n[q], u[q], inv.reshape(-1, 3))); t = t[k:]
    return out


def car_card():
    """ui/ui_car.json written like those of the cars that come with the game (engine: catalogue values at the crankshaft), maker's emblem as badge.png and logo.png"""
    from PIL import Image; import emblem
    r = np.arange(500, 8001, 500); q = np.interp(r, *zip(*PH.TORQUE)); hp = lambda n: np.interp(n, *zip(*PH.TORQUE)) * n * 2 * np.pi / 60 / 745.7; top = int(max(hp(np.arange(6000, 8000, 50.)))); kg = PH.P['mass'] - 75; d = OUT / 'ui'; d.mkdir(exist_ok=True)
    text = ('Five-door kei car with 658 cc, a 5-speed manual gearbox and front-wheel drive, modelled as an owner prepared it for small circuits: semi-slick tyres in two sizes (175/50R13 front, 165/55R15 rear), coilovers, no power steering, a 360 mm steering wheel, an added rev counter and a stripped cabin. The engine, grip and roll follow measurements of the real car.<br><br>'
            'ダイハツ ミラ L275S 前期（5ドア・5MT・FF、KF-VE 自然吸気 658 cc 58 PS）。小さなサーキット用に手を入れた1台を、写真と部品の数値と走行の記録から再現した自作の車です：前 175/50R13・後 165/55R15 のセミスリック、車高調、パワステなし、360 mm ハンドル、後付けのタコメーター。グラフはカタログのエンジンの力です。')
    j = dict(name=PH.TITLE, brand='Daihatsu', description=text, tags=['#small sports', 'fwd', 'manual', 'street', 'japan', 'kei', 'na660'], **{'class': 'street'}, specs=dict(bhp='%dbhp' % top, torque='%dNm' % max(q), weight='%dkg' % kg, topspeed='145km/h', acceleration=ZERO_100, pwratio='%.2fkg/hp' % (kg / top)), torqueCurve=[[str(a), '%.0f' % b] for a, b in zip(r, q)], powerCurve=[[str(a), '%.0f' % hp(a)] for a in r], country='Japan', year=2011, author='bittermelon90', version='1.0.0')
    (d / 'ui_car.json').write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding='utf-8'); im = Image.fromarray(emblem.icon(128)); im.save(d / 'badge.png'); im.save(OUT / 'logo.png')


def far_model(root):
    """lighter model for cars seen from some distance (other cars on the track)"""
    o, _ = body.build(.06); r = car(o); f = lambda n: {**n, 'mat': FAR} if 'v' in n else {**n, 'ch': [f(c) for c in n['ch']]}; r['ch'].append(f(next(c for c in root['ch'] if c['name'] == 'COCKPIT_LR'))); return r


def main():
    from PIL import Image; import emblem
    OUT.mkdir(parents=True, exist_ok=True); o, s = body.build(); import driver; driver.write() if driver.GAME.exists() else print('game not found: kept driver pose is used'); f = BAKED / 'paint_ao.png'; root = car(o); look = dict(lods=[(PH.NAME + '.kn5', 0, 20), (PH.NAME + '_LOD_B.kn5', 20, 2000)], lights={}, blur={}, hub=(wheels.TYRES['f']['hub'], wheels.TYRES['r']['hub'])); look.update(cabin(root, s, o, '--bake' in sys.argv)); ao = np.array(Image.open(f).convert('L')) / 255. if f.exists() else None
    if ao is not None: import cv2; ao = cv2.GaussianBlur(cv2.medianBlur(np.uint8(ao * 255), 5).astype(np.float32), (0, 0), 3.0) / 255.
    TX.exterior(ao); [TX.save(n, np.dstack([np.full((16, 16), g)] * 3 + [np.zeros((16, 16))])) for n, g in (('white0.dds', 246.),)]; TX.save('needle.dds', np.full((16, 16, 3), (250., 98., 56.)))
    look['lights'] = {'BRAKE_0': dict(NAME='EXT_TAIL_R', COLOR='34,2,1', OFF_COLOR='5,.3,.15'), 'BRAKE_1': dict(NAME='EXT_STOP', COLOR='34,2,1', OFF_COLOR='0,0,0'), 'LIGHT_0': dict(NAME='EXT_BULB', COLOR='40,38,32', OFF_COLOR='0,0,0'), 'LIGHT_1': dict(NAME='EXT_BOWL', COLOR='6,5.7,5', OFF_COLOR='0,0,0'), 'LIGHT_2': dict(NAME='EXT_POS', COLOR='11,10.6,9.4', OFF_COLOR='0,0,0'),
                      'LIGHT_3': dict(NAME='DIAL_SPEED', COLOR='1.0,.92,.74', OFF_COLOR='.10,.10,.10'), 'LIGHT_4': dict(NAME='DIAL_RPM', COLOR='1.3,1.35,1.4', OFF_COLOR='2.8,2.9,3.0'), 'LIGHT_5': dict(NAME='ARROW_SPEED_SUB0', COLOR='2.2,.75,.30', OFF_COLOR='.12,.12,.12'), 'LIGHT_6': dict(NAME='ARROW_RPM_SUB0', COLOR='1.8,1.8,1.8', OFF_COLOR='4.5,4.5,4.5'), 'LIGHT_7': dict(NAME='TPMS_LCD', COLOR='1.0,1.0,1.0', OFF_COLOR='2.6,2.6,2.6')}
    look['blur'] = {}
    for i, q in enumerate(('LF', 'RF', 'LR', 'RR')): look['blur']['OBJECT_%d' % (2 * i)] = dict(WHEEL_INDEX=i, NAME='RIM_' + q, MIN_SPEED=0, MAX_SPEED=45); look['blur']['OBJECT_%d' % (2 * i + 1)] = dict(WHEEL_INDEX=i, NAME='RIM_BLUR_' + q, MIN_SPEED=45, MAX_SPEED=10000)
    mats = materials() + look['cab_mats']; print(K.write(OUT / (PH.NAME + '.kn5'), root, mats, TEX)); print('far', K.write(OUT / (PH.NAME + '_LOD_B.kn5'), far_model(root), mats, TEX)); car_card(); K.write(OUT / 'collider.kn5', collider(), mats, TEX); PH.write(OUT / 'data', look); TX.shadows(OUT, o.half)
    if (OUT / 'skins').is_dir(): [shutil.rmtree(q) for q in (OUT / 'skins').iterdir() if q.is_dir() and q.name not in TX.SKINS]
    for k, (n, c, door, bump, rf, rr) in TX.SKINS.items():
        d = OUT / 'skins' / k; d.mkdir(parents=True, exist_ok=True); import dds
        for f, a in [(q, TX.paint_colour(v)) for q, v in zip(TX.COLOURS, (c, door, bump))] + [('rim_f.dds', TX.rim_colour(rf)), ('rim_f_blur.dds', TX.rim_blur_f(rf)), ('rim_r.dds', TX.rim_colour(rr)), ('rim_r_blur.dds', TX.rim_blur(rr))]: dds.write(d / f, TX.u8(a))
        (d / 'ui_skin.json').write_text(json.dumps(dict(skinname=n, drivername='', country='Japan', team='', number='0', priority=1), ensure_ascii=False), encoding='utf-8')
        Image.fromarray(emblem.livery(c, None if door == c else door)).save(d / 'livery.png')
        pv = HERE / 'previews' / (k + '.jpg'); shutil.copyfile(pv, d / 'preview.jpg') if pv.exists() else Image.new('RGB', (1022, 575), c).save(d / 'preview.jpg')
    for f, d in (('driver_base_pos.knh', ''), ('steer.ksanim', 'animations'), ('shift.ksanim', 'animations'), ('car_shift.ksanim', 'animations')): (OUT / d).mkdir(exist_ok=True); shutil.copyfile(BAKED / f, OUT / d / f)
    (OUT / 'extension').mkdir(exist_ok=True); (OUT / 'extension' / 'ext_config.ini').write_text('; settings for Custom Shaders Patch (the car also works without it)\n[SCRIPT_...]\n; the green lamp of the added rev counter goes out while the red ones blink, as on the real one\nSCRIPT = \'\nlocal g = ac.findMeshes("SHIFT_G")\nfunction update(dt) g:setVisible(car.rpm < %d) end\'\n\n[SCRIPT_...]\n; left hand of the driver and gear lever (hands.py)\nSCRIPT = hands.lua\nSKIP_FRAMES = 0 ; every frame: in between the game would draw its own plain movement\n\n[SCRIPTABLE_DISPLAY_...]\n; live numbers of the tyre pressure monitor on the dashboard (without this patch it shows a fixed picture)\nMESHES = TPMS_LCD\nRESOLUTION = 1024, 512\nDISPLAY_POS = 0, 0\nDISPLAY_SIZE = 1024, 256\nSKIP_FRAMES = 20\nSCRIPT = tpms.lua\n' % SHIFT, encoding='utf-8'); (OUT / 'extension' / 'tpms.lua').write_text(TX.tpms_lua(), encoding='utf-8'); shutil.copyfile(BAKED / 'hands.lua', OUT / 'extension' / 'hands.lua')
    print(__import__('sound').install(OUT) if '--sound' in sys.argv else 'without sound files (--sound makes them)'); print('built', OUT)
    if '--install' in sys.argv: from acpath import CONTENT; import sound; d = CONTENT / 'cars' / PH.NAME; shutil.copytree(OUT, d, dirs_exist_ok=True); print(sound.install(d)); print('installed', d)


if __name__ == '__main__': main()
