"""driver.py : own seating pose and arm movements for the game's standard driver figure (the figure itself stays in the game; only its joint positions are read).
Results: baked/driver_base_pos.knh, baked/steer.ksanim, baked/shift.ksanim. Row vectors: world = local @ parent."""
import sys, struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Ro
import interior as I
HERE = Path(__file__).resolve().parent; BAKED = HERE / 'baked'; sys.path.insert(0, str(HERE / 'tools')); from acpath import CONTENT; GAME = CONTENT / 'driver/driver_no_HANS.kn5'
D = 'DRIVER:'; HEAD = np.array(I.EYES) - (0, .085, .120); LEAN = np.radians(8); LOCK = 720; N = 100
FING = ('Index', 'Middle', 'Ring', 'Pinkie')


def skeleton(path=GAME):
    sys.path.insert(0, str(HERE / 'tools')); import kn5read as K
    _, _, _, root = K.read(str(path)); J = {}
    def go(d, p):
        if d['kind'] == 1 and (d['name'].startswith(D) and not any(q in d['name'] for q in ('HELMET', 'FACE', 'suit', 'Gloves'))): J[d['name']] = (p, d['w'].astype(float)); p = d['name']
        for c in d['ch']: go(c, p)
    go(root, None); return J, root


def mat(R, p): M = np.eye(4); M[:3, :3] = R; M[3, :3] = p; return M


def minrot(a, b):
    """smallest turn Q (column form) from direction a to b"""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)


def twist(Q, ax):
    """angle of the turn Q about the axis ax"""
    q = Ro.from_matrix(Q).as_quat(); return 2 * np.arctan2(q[:3] @ ax, q[3])


class Pose:
    def __init__(s, J): s.J = J; s.W = {k: w.copy() for k, (p, w) in J.items()}; s.kids = {k: [q for q, (p, _) in J.items() if p == k] for k in J}
    def copy(s): q = Pose.__new__(Pose); q.J, q.kids, q.W = s.J, s.kids, dict(s.W); return q          # joints are replaced, never changed in place
    def rest(s, k): return s.J[k][1]
    def set(s, k, Q, p):
        """turn (from the rest position) and place of one joint; everything below follows rigidly"""
        old = s.W[k].copy(); s.W[k] = mat(s.rest(k)[:3, :3] @ Q.T, p); D_ = np.linalg.inv(old) @ s.W[k]
        def down(q):
            for c in s.kids[q]: s.W[c] = s.W[c] @ D_; down(c)
        down(k)
    def at(s, k): return s.W[k][3, :3].copy()
    def bend(s, k, ax, a):
        """turn a joint about a world axis at its place"""
        Q = Ro.from_rotvec(np.asarray(ax) * a).as_matrix(); p = s.at(k); M = mat(Q.T, p - Q @ p); s.W[k] = s.W[k] @ M
        def down(q):
            for c in s.kids[q]: s.W[c] = s.W[c] @ M; down(c)
        down(k)
    def local(s, k): p = s.J[k][0]; return s.W[k] if p is None else s.W[k] @ np.linalg.inv(s.W[p])


def limb(S, T, a, b, pole):
    """middle joint of a two-bone limb from S to T"""
    d = T - S; L = np.linalg.norm(d); m = (a + b) * .995
    if L > m: T = S + d * m / L; d = T - S; L = m
    u = d / L; x = (a * a - b * b + L * L) / (2 * L); h = max(a * a - x * x, 0) ** .5; q = pole - (pole @ u) * u; q /= np.linalg.norm(q); return S + u * x + q * h, T


def body(J):
    P = Pose(J); r = lambda k: J[D + k][1][3, :3]; c, s = np.cos(LEAN), np.sin(LEAN); Q = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])           # leaning back
    hips = HEAD + Q @ (r('RIG_Hips') - r('RIG_Head')); P.set(D + 'RIG_Center', np.eye(3), hips + r('RIG_Center') - r('RIG_Hips')); P.set(D + 'RIG_Hips', Q, hips); n = P.at(D + 'RIG_Nek'); P.bend(D + 'RIG_Nek', (1, 0, 0), LEAN * .8)
    for s, heel, toe, pole in (('L', (-.235, .215, .690), (-.225, .335, .765), (.40, 1, -.2)), ('R', (-.445, .210, .690), (-.460, .325, .770), (-.40, 1, -.2))):
        leg, shin, hill, foot = [D + 'RIG_%s_%s' % (q, s) for q in ('Leg', 'Shin', 'Hill', 'Foot')]; A = np.linalg.norm(r(shin[7:]) - r(leg[7:])); B = np.linalg.norm(r(hill[7:]) - r(shin[7:])); S_ = P.at(leg); T = np.array(heel, float) + (0, .06, 0); K, T = limb(S_, T, A, B, np.array(pole, float))
        P.set(leg, minrot(r(shin[7:]) - r(leg[7:]), K - S_), S_); P.set(shin, minrot(r(hill[7:]) - r(shin[7:]), T - K), K); P.set(hill, minrot(r(foot[7:]) - r(hill[7:]), np.array(toe) - np.array(heel)), T)
    return P


def ortho(fwd, back): fwd = np.asarray(fwd, float); fwd = fwd / np.linalg.norm(fwd); back = np.asarray(back, float); back = back - (back @ fwd) * fwd; return fwd, back / np.linalg.norm(back)


def joints(s):
    """names of the joints of one side: four fingers with three joints each, thumb, arm from the collar bone to the hand"""
    o = 0 if s == 'L' else 3; return [[D + 'HAND_%s%d' % (f, i + 1 + o) for i in range(3)] for f in FING], [D + 'HAND_%s_Thumb%d' % (s, i + 1) for i in range(3)], [D + 'RIG_%s_%s' % (q, s) for q in ('Clave', 'Arm', 'ForeArm', 'ForeArm_END', 'HAND')]


def arm(P, J, s, wrist, fwd, back, pole=(.55, -1., -.10), reach=.93):
    """arm s ('L', 'R') up to the hand: wrist = place of its joint, fwd = where the hand points, back = back of the hand. Returns the direction of the forearm and the twist of the wrist"""
    F, Th, (cl, up, fo, en, ha) = joints(s); sg = 1 if s == 'L' else -1; r = lambda k: J[k][1]; p = lambda k: r(k)[3, :3]; fwd, back = ortho(fwd, back); f0, b0 = ortho(-r(ha)[1, :3], r(ha)[0, :3] * sg); Q = np.array([fwd, back, np.cross(fwd, back)]).T @ np.array([f0, b0, np.cross(f0, b0)])
    A = np.linalg.norm(p(fo) - p(up)); B = np.linalg.norm(p(ha) - p(fo)); S = P.at(up); H = np.asarray(wrist, float); L = np.linalg.norm(H - S); c = P.at(cl)
    if L > reach * (A + B): want = S + (H - S) / L * min(L - reach * (A + B), .085); P.set(cl, minrot(S - c, want - c) @ P.W[cl][:3, :3].T @ r(cl)[:3, :3], c); S = P.at(up)                 # the shoulder comes along
    E, H = limb(S, H, A, B, np.array(pole) * (sg, 1, 1)); ax = (H - E) / np.linalg.norm(H - E); Qf = minrot(p(ha) - p(fo), H - E); m = -1.45 * sg; tw = (twist(Q @ Qf.T, ax) - m + np.pi) % (2 * np.pi) - np.pi + m; t = lambda k: Ro.from_rotvec(ax * tw * k).as_matrix()
    P.set(up, minrot(p(fo) - p(up), E - S), S); P.set(fo, t(.25) @ Qf, E); P.set(en, t(.65) @ Qf, E + ax * np.linalg.norm(p(en) - p(fo))); P.set(ha, Q, H); return ax, tw


def bend(P, s, C):
    """bends the fingers of a hand that is in its rest shape. C: 4 x 3 bends of the fingers, spread, thumb: under the palm, towards the fingers, its last two joints"""
    F, Th, L = joints(s); sg = 1 if s == 'L' else -1; ha = L[4]; w = lambda k, v: np.asarray(v, float) * (1, sg, sg) @ P.rest(k)[:3, :3].T @ P.W[k][:3, :3]                     # turning axis given in the rest pose of the left hand
    for i, f in enumerate(F):
        if C[12]: P.bend(f[0], w(ha, (0, 1, 0)), C[12] * (1.5 - i))
        for k, a in zip(f, C[3 * i:3 * i + 3]):
            if a: P.bend(k, w(ha, (1, 0, 0)), a)
    P.bend(Th[0], w(ha, (0, 0, 1)), C[13]); P.bend(Th[0], w(ha, (0, 1, 0)), C[14])
    for k, a in zip(Th[1:], C[15:17]): P.bend(k, w(Th[0], THUMB), a)


THUMB = np.cross((-.57, -.04, .82), (.53, -.76, .37)); THUMB /= np.linalg.norm(THUMB)                 # hinge of the last two thumb joints (left hand, rest pose)
OPEN = np.radians([12, 16, 10, 10, 16, 10, 10, 18, 12, 10, 20, 14, 3, 15, 0, 10, 10])


class Glove:
    """points of one glove of the figure, to close the fingers round a thing"""
    def __init__(s, root, side):
        import kn5read as K; F, Th, L = joints(side); s.names = [k for f in F for k in f] + Th + L[3:]; d = next(d for d in K.walk(root) if d['kind'] == 3 and d['name'].endswith('Gloves')); nm = [b[0] for b in d['bones']]; V = d['V']; w = V[:, 11:15] * (V[:, 15:19] >= 0); ix = V[:, 15:19].astype(int).clip(0); own = np.array([nm[i] for i in ix[np.arange(len(V)), w.argmax(1)]]); m = np.isin(own, s.names)
        s.h = np.c_[V[m, :3], np.ones(m.sum())]; s.own = np.array([s.names.index(k) for k in own[m]]); s.use = [k for k in nm if k in s.names or k == L[2]]; s.B = np.stack([np.array(d['bones'][nm.index(k)][1]).reshape(4, 4) for k in s.use]); s.w = np.zeros((m.sum(), len(s.use)))
        for j in range(4):
            for b, k in enumerate(s.use): q = ix[m, j] == nm.index(k); s.w[q, b] += w[m, j][q]
    def __call__(s, P): return np.einsum('vb,vj,bjk->vk', s.w, s.h, s.B @ np.stack([P.W[k] for k in s.use]))[:, :3]


def tube(c, ax, R, r):
    """distance to a ring (middle c, axis ax, radius R, thickness r)"""
    def f(X): q = X - c; z = q @ ax; return np.hypot(np.linalg.norm(q - z[:, None] * ax, axis=1) - R, z) - r
    return f


def rod(a, b, r):
    """distance to a round bar from a to b"""
    ax = (b - a) / np.linalg.norm(b - a); L = np.linalg.norm(b - a)
    def f(X): q = X - a; z = q @ ax; u = np.linalg.norm(q - z[:, None] * ax, axis=1) - r; v = np.maximum(-z, z - L); return np.minimum(np.maximum(u, v), 0) + np.hypot(u.clip(0), v.clip(0))
    return f


def close(P, G, s, dist, C, lim=(88, 100, 68), eps=.0015, thumb=True):
    """closes the fingers from the shape C round the thing with the distance function dist until they touch it: first the joint at the palm, then the next ones"""
    C = np.array(C, float); st = np.radians(2.)
    def low(C, i, j): Q = P.copy(); bend(Q, s, C); X = G(Q); m = (G.own // 3 == i) & (G.own % 3 >= j) & (G.own < 15); return dist(X[m]).min()
    for i in range(5 if thumb else 4):
        for j in range(3):
            k = 3 * i + j if i < 4 else 14 + j
            if i == 4 and j == 0: continue
            top = np.radians(lim[j] if i < 4 else (0, 45, 60)[j])
            while C[k] + st <= top:
                C[k] += st
                if low(C, i, j) < -eps: C[k] -= st; break
    return C


def rim(a):
    """point of the steering wheel rim at the angle a (0 = top, + = clockwise for the driver), outward direction, direction of growing a"""
    M = I.steer_matrix(); o = np.array([-np.sin(a), np.cos(a), 0]) @ M; return I.STEER + I.SR * o, o, np.array([-np.cos(a), -np.sin(a), 0]) @ M


A0 = np.radians(84); ALONG, DEEP = .092, .035                                                      # hands at 9 and 3; middle of the rim seen from the joint of the wrist: ahead of it and below the hand
AXIS = I.steer_matrix()[2]                                                                         # along the column, away from the driver


def follow(th):
    """how far a hand goes with the wheel. th > 0: it is the upper hand, stays at its place on the rim and crosses over the other arm (up to 160 degrees, then it slides); th < 0: the lower hand lets the rim slide from 95 degrees on and stays below - as the user drives in the in-cabin video"""
    a = abs(th); m, w = np.radians((160, 30) if th > 0 else (95, 32)); return np.sign(th) * (a if a < m else m + w * np.tanh((a - m) / w))


def on_rim(B, J, s, th, lift=(0, 0, 0)):
    """hand s on the rim at the steering angle th (B = body): it lies so round the rim that the wrist is as straight as it can be. lift = outward, away from the driver, along the rim"""
    sg = 1 if s == 'L' else -1; p, o, t = rim(sg * (follow(sg * th) - A0)); T = sg * t; f, g = np.radians([15., 75.]); wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    for _ in range(12):
        fwd = np.cos(g) * T + np.sin(g) * (np.cos(f) * AXIS - np.sin(f) * o); back = np.cos(f) * o + np.sin(f) * AXIS; P = B.copy(); ax, _t = arm(P, J, s, p - ALONG * fwd + DEEP * back + lift[0] * o + lift[1] * AXIS + lift[2] * T, fwd, back)
        f += .6 * (np.clip(wrap(np.arctan2(-ax @ o, ax @ AXIS)), *np.radians([-60, 60])) - f); g += .6 * (np.clip(np.arccos(np.clip(ax @ T, -1, 1)), *np.radians([60, 105])) - g)
    return P


# two ways of holding the gear lever, seen in the in-cabin video: pushing it forward with the open hand from behind, pulling it back with the fingers over its front. a, h, s: top of the knob seen from the joint of the wrist (ahead, below the hand, towards the thumb); pole: where the elbow points
HOLD = dict(push=dict(fwd=(.45, -.05, .89), back=(.82, .38, -.42), a=.076, h=.033, s=.012, pole=(-.6, -1., -.3), lift=(.035, .055, -.060)), pull=dict(fwd=(.50, -.72, .48), back=(.30, .66, .68), a=.092, h=.030, s=0., pole=(.15, -1., -.1), lift=(.010, .070, .030)))


def knob(u, v): d = I.lever_axis(u, v); return I.PIVOT + d * I.LEVER, d


def on_knob(B, J, u, v, how, lift=0.):
    """left hand at the gear lever, which stands at (u, v) (interior.lever_axis)"""
    h = HOLD[how]; T, d = knob(u, v); fwd, back = ortho(h['fwd'], h['back']); P = B.copy(); arm(P, J, 'L', T - h['a'] * fwd + h['h'] * back - h['s'] * np.cross(fwd, back) + lift * np.array(h['lift']), fwd, back, h['pole']); return P


def shapes(J, root):
    """bends of the fingers for every hold, closed round the thing on the figure"""
    G = Glove(root, 'L'); B = body(J); R = dict(rim=close(on_rim(B, J, 'L', 0.), G, 'L', tube(I.STEER, AXIS, I.SR, .0147), OPEN), open=OPEN)
    for u in (-1, 0, 1):
        T, d = knob(u, 0); bar = rod(T - d * .080, T, .0138); c = close(on_knob(B, J, u, 0, 'push'), G, 'L', bar, OPEN, (34, 30, 18), thumb=False); R['push%d' % u] = np.r_[c[:13], np.radians([28, -14, 6, 4])]; c = close(on_knob(B, J, u, 0, 'pull'), G, 'L', bar, OPEN); c[6:12] = np.minimum(c[6:12], np.radians([60, 62, 34, 62, 60, 34])); R['pull%d' % u] = c
    return R


def steer_pose(J, th, B=None, C=None):
    """figure with both hands on the wheel, which is turned by th (clockwise for the driver)"""
    B = B or body(J); P = on_rim(on_rim(B, J, 'L', th), J, 'R', th)
    if C is None: C = np.load(BAKED / 'hands.npz')['rim']
    bend(P, 'L', C); bend(P, 'R', C); return P


# ---------------------------------------------------------------- way of the left hand between the wheel and the gear lever: blended from turns of the joints
CHAIN = (lambda F, Th, L: L + [k for f in F for k in f] + Th)(*joints('L'))


def turns(P, names=CHAIN):
    """turns of joints against the joint before (x, y, z, w)"""
    return np.array([Ro.from_matrix(P.local(k)[:3, :3].T).as_quat() for k in names])


def slerp(a, b, w):
    """between two sets of turns"""
    d = (a * b).sum(-1, keepdims=True); b = np.where(d < 0, -b, b); t = np.arccos(np.clip(abs(d), 0, 1)); s = np.sin(t); k = s < 1e-5; w = np.asarray(w, float); s = np.where(k, 1, s); q = np.where(k, a * (1 - w) + b * w, (np.sin((1 - w) * t) * a + np.sin(w * t) * b) / s); return q / np.linalg.norm(q, axis=-1, keepdims=True)


def way(q0, q1, q2, q3, s):
    """smooth curve from q0 to q3: leaves towards q1 and arrives from q2"""
    a, b, c = slerp(q0, q1, s), slerp(q1, q2, s), slerp(q2, q3, s); return slerp(slerp(a, b, s), slerp(b, c, s), s)


def put(P, q, names=CHAIN):
    """gives the joints of a pose the turns q (places against the joint before stay)"""
    for k, r in zip(names, q):
        L = P.local(k); L = mat(Ro.from_quat(r).as_matrix().T, L[3, :3]); n = L if P.J[k][0] is None else L @ P.W[P.J[k][0]]; D_ = np.linalg.inv(P.W[k]) @ n; P.W[k] = n
        def down(q_):
            for c in P.kids[q_]: P.W[c] = P.W[c] @ D_; down(c)
        down(k)
    return P


def fingers_at(s, rim_, open_, hold):
    """fingers on the way (0 = wheel, 1 = lever): they open first and close at the end"""
    f = lambda a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((s - a) / (b - a), 0, 1)); return slerp(slerp(rim_, open_, f(0, .30)), hold, f(.66, 1))


def w_knh(path, P, J):
    S = lambda t: struct.pack('<I', len(t)) + t.encode(); I4 = np.eye(4)
    def nd(k): c = [q for q in P.kids[k]]; return S(k) + P.local(k).astype('<f4').tobytes() + struct.pack('<I', len(c)) + b''.join(nd(q) for q in c)
    top = [k for k, (p, _) in J.items() if p is None]; b = S('FBX: driver_base_pos.FBX') + I4.astype('<f4').tobytes() + struct.pack('<I', len(top)) + b''.join(nd(k) for k in top); b = S('MODEL: driver_base_pos.FBX') + I4.astype('<f4').tobytes() + struct.pack('<I', 1) + b; b = S('SCENE_ROOT') + I4.astype('<f4').tobytes() + struct.pack('<I', 1) + b; path.write_bytes(b)


def w_anim(path, poses, names):
    b = struct.pack('<II', 2, len(names))
    for k in names:
        F = np.zeros((len(poses), 10), '<f4'); q0 = None
        for i, P in enumerate(poses):
            L = P.local(k); q = Ro.from_matrix(L[:3, :3].T).as_quat(); q = -q if q0 is not None and q @ q0 < 0 else q; q0 = q; F[i] = np.r_[q, L[3, :3], 1, 1, 1]
        b += struct.pack('<I', len(k)) + k.encode() + struct.pack('<I', len(poses)) + F.tobytes()
    path.write_bytes(b)


def w_nodes(path, nodes):
    """movement of plain nodes: name -> list of (turn matrix with the axes as rows, place)"""
    b = struct.pack('<II', 2, len(nodes))
    for k, L in nodes.items(): F = np.array([np.r_[Ro.from_matrix(np.asarray(R).T).as_quat(), p, 1, 1, 1] for R, p in L], '<f4'); b += struct.pack('<I', len(k)) + k.encode() + struct.pack('<I', len(L)) + F.tobytes()
    path.write_bytes(b)


TURN = np.radians(np.clip(LOCK * (1 - 2 * np.arange(289) / 288), -360, 360))                          # steering at the pictures of steer.ksanim: beyond LOCK the game starts again from the other end (seen on 27 Dec 2026 with 360), so LOCK is larger than the wheel turns
STEPS = 10                                                                                        # degrees of steering between the poses in the table for the script
U, V = (-1, 0, 1), (-1, 0, 1)                                                                     # places of the lever in the table


def table(J, root):
    """turns of the joints of the left arm for the script extension/hands.lua and for the plain animation"""
    B = body(J); C = shapes(J, root); np.savez_compressed(BAKED / 'hands.npz', **C); arm_ = CHAIN[:5]; fin = CHAIN[5:]; T = dict(C=C); th = np.radians(np.arange(-360, 361, STEPS))
    T['rim'] = np.array([turns(on_rim(B, J, 'L', a), arm_) for a in th]); T['off'] = np.array([turns(on_rim(B, J, 'L', a, (.055, -.030, 0.)), arm_) for a in th])
    for how in HOLD: T[how] = np.array([[turns(on_knob(B, J, u, v, how), arm_) for v in V] for u in U]); T['near_' + how] = np.array([[turns(on_knob(B, J, u, v, how, 1.), arm_) for v in V] for u in U])
    P0 = on_rim(B, J, 'L', 0.); f = lambda c: (lambda P: (bend(P, 'L', c), turns(P, fin))[1])(P0.copy()); T['fingers'] = {k: f(c) for k, c in C.items()}; T['place'] = np.array([P0.local(k)[3, :3] for k in CHAIN]); return T


def left(T, th, s, how, u, v):
    """turns of all joints of the left arm on the way (s: 0 = wheel, 1 = lever); the same rule as in the script"""
    i = np.clip((np.degrees(th) + 360) / STEPS, 0, len(T['rim']) - 1.001); k = int(i); w = i - k; r, o = [slerp(T[q][k], T[q][k + 1], w) for q in ('rim', 'off')]; x, y = np.clip(u + 1, 0, 1.999), np.clip(v + 1, 0, 1.999); a, b = int(x), int(y); g = lambda q: slerp(slerp(T[q][a, b], T[q][a, b + 1], y - b), slerp(T[q][a + 1, b], T[q][a + 1, b + 1], y - b), x - a); F = T['fingers']
    return np.r_[way(r, o, g('near_' + how), g(how), s), fingers_at(s, F['rim'], F['open'], slerp(F['%s%d' % (how, a - 1)], F['%s%d' % (how, a)], x - a))]


ease = lambda t: t * t * t * (10 - 15 * t + 6 * t * t)
PLAIN = .72                                                                                        # animation without the script: hand is at the lever after this part, then it moves the lever forward


def plain(k): return ease(min(k / PLAIN, 1.)), (lambda t: t * t * (3 - 2 * t))(np.clip((k - PLAIN) / (1 - PLAIN), 0, 1))


def write():
    J, root = skeleton(); BAKED.mkdir(exist_ok=True); T = table(J, root); C = T['C']['rim']; B = body(J); P0 = steer_pose(J, 0., B, C); w_knh(BAKED / 'driver_base_pos.knh', P0, J); arms = joints('L')[2] + joints('R')[2]
    w_anim(BAKED / 'steer.ksanim', [on_rim(on_rim(B, J, 'L', a), J, 'R', a) for a in TURN], arms); n = N; w_anim(BAKED / 'shift.ksanim', [put(P0.copy(), left(T, 0., *((lambda s, u: (s, 'push', u, 0.))(*plain(i / (n - 1)))))) for i in range(n)], CHAIN)
    w_nodes(BAKED / 'car_shift.ksanim', {'COCKPIT_HR': [(np.eye(3), (0, 0, 0))] * n, 'SHIFTER': [(I.lever_turn(plain(i / (n - 1))[1], 0.).T, I.PIVOT) for i in range(n)]}); import hands; hands.write(BAKED / 'hands.lua', T, CHAIN); return P0


def skin(P, J, root):
    """figure in the pose (only for looking at it with the preview)"""
    out = []; W = P.W
    def go(d):
        if d['kind'] == 3:
            V = d['V']; B = [np.array(b[1]).reshape(4, 4) for b in d['bones']]; nm = [b[0] for b in d['bones']]; w = V[:, 11:15]; ix = V[:, 15:19].astype(int); v = np.zeros((len(V), 3)); h = np.c_[V[:, :3], np.ones(len(V))]
            for j in range(4):
                for b in np.unique(ix[:, j]):
                    if b < 0 or b >= len(B): continue
                    m = (ix[:, j] == b) & (w[:, j] > 0)
                    if m.any() and nm[b] in W: v[m] += w[m, j:j + 1] * (h[m] @ B[b] @ W[nm[b]])[:, :3]
            out.append((d['name'], v, d['I'].reshape(-1, 3).astype(int)))
        for c in d['ch']: go(c)
    go(root); return out


def belts(C):
    """red six point belts: closed over the driver (shown while the figure sits in the car) and lying on the empty seat. The straps follow the suit of the figure (measured on the posed figure, kept in baked/belts.npz)"""
    f = BAKED / 'belts.npz'
    if GAME.exists(): np.savez_compressed(f, **straps())
    if not f.exists(): return
    H = I.SEATH; Z = np.load(f); out = lambda c: c - np.c_[np.full(len(c), H[0]), c[:, 1] * .5 + .30, np.full(len(c), .02)]; edge = lambda u, w: [('stitch', [(q, w[0]), (q, w[-1])], (120, 14, 20)) for q in (.006, u[-1] - .006)]
    for k in Z.files:
        if k[0] == 'S': C.sheet('belt', Z[k], out, g='belt_on', d=.6, angle=70, ink=edge)
    def buckle(c, R, g):
        C.lathe('sat2' if 'sat2' in I.COL else 'black', [(-.012, .030), (.004, .0325), (.010, .0310), (.013, .0270), (.0135, .0004)], 36, c, R, g=g, out='solid', d=1.); C.lathe('steel', [(.0136, .0170), (.0165, .0160), (.0165, .0004)], 28, c, R, g=g, out='solid'); C.box('red', c + R[2] * .0175, (.012, .030, .003), .001, R, g=g, lr=False)
        for a in (40, 140, 180, 0, 262, 278): d = R[0] * np.cos(np.radians(a)) + R[1] * np.sin(np.radians(a)); C.box('steel', c + d * .041 - R[2] * .002, (.030, .026, .004), .0015, np.array([d, np.cross(R[2], d), R[2]]), g=g, lr=False)
    c, R = Z['c'], Z['R']; buckle(c, R, 'belt_on')
    for k, (q, w) in {'a': (Z['adj_L'], 1), 'b': (Z['adj_R'], 1)}.items(): C.box('steel', q[0], (.066, .034, .005), .002, q[1:4], g='belt_on', lr=False)
    # empty seat: straps hang from the slots over the back to the cushion, lap straps lie to both sides
    K_ = I.BUCKET; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K_[:, :2], axis=0), axis=1))]; from scipy.interpolate import PchipInterpolator as Pc; line = lambda q, d: (lambda P, t: H + np.c_[0 * q, P[:, 1] - d * t[:, 0], P[:, 0] + d * t[:, 1]])(np.c_[Pc(s, K_[:, 0])(q), Pc(s, K_[:, 1])(q)], (lambda e: e / np.linalg.norm(e, axis=1, keepdims=True))(np.c_[Pc(s, K_[:, 0]).derivative()(q), Pc(s, K_[:, 1]).derivative()(q)]))
    i = int(np.argmin(abs(K_[:, 1] - I.SLOT) + (K_[:, 0] > 0))); q = np.linspace(s[i] - .004, s[4] + .01, 40)
    for sx in (1, -1):
        L = line(q, .009); x = np.interp(np.linspace(0, 1, 40), [0, .5, 1], [.088, .080, .030]) * sx; C.sheet('belt', [L + np.c_[x + e, 0 * x, 0 * x] for e in (-.0355, 0, .0355)], lambda c: np.array([H[0], H[1] + .35, H[2] + .25]) - c, g='belt_off', d=.6, angle=70); y0 = H[1]; P = np.array([(sx * .183, .150, -.030), (sx * .172, .075, .005), (sx * .140, .038, .050), (sx * .085, .030, .078), (sx * .034, .034, .086)]) + H; t_ = np.linspace(0, 1, 20); P = np.c_[tuple(np.interp(t_, np.linspace(0, 1, 5), P[:, i]) for i in range(3))]; from scipy.ndimage import gaussian_filter1d as g1; P = g1(P, 1.5, axis=0, mode='nearest'); C.sheet('belt', [P + (0, .010 + abs(e) * .1, e) for e in (-.024, 0, .024)], (0, 1, 0), g='belt_off', d=.6, angle=70)
    b = line(np.array([s[4]]), .016)[0]; buckle(b, np.array([(-1., 0, 0), (0, .25, .968), (0, .968, -.25)]), 'belt_off')


def straps(width=.072):
    """places of the closed straps on the posed figure: a tight strap is the outline of the body in the plane of the strap, drawn straight over every hollow"""
    from scipy.spatial import ConvexHull; from scipy.ndimage import gaussian_filter1d as g1
    J, root = skeleton(); P = steer_pose(J, 0.); v, t = {n: (v, t) for n, v, t in skin(P, J, root)}[D + 'suit']; x0 = I.EYES[0]; R_ = {}; unit = lambda a: a / np.linalg.norm(a); H = I.SEATH
    def tight(S, E, o, keep, col, n=44, lift=.0045):
        """strap from S to E, outward side o; keep(points) chooses which parts of the body count; col = places of the columns across the strap"""
        u = unit(E - S); m = unit(np.cross(u, o)); w = np.cross(m, u); L = np.linalg.norm(E - S); B = []
        for e in col:
            d = (v - S - m * e) @ m; a, b = np.r_[t[:, 0], t[:, 1], t[:, 2]], np.r_[t[:, 1], t[:, 2], t[:, 0]]; k = d[a] * d[b] < 0; a, b = a[k], b[k]; q = v[a] + (v[b] - v[a]) * (d[a] / (d[a] - d[b]))[:, None]; q = q[keep(q)] - S; q = np.r_[np.c_[q @ u, q @ w], [(0, 0), (L, 0)]]; q = q[(q[:, 0] >= 0) & (q[:, 0] <= L) & (q[:, 1] >= 0)]; h = q[ConvexHull(q).vertices] if len(q) > 3 else q; h = h[np.lexsort((-h[:, 1], h[:, 0]))]; h = h[(h[:, 1] > 1e-6) | (h[:, 0] < 1e-6) | (h[:, 0] > L - 1e-6)]; g = np.linspace(0, L, 400); B.append(np.interp(g, h[:, 0], h[:, 1]))
        B = np.array(B); B = np.maximum(g1(g1(B, 9, axis=1, mode='nearest'), .7, axis=0, mode='nearest'), B - .002); B[:, 0] = B[:, -1] = 0; c = B[len(col) // 2]; l = np.r_[0, np.cumsum(np.hypot(np.diff(g), np.diff(c)))]; gg = np.interp(np.linspace(0, l[-1], n), l, g); f = np.minimum(1, np.minimum(gg, L - gg) / .02) * lift
        return np.array([S + m * e + gg[:, None] * u + (np.interp(gg, g, B[i]) + f)[:, None] * w for i, e in enumerate(col)]), w
    A, B_, C_ = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; y0 = .500 + I.UP
    def front(x, y):
        """front of the body at the place (x, y)"""
        d = lambda p, q: (p[:, 0] - x) * (q[:, 1] - y) - (p[:, 1] - y) * (q[:, 0] - x); a, b, c = d(B_, C_), d(C_, A), d(A, B_); w = a + b + c; k = (abs(w) > 1e-12) & (np.minimum(np.minimum(a, b), c) * np.sign(w) >= 0); z = (a * A[:, 2] + b * B_[:, 2] + c * C_[:, 2])[k] / w[k]; z = z[z < .19]; return z.max() if len(z) else 0.
    def exits(p, o):
        """how far it is from the inner point p to the skin in the direction o"""
        e1, e2 = B_ - A, C_ - A; h = np.cross(o, e2); a = (e1 * h).sum(1); ok = abs(a) > 1e-12; f = np.where(ok, 1 / np.where(ok, a, 1), 0); s = p - A; u = f * (s * h).sum(1); q = np.cross(s, e1); w = f * (q @ o); k = f * (e2 * q).sum(1); k = np.sort(k[ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (k > 0)]); return k[0] if len(k) % 2 else 0.
    zc = max(front(x0 + a, y0 + b) for a in (-.03, 0, .03) for b in (0, .03, .05)); nn = unit(np.array([0, .06, 1.])); R_['c'] = c = np.array([x0, y0, zc]) + nn * .020; up = unit(np.cross(nn, (-1., 0, 0)) * -1); up = up * np.sign(up[1]); R_['R'] = np.array([np.cross(up, nn), up, nn]); col = np.linspace(-.5, .5, 5) * width
    for sx, nm in ((1, 'L'), (-1, 'R')):
        S = np.array([x0 + sx * .104, H[1] + I.SLOT + .004, H[2] - .285]); E = c + R_['R'][1] * .036 + (sx * .016, 0, 0) - nn * .004; r, w = tight(S, E, np.array([0, .7, .7]), lambda q: (q[:, 1] > .49 + I.UP) & (abs(q[:, 0] - x0) < .17) & (q[:, 1] < .963 + I.UP), col); f = np.linspace(0, 1, r.shape[1]); r = r[2:3] + (r - r[2:3]) * np.interp(f, [.62, 1.], [1., .50])[None, :, None]; R_['S' + nm] = r
        m = r[2]; k = 23; e1 = unit(r[4, k] - r[0, k]); a = unit(m[k - 1] - m[k + 1]); b = np.cross(e1, a); b = b * np.sign(b[2]); R_['adj_' + nm] = np.array([m[k] + b * .004, np.cross(a, b), a, b])
        S = np.array([x0 + sx * .208, H[1] + .100, H[2] - .015]); E = c + (sx * .036, -.006, 0) - nn * .004; o = unit(np.array([0, .88, .47])); X = np.linspace(.195, .062, 15); rows = []
        for e in (-.024, 0, .024):                                                  # lap strap: from inside the hips upwards, the first place where the body ends (the fold between belly and thighs)
            f = (X - .195) / (.062 - .195); q = np.c_[x0 + sx * X, .345 + I.UP + .06 * f + e * .55, .085 + .045 * f + e * .85]; k = [exits(p, o) for p in q]; q = q + np.array(k)[:, None] * o; q = np.r_[[S + (0, e * .6, e * .8)], q, [E + (0, e, 0)]]; rows.append(q)
        r = np.array(rows); g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r[1], axis=0), axis=1))]; gg = np.linspace(0, g[-1], 30); r = np.array([np.c_[tuple(np.interp(gg, g, q[:, i]) for i in range(3))] for q in r]); r2 = g1(r, 2.2, axis=1, mode='nearest'); r2[:, 0], r2[:, -1] = r[:, 0], r[:, -1]; R_['Slap' + nm] = r2 + o * .008
        S = c + R_['R'][1] * -.034 + (sx * .010, 0, 0) - nn * .006; E = np.array([x0 + sx * .030, H[1] + .035, H[2] + .150]); r, _ = tight(S, E, np.array([0, .3, .95]), lambda q: (q[:, 2] > H[2] + .02) & (q[:, 2] < zc + .045) & (q[:, 1] > .24 + I.UP) & (abs(q[:, 0] - x0) < .06), np.array([-.021, 0, .021]), 18); R_['Sleg' + nm] = r
    return R_


if __name__ == '__main__':
    P = write(); print({k[11:]: P.at(k).round(3).tolist() for k in (D + 'RIG_Hips', D + 'RIG_Leg_L', D + 'RIG_Arm_L', D + 'RIG_HAND_L', D + 'RIG_HAND_R')}, [(f.name, f.stat().st_size) for f in BAKED.iterdir()])
