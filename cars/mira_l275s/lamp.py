"""lamp.py : inside of the head lamps after pictures of the original part (sizes and look only): clear lens with a ribbed edge, smooth reflector round the big bowl, bowl with fluted fields and a capped bulb, chamber of small mirrors with the amber bulb of the turn signal, small position lamp with its ring.
All in the left half (x > 0); body.Out.add makes the other side. (p, q) = the lamp seen at 40 degrees from the front, like the outline body.HEAD."""
import numpy as np, shapely
from shapely.geometry import Polygon, Point, box
from shapely import affinity
import shape
from meshkit import *
A = np.radians(40); EX, UP, ED = np.array([np.cos(A), 0, -np.sin(A)]), np.array([0, 1., 0]), np.array([np.sin(A), 0, np.cos(A)])
C0, R0, D0 = np.array([.553, .655, 1.568]), .086, .058                               # big bowl: middle of its edge, radius, depth
SL = np.array([-.25, -.55])                                                          # the edge lies back towards the outer and upper side (as the lens does), so the bulb sits above and outside of the middle
TOP = -SL * R0 / (2 * D0)                                                            # deepest place of the bowl in units of the radius
C1, R1 = np.array([.451, .605, 1.640]), .0335                                        # position lamp
BULB = np.array([.606, .748, 1.418])                                                 # tip of the turn signal bulb
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12); pq = lambda P: np.c_[P @ EX, P[:, 1]]


def on(q): P = q[:, :1] * EX + q[:, 1:2] * UP; return shape.cast(P + ED * 3., P + ED * .55)          # place on the lens
def sunk(q, d): return on(q) - np.broadcast_to(d, len(q))[:, None] * ED


def facing(v, t, d):
    a = v[t]; k = (np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * d).sum(1) < 0; t = t.copy(); t[k] = t[k][:, ::-1]; return t


def cells(g, w, h, turn=0., seg=None):
    """cuts a flat shape into tiles w x h: list of (points of the triangles, tile middle)"""
    g = affinity.rotate(g, -turn, origin=(0, 0)); x0, y0, x1, y1 = g.bounds; out = []; a = np.radians(turn); R = np.array([(np.cos(a), np.sin(a)), (-np.sin(a), np.cos(a))])
    for i in range(int(np.floor(x0 / w)), int(np.ceil(x1 / w))):
        for j in range(int(np.floor(y0 / h)), int(np.ceil(y1 / h))):
            c = g.intersection(box(i * w, j * h, (i + 1) * w, (j + 1) * h)); c = shapely.union_all([q for q in getattr(c, 'geoms', [c]) if q.geom_type == 'Polygon'])
            if c.area < 2e-3 * w * h: continue
            T = tri_poly(c.segmentize(seg) if seg else c)
            if T: q = np.concatenate(T); out.append((q @ R, (q - ((i + .5) * w, (j + .5) * h)) / (w / 2, h / 2), R))
    return out


def bowl(o, c, r, depth, zones, names, sl=(0., 0.), hot=None):
    """round mirror looking straight ahead; zones: (shape in units of the radius, width of the flutes, strength, turn, name). The flutes are only in the normals, so there are no steps. Picture coordinates: distance from the bulb (hot, None = the same everywhere) and place across the flute, for bowl.dds"""
    left = Point(0, 0).buffer(1., 24)
    for g, w, k, turn, nm in zones + [(left, .25, 0., 0., names)]:
        g = left.intersection(g) if g is not left else left; left = left.difference(g) if zones and g is not left else left
        for q, u, R in ([] if g.is_empty else cells(g, w, .22 if k else .25, turn)):
            P = c + np.c_[q * r, -depth * (1 - (q ** 2).sum(1)) + r * (q @ np.array(sl))]; n = unit(np.c_[-2 * depth / r * q - np.array(sl), np.ones(len(q))]); n = unit(n - k * u[:, :1] * np.r_[R[0], 0]); t = facing(P, np.arange(len(P)).reshape(-1, 3), (0, 0, 1)); o.add(nm, P, n, np.c_[np.full(len(q), .12) if hot is None else np.linalg.norm(q - hot, axis=1) / 2, u[:, 0] * .5 + .5 if k else np.full(len(q), .5)].clip(.01, .99), t)


def head(o, HEAD):
    out = Polygon(HEAD); G = out.buffer(-.0100).buffer(-.003).buffer(.003); G = max(getattr(G, 'geoms', [G]), key=lambda q: q.area)
    # ribbed edge of the lens
    P = np.array(HEAD, float); t = np.roll(P, -1, 0) - np.roll(P, 1, 0); t = unit(t); m = np.c_[-t[:, 1], t[:, 0]]; m = m if Polygon(P).exterior.is_ccw else -m; P, m = np.r_[P, P[:1]], np.r_[m, m[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; rows, uv = [], []
    for e, d, v in ((.0006, .0010, 0), (.0030, .0034, .2), (.0078, .0036, .7), (.0104, .0062, 1.), (.0108, .046, 1.)): rows.append(sunk(P + m * e, d)); uv.append(np.c_[l / .016, np.full(len(l), v)])
    v, T = loft(rows); o.add('lamp_rim', v, None, np.concatenate(uv), facing(v, T, ED), angle=60)
    # smooth reflector between the edge of the bowl and an arc under the lens
    a = np.linspace(0, 2 * np.pi, 121)[:-1]; C = C0 + R0 * np.c_[np.cos(a), np.sin(a), np.c_[np.cos(a), np.sin(a)] @ SL]; cs = np.array([C0 @ EX, C0[1]]); u = unit(pq(C) - cs); d1 = unit(pq(C1[None]) - cs)[0]; w = np.degrees(np.arccos(np.clip(u @ d1, -1, 1))); far = np.array([shapely.LineString([cs, cs + k * .4]).intersection(G.exterior) for k in u]); far = np.array([min(np.linalg.norm(np.array(q.coords)[0] - cs) for q in getattr(f, 'geoms', [f])) for f in far])
    arc = (.126 - .036 * np.exp(-(w / 34.) ** 2)) / np.hypot(u[:, 0] / .82, u[:, 1]); r = np.minimum(arc, far); E = sunk(cs + u * r[:, None], .0068); S = [C + (0, 0, -.010) - .001 * np.c_[np.cos(a), np.sin(a), 0 * a], C + (0, 0, -.001), C + (0, 0, .0014) + .0016 * np.c_[np.cos(a), np.sin(a), 0 * a]]
    for k in np.linspace(.08, 1, 8): S.append(C * (1 - k) + E * k - ED * .010 * np.sin(np.pi * k) ** .8)
    v, T = loft(S, True); o.add('bucket', v, None, None, facing(v, T, ED), angle=40); K = Polygon(cs + u * r[:, None]).buffer(1e-5); rest = G.difference(K); rest = [q for q in getattr(rest, 'geoms', [rest]) if q.area > 1.2e-4]; top = max(rest, key=lambda q: q.centroid.y); low = min(rest, key=lambda q: q.centroid.x)
    e = pq(E); k = np.r_[np.arange(len(a)), 0]; ring = [sunk(e[k] + u[k] * b, .0068 - h) for b, h in ((-.0012, -.0004), (0., .0010), (.0014, .0006), (.0016, -.004))]; v, T = loft(ring); o.add('chrome', v, None, None, facing(v, T, ED), angle=60)           # bright line of the arc
    rng = np.random.default_rng(5)
    def field(g, base, w, h, tilt, curve, name, turn=0.):
        """reflector made of small mirrors: base(q) = depth under the lens"""
        L = cells(g, w, h, turn); q = np.concatenate([x[0] for x in L]); e = 6e-4; P = sunk(q, base(q)); dx = sunk(q + (e, 0), base(q + (e, 0))) - sunk(q - (e, 0), base(q - (e, 0))); dy = sunk(q + (0, e), base(q + (0, e))) - sunk(q - (0, e), base(q - (0, e))); n = unit(np.cross(dx, dy)); n *= np.sign(n @ ED)[:, None]; i = 0
        for x, uu, R in L:
            m_ = len(x); s = slice(i, i + m_); i += m_; k = rng.normal(0, tilt, 2) - uu * curve; nn = unit(n[s] + k[:, :1] * EX + k[:, 1:] * UP); t = facing(P[s], np.arange(m_).reshape(-1, 3), ED); o.add(name(x.mean(0)), P[s], nn, x * 8, t)
    deep = lambda g, a_, b_, c_: (lambda q: a_ + b_ * (1 - np.exp(-shapely.distance(shapely.points(q), g.exterior) / c_)))
    b = pq(BULB[None])[0]; field(top, deep(top, .0068, .030, .014), .0072, .0095, .16, .30, lambda c: 'orange' if np.linalg.norm((c - b - (.004, -.016)) / (1., 1.7)) < .021 and rng.random() < .45 else 'mirr')
    c1 = pq(C1[None])[0]; field(low.difference(affinity.scale(Point(*c1).buffer(R1 * .92, 24), np.cos(A), 1)), deep(low, .0068, .012, .009), .006, .006, 0., 0., lambda c: 'bucket')
    # turn signal bulb
    z = float((sunk(b[None], deep(top, .0068, .030, .014)(b[None])))[0, 2]); c = np.array([BULB[0], BULB[1], z]); v, T = lathe([(-.004, .0165), (.003, .0150), (.004, .0100)][::1], 24, 'z', c); o.add('trim', v, None, None, facing(v, T, (0, 0, 1)), angle=50); v, T = lathe([(.0, .0088), (.017, .0088), (.0225, .0066), (.0252, .0034), (.0258, .0002)], 20, 'z', c); o.add('orange', v, None, None, facing(v, T, v[T].mean(1) - c), angle=60)
    # big bowl with its fluted fields, hole and capped bulb
    U1, U2 = box(-.93, .47, -.10, .80), box(-.96, .16, -.08, .47); L_ = Polygon([(-1.1, -.42), (-.75, -.56), (-.30, -.62), (.16, -.70), (.22, -1.1), (-1.1, -1.1)]); O_ = box(.06, -1.1, 1.1, 1.1); dish = Point(-.52, -.18).buffer(.33)
    bowl(o, C0 - (0, 0, .002), R0 * .998, D0, [(U1, .105, .62, 4, 'bowl'), (U2, .105, .62, 4, 'bowl'), (L_, .074, .60, 10, 'bowl'), (dish, .68, .45, 0, 'bowl'), (O_, .165, .26, 9, 'bowl')], 'bowl', SL, TOP)
    h = C0 + np.r_[TOP * R0, -.002 - D0 * (1 - (TOP ** 2).sum()) + R0 * TOP @ SL]; v, T = lathe([(.0036, .0205), (.0046, .0190), (.0030, .0150), (-.004, .0140)], 32, 'z', h); o.add('trim', v, None, None, facing(v, T, (0, 0, 1)), angle=50); v, T = lathe([(.000, .0080), (.022, .0080)], 20, 'z', h); o.add('bulb', v, None, None, facing(v, T, (v[T].mean(1) - h) * (1, 1, 0)), angle=70); v, T = lathe([(.019, .0092), (.0205, .0106), (.036, .0106), (.0405, .0088), (.0432, .0052), (.0441, .0002)], 28, 'z', h); o.add('chrome', v, None, None, facing(v, T, v[T].mean(1) - h - (0, 0, .025)), angle=50)
    # position lamp: ring, dark gap, fluted glass
    v, T = lathe([(-.040, R1), (.0, R1), (.0036, R1 - .0020), (.0042, R1 - .0040), (.0030, R1 - .0062), (-.0020, R1 - .0068)], 40, 'z', C1); o.add('chrome', v, None, None, facing(v, T, np.where((np.linalg.norm((v[T].mean(1) - C1)[:, :2], axis=1) > R1 - .0010)[:, None], (v[T].mean(1) - C1) * (1, 1, 0), (0, 0, 1.))), angle=45); v, T = lathe([(-.0020, R1 - .0066), (-.0060, R1 - .0090), (-.0062, R1 - .0095)], 40, 'z', C1); o.add('trim', v, None, None, facing(v, T, (0, 0, 1)), angle=60)
    bowl(o, C1 - (0, 0, .0040), R1 - .0088, -.0035, [(box(-1.1, -1.1, 1.1, 1.1), .17, .55, 0, 'pos')], 'pos')
    return dict(rim=float(((on(pq(C)) - C) @ ED).min()), ring=float(((on(c1[None]) - C1) @ ED)[0]), turn=float(((on(b[None]) - c) @ ED)[0]))


if __name__ == '__main__':
    import body; o = body.Out(); print(head(o, body.HEAD)); print({k: sum(len(q[3]) for q in L) for k, L in o.items()})
