"""meshkit.py : small mesh tools: cut a surface along outlines, push parts in, simple solids"""
import numpy as np, shapely, triangle
from shapely.geometry import Polygon, LineString, box
from scipy.interpolate import splprep, splev


def smooth_outline(pts, step=.010, corner=None, closed=True):
    """closed outline: straight between corners, smooth elsewhere. corner = set of point numbers that stay sharp (None = all smooth)"""
    p = np.array(pts, float); n = len(p)
    if corner is None or not len(corner):
        q = np.r_[p, p[:1]]; tck, _ = splprep(q.T, s=0, per=True); m = max(12, int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / step)); return np.array(splev(np.linspace(0, 1, m, endpoint=False), tck)).T
    c = sorted(corner); out = []
    for a, b in zip(c, c[1:] + [c[0] + n]):
        q = p[np.arange(a, b + 1) % n]; L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); m = max(2, int(L / step) + 1)
        if len(q) == 2: s = q[0] + (q[1] - q[0]) * np.linspace(0, 1, m)[:, None]
        else: tck, _ = splprep(q.T, s=0, k=min(3, len(q) - 1)); s = np.array(splev(np.linspace(0, 1, m), tck)).T
        out.append(s[:-1])
    return np.concatenate(out)


def rounded(pts, r, step=.006): g = Polygon(pts).buffer(0); g = g.buffer(-r, join_style=2).buffer(r, quad_segs=6); return np.array(g.exterior.coords)[:-1]


def tri_poly(g):
    """triangles (list of (3,2)) of a shapely polygon without new points on its edges"""
    out = []
    for q in (g.geoms if hasattr(g, 'geoms') else [g]):
        if q.geom_type != 'Polygon' or q.area < 1e-11: continue
        rings = [np.array(q.exterior.coords)[:-1]] + [np.array(i.coords)[:-1] for i in q.interiors]
        if len(rings) == 1 and len(rings[0]) == 3: out.append(rings[0]); continue
        v, s, h = [], [], []
        for k, r in enumerate(rings):
            o = sum(len(x) for x in v); v.append(r); m = len(r); s += [(o + i, o + (i + 1) % m) for i in range(m)]
            if k: h.append(np.array(Polygon(r).representative_point().coords)[0])
        d = dict(vertices=np.concatenate(v), segments=np.array(s)); d.update(holes=np.array(h)) if h else None; t = triangle.triangulate(d, 'pQ'); out += list(t['vertices'][t['triangles']])
    return out


class Surf:
    """triangles with a label each"""
    def __init__(s, V, T, L=None): s.V, s.T = np.asarray(V, float), np.asarray(T, int); s.L = np.array(['paint'] * len(s.T), dtype='U16') if L is None else np.asarray(L, dtype='U16')
    def copy(s): return Surf(s.V.copy(), s.T.copy(), s.L.copy())
    def centre(s): return s.V[s.T].mean(1)
    def fnormal(s): a = s.V[s.T]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)

    def cut(s, poly, ax, where, label, only=('paint',), onto=None):
        """splits the triangles along the outline (seen along the third axis) and labels the inner ones. where(centres, normals) -> mask of triangles that take part"""
        P = poly if isinstance(poly, shapely.Geometry) else Polygon(poly).buffer(0); shapely.prepare(P); C, N = s.centre(), s.fnormal(); k = np.isin(s.L, only) & where(C, N); M3 = np.eye(3)[list(ax)] if np.ndim(ax) == 1 else np.asarray(ax, float); tri = s.V[s.T] @ M3.T
        x0, y0, x1, y1 = P.bounds; k &= (tri[:, :, 0].max(1) > x0) & (tri[:, :, 0].min(1) < x1) & (tri[:, :, 1].max(1) > y0) & (tri[:, :, 1].min(1) < y1); I = np.flatnonzero(k)
        if not len(I): return s
        G = shapely.polygons(tri[I]); ins = shapely.contains(P, G); cr = shapely.intersects(P.boundary, G) & ~ins; s.L[I[ins]] = label; drop, nv, nt, nl = [], [], [], []; base = len(s.V)
        area = shapely.area(G)
        for i, g in zip(I[cr], np.flatnonzero(cr)):
            t = tri[i]; a = G[g]
            if area[g] < 1e-9:
                if P.contains(a.centroid): s.L[i] = label
                continue
            if not a.is_valid: continue
            A, B = a.intersection(P), a.difference(P); e1, e2 = t[1] - t[0], t[2] - t[0]; M = np.linalg.inv(np.c_[e1, e2]); X = s.V[s.T[i]]; sg = np.sign(np.cross(e1, e2)); pieces = [(q, label) for q in tri_poly(A)] + [(q, s.L[i]) for q in tri_poly(B)]
            if not any(l == label for _, l in pieces): continue
            drop.append(i)
            for q, l in pieces:
                if abs(np.cross(q[1] - q[0], q[2] - q[0])) < 1e-12: continue
                if np.sign(np.cross(q[1] - q[0], q[2] - q[0])) != sg: q = q[::-1]
                w = (q - t[0]) @ M.T; o = base + len(nv) * 3; nv.append(X[0] + w[:, :1] * (X[1] - X[0]) + w[:, 1:] * (X[2] - X[0])); nt.append((o, o + 1, o + 2)); nl.append(l)
        if drop:
            nv = np.concatenate(nv); near = np.linalg.norm(nv[:, None] - 0, axis=-1) if False else None
            if onto is not None: nv = onto(nv)
            keep = np.ones(len(s.T), bool); keep[drop] = False; s.V = np.r_[s.V, nv]; s.T = np.r_[s.T[keep], np.array(nt)]; s.L = np.r_[s.L[keep], np.array(nl, dtype='U16')]; s.weld()
        return s

    def weld(s, tol=2e-6):
        q = np.round(s.V / tol).astype(np.int64); _, i, inv = np.unique(q, axis=0, return_index=True, return_inverse=True); s.V = s.V[i]; s.T = inv.reshape(-1)[s.T]; ok = (s.T[:, 0] != s.T[:, 1]) & (s.T[:, 1] != s.T[:, 2]) & (s.T[:, 0] != s.T[:, 2]); s.T, s.L = s.T[ok], s.L[ok]; return s

    def drop(s, *labels): k = ~np.isin(s.L, labels); s.T, s.L = s.T[k], s.L[k]; return s

    def part(s, *labels):
        k = np.isin(s.L, labels); T = s.T[k]; u, inv = np.unique(T, return_inverse=True); return s.V[u].copy(), inv.reshape(-1, 3), u

    def border(s, *labels):
        """directed edges of the part that have no neighbour inside it (part on the left side of the edge)"""
        T = s.T[np.isin(s.L, labels)]; e = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]; key = set(map(tuple, e)); return np.array([q for q in map(tuple, e) if (q[1], q[0]) not in key])


def chain(edges):
    """directed edges -> list of point loops (closed) or strips"""
    nx = {}
    for a, b in edges: nx.setdefault(a, []).append(b)
    st = {b for _, b in edges}; starts = [a for a in nx if a not in st]; out = []
    for a in starts + list(nx):
        while nx.get(a):
            L = [a]
            while nx.get(L[-1]):
                b = nx[L[-1]].pop(); L.append(b)
                if b == a: break
            out.append(L)
    return out


def merge(parts):
    V, T, o = [], [], 0
    for v, t in parts: V.append(v); T.append(np.asarray(t) + o); o += len(v)
    return np.concatenate(V), np.concatenate(T)


def mirror(v, t): return v * (-1, 1, 1), np.asarray(t)[:, ::-1]


def boxm(c, s, R=None):
    v = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s; v = v if R is None else v @ np.asarray(R).T; q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]; V, T = [], []
    for a in q: o = len(V); V += [v[i] for i in a]; T += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    return np.array(V) + c, np.array(T)


def rbox(c, s, r, n=4, R=None):
    """box with round edges"""
    s = np.asarray(s, float); r = min(r, s.min() / 2 - 1e-4); m = 2 * (n + 1); g = np.r_[-np.cos(np.linspace(0, np.pi / 2, n + 1)), np.sin(np.linspace(0, np.pi / 2, n + 1))]; V, T = [], []
    for ax in range(3):
        for sg in (-1, 1):
            o = len(V); a, b = [(1, 2), (2, 0), (0, 1)][ax]; ang = np.r_[np.linspace(-np.pi / 4, 0, n // 2 + 1), np.linspace(0, np.pi / 4, n // 2 + 1)]; sd = np.r_[-np.ones(n // 2 + 1), np.ones(n // 2 + 1)]; k = len(ang)
            for i in range(k):
                for j in range(k): d = np.zeros(3); d[ax] = sg; d[a] = np.tan(ang[i]); d[b] = np.tan(ang[j]); d /= np.linalg.norm(d); base = np.zeros(3); base[ax] = sg * (s[ax] / 2 - r); base[a] = sd[i] * (s[a] / 2 - r); base[b] = sd[j] * (s[b] / 2 - r); V.append(base + d * r)
            for i in range(k - 1):
                for j in range(k - 1): p = [o + i * k + j, o + (i + 1) * k + j, o + (i + 1) * k + j + 1, o + i * k + j + 1]; p = p if sg > 0 else p[::-1]; T += [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
    V = np.array(V); V = V if R is None else V @ np.asarray(R).T; return V + c, np.array(T)


def lathe(prof, n=32, axis='x', c=(0, 0, 0), a0=0., a1=2 * np.pi):
    """profile (h, r) turned round an axis; with h growing the surface faces away from the axis"""
    prof = np.array(prof, float); full = abs(a1 - a0 - 2 * np.pi) < 1e-6; an = np.linspace(a0, a1, n + 1); V = np.array([[(h, r * np.cos(a), r * np.sin(a)) for h, r in prof] for a in an]).reshape(-1, 3); k = len(prof); T = []
    for i in range(n):
        for j in range(k - 1): p = [i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1]; T += [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
    V = V[:, {'x': (0, 1, 2), 'y': (2, 0, 1), 'z': (1, 2, 0)}[axis]] + c; T = np.array(T); a = V[T]; ok = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) > 1e-10; return V, T[ok]


def tube(path, r, n=10, closed=False, cap=True):
    """round bar along points; r one number or one per point"""
    p = np.array(path, float); m = len(p); r = np.ones(m) * r; t = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); u = np.cross(t[0], (0, 1, 0) if abs(t[0][1]) < .9 else (1, 0, 0)); V = []
    for i in range(m):
        u = u - t[i] * (u @ t[i]); u /= np.linalg.norm(u); w = np.cross(t[i], u); a = np.linspace(0, 2 * np.pi, n, endpoint=False); V.append(p[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    V = np.concatenate(V); T = []
    for i in range(m if closed else m - 1):
        for j in range(n): a, b = i * n + j, i * n + (j + 1) % n; c, d = (i + 1) % m * n + (j + 1) % n, (i + 1) % m * n + j; T += [(a, b, c), (a, c, d)]
    if cap and not closed: o = len(V); V = np.r_[V, p[:1], p[-1:]]; T += [(o, (j + 1) % n, j) for j in range(n)] + [(o + 1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n) for j in range(n)]
    return V, np.array(T)


def loft(rows, closed=False):
    """rows of points (same count) -> surface"""
    R = np.array(rows, float); n, m, _ = R.shape; T = []
    for i in range(n - 1):
        for j in range(m if closed else m - 1): a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j; T += [(a, b, c), (a, c, d)]
    return R.reshape(-1, 3), np.array(T)


def flat(poly, to3, step=None):
    """filled flat shape: shapely polygon or points -> to3(points2) gives 3D"""
    g = poly if isinstance(poly, shapely.Geometry) else Polygon(poly).buffer(0); q = np.concatenate(tri_poly(g)); return to3(q), np.arange(len(q)).reshape(-1, 3)
