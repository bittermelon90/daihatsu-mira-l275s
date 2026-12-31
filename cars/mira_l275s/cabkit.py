"""cabkit.py : tools for the cabin. A part = triangles + a place in one common picture (atlas, uv in metres first) + ink (lines, letters, patterns) that is later drawn on it.
Axes: +x left, +y up, +z forward. Triangles are wound so that cross(b-a, c-a) points outward."""
import numpy as np, shapely, triangle
from shapely.geometry import Polygon, LineString, Point, box
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import kn5car as K
from meshkit import loft, lathe, tube, boxm, rbox, rounded, tri_poly, smooth_outline

unit = lambda a: np.asarray(a, float) / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
RX = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
RY = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
RZ = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def ell(c, a, b, n=36, p=2.): t = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[c[0] + a * np.sign(np.cos(t)) * abs(np.cos(t)) ** (2 / p), c[1] + b * np.sign(np.sin(t)) * abs(np.sin(t)) ** (2 / p)]


def smooth(v, t, angle, uv):
    """normals over the edges of touching triangles, also where only the picture has a joint"""
    v, t = np.asarray(v, float), np.asarray(t, int); u, w = np.unique(np.round(v, 6), axis=0, return_inverse=True)[:2]; w = w.ravel(); tw = w[t]; ok = np.linalg.norm(np.cross(u[tw[:, 1]] - u[tw[:, 0]], u[tw[:, 2]] - u[tw[:, 0]]), axis=1) > 1e-13; t, tw = t[ok], tw[ok]
    V, N, T, _ = K.smooth_normals(u, tw, angle); M = len(v); k, i = np.unique(T.astype(np.int64) * M + t, return_inverse=True); return V[k // M], N[k // M], i.reshape(-1, 3), None if uv is None else np.asarray(uv, float)[k % M]


def weld(v, t): u, w = np.unique(np.round(np.asarray(v, float), 6), axis=0, return_inverse=True)[:2]; return u, w.ravel()[np.asarray(t, int)]


def boxuv(V, N, T, lab=None):
    """places in the picture by looking at the part from six sides (never mirrored). lab = side of every triangle (axis * 2 + 1 for the plus side), else taken from its direction"""
    if lab is None: f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); ax = abs(f).argmax(1); lab = ax * 2 + (f[np.arange(len(f)), ax] > 0)
    k, i = np.unique(T * 6 + np.asarray(lab)[:, None], return_inverse=True); T2 = i.reshape(-1, 3); la = k % 6; V2, N2 = V[k // 6], N[k // 6]; A = np.array([(2, 1), (2, 1), (0, 2), (0, 2), (0, 1), (0, 1)])[la]; g = np.array([(1, -1), (-1, -1), (1, -1), (-1, -1), (-1, -1), (1, -1)])[la]
    q = V2[np.arange(len(k))[:, None], A] * g; e = np.r_[T2[:, [0, 1]], T2[:, [1, 2]]]; c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(k), len(k))), directed=False)[1]; return V2, N2, T2, q, c[T2[:, 0]]


def solid(v, t):
    """turns a closed (or nearly closed) part the right way out"""
    v, t = np.asarray(v, float), np.asarray(t, int); a = v[t] - v[np.unique(t)].mean(0); return t if np.einsum('ij,ij->i', a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() > 0 else t[:, ::-1]


def facing(v, t, out):
    v, t = np.asarray(v, float), np.asarray(t, int); a = v[t]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); d = out(a.mean(1)) if callable(out) else np.asarray(out, float); return t if (n * d).sum() > 0 else t[:, ::-1]


class Cab:
    """collects the parts. cls = colour class, g = group (body, wheel, lever), d = sharpness in the picture (1 = as the dashboard)"""
    def __init__(s, d=1., g='body', fixed=()): s.P = []; s.d, s.g = d, g; s.fixed = set(fixed)          # fixed = classes that may not be turned in the picture (cloth with ribs)

    def add(s, cls, v, t, uv=None, out=None, angle=40, d=None, ink=(), g=None, inkmap=None, both=False, lr=True, lab=None):
        """out: None or 'solid' = closed part, 'keep' = triangles are already right, else a direction or a function of the place. uv in metres (else the part is seen from six sides); a mirrored picture is turned round here"""
        t = np.asarray(t, int) if isinstance(out, str) and out == 'keep' else solid(v, t) if out is None or isinstance(out, str) else facing(v, t, out); im = inkmap or (lambda a: np.asarray(a, float))
        if lab is not None: q, w = weld(v, t); ok = np.linalg.norm(np.cross(q[w[:, 1]] - q[w[:, 0]], q[w[:, 2]] - q[w[:, 0]]), axis=1) > 1e-13; V, N, T, _ = K.smooth_normals(q, w[ok], angle); V, N, T, U, I = boxuv(V, N, T, np.asarray(lab)[ok])
        elif uv is None: V, N, T, U = smooth(v, t, angle, None); V, N, T, U, I = boxuv(V, N, T)
        else:
            V, N, T, U = smooth(v, t, angle, uv); I = np.zeros(len(T), int); a = U[T]
            if np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]).sum() > 0: U = U * (-1, 1); im = (lambda f: lambda a: f(a) * (-1, 1))(im)
        s.P.append(dict(c=cls, v=V, n=N, t=T, u=U, i=I, d=d or s.d, ink=list(ink), map=im, g=g or s.g, lr=lr, six=uv is None, fix=cls in s.fixed))
        if both: s.add(cls, v, np.asarray(t)[:, ::-1], uv, 'keep', angle, d, ink, g, inkmap, False, lr)

    def pillow(s, cls, size, r, f, grid=(10, 10, 10), n=4, **k):
        """rounded box with a fine net; f(points) moves the net to its place (seats, pads)"""
        h = np.asarray(size, float) / 2; V, T, L = [], [], []; o = 0
        for ax in range(3):
            a, b = [(1, 2), (2, 0), (0, 1)][ax]; q = [(np.r_[np.linspace(-np.pi / 4, 0, n + 1), np.zeros(grid[k_] - 1), np.linspace(0, np.pi / 4, n + 1)], np.r_[np.full(n + 1, r - h[k_]), np.linspace(r - h[k_], h[k_] - r, grid[k_] + 1)[1:-1], np.full(n + 1, h[k_] - r)]) for k_ in (a, b)]
            for sg in (-1, 1):
                A, B = np.meshgrid(q[0][0], q[1][0], indexing='ij'); C = np.zeros(A.shape + (3,)); C[..., a], C[..., b] = np.meshgrid(q[0][1], q[1][1], indexing='ij'); C[..., ax] = sg * (h[ax] - r); D = np.zeros_like(C); D[..., ax] = sg; D[..., a], D[..., b] = np.tan(A), np.tan(B); V.append((C + unit(D) * r).reshape(-1, 3)); i = np.arange(A.size).reshape(A.shape) + o; o += A.size; p = [i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]; p = p if sg > 0 else p[::-1]; T += [np.c_[p[0], p[1], p[2]], np.c_[p[0], p[2], p[3]]]; L += [np.full(2 * len(p[0]), ax * 2 + (sg > 0))]
        v, t = np.concatenate(V), np.concatenate(T); s.add(cls, f(v), t, None, 'keep', k.pop('angle', 60), lab=np.concatenate(L), **k)

    def sheet(s, cls, rows, out, closed=False, ink=(), uvs=(1, 1), **k):
        """surface through rows of points; the picture follows the lengths along rows and columns. ink places: (metres along the row, metres down the rows)"""
        R = np.array(rows, float); R = np.concatenate([R, R[:, :1]], 1) if closed else R; v, t = loft(R); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=1), axis=2).mean(0))]; w = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=2).mean(1))]; uv = np.stack(np.meshgrid(u * uvs[0], w * uvs[1]), -1).reshape(-1, 2)
        s.add(cls, v, t, uv, out, ink=ink(u, w) if callable(ink) else ink, **k); return u, w

    def panel(s, cls, poly, S, out, r=.004, depth=.012, step=.025, ink=(), d=None, angle=55, rise=None, flip=True, sk=.35, g=None, lr=True, skirt=True):
        """plate on the surface S(a, b): outline (with holes) in the plane (a, b), edges rounded with radius r, sides go depth into the surface. flip: the picture runs against a (for the viewer who looks to +z)"""
        P = poly if isinstance(poly, shapely.Geometry) else Polygon(poly).buffer(0); P = shapely.geometry.polygon.orient(max(P.geoms, key=lambda q: q.area) if hasattr(P, 'geoms') else P); P = shapely.segmentize(P.simplify(2e-5), step); rg = [P.exterior] + list(P.interiors); pts, seg = [], []; n0 = 0
        for q in rg: c = np.array(q.coords)[:-1]; pts.append(c); m = len(c); seg += [(n0 + i, n0 + (i + 1) % m) for i in range(m)]; n0 += m
        nb = n0
        for p in np.radians([30, 60, 90]) if r > .0022 else np.radians([90]):
            G = P.buffer(-r * (1 - np.cos(p)), quad_segs=3).simplify(3e-5)
            for h in (G.geoms if hasattr(G, 'geoms') else [G]):
                if h.is_empty or h.area < 1e-8: continue
                for q in [h.exterior] + list(h.interiors): c = np.array(shapely.segmentize(LineString(q.coords), step).coords)[:-1]; pts.append(c); m = len(c); seg += [(n0 + i, n0 + (i + 1) % m) for i in range(m)]; n0 += m
        D = dict(vertices=np.concatenate(pts), segments=np.array(seg)); hol = [np.array(Polygon(q).representative_point().coords)[0] for q in P.interiors]
        if hol: D['holes'] = np.array(hol)
        m = triangle.triangulate(D, 'pq15a%.8fYY' % (step * step * .6)); q, t = m['vertices'], m['triangles']; e = 1e-4; X = S(q[:, 0], q[:, 1]); Sa, Sb = S(q[:, 0] + e, q[:, 1]) - X, S(q[:, 0], q[:, 1] + e) - X; N = unit(np.cross(Sa, Sb)); sg = 1 if (N * (out(X) if callable(out) else np.asarray(out, float))).sum() > 0 else -1; N = N * sg
        dist = shapely.distance(P.boundary, shapely.points(q)); c = 1 - np.clip(dist / r, 0, 1); X = X - N * (r * (1 - np.sqrt((1 - c * c).clip(0, 1))))[:, None]
        if rise is not None: X = X + N * rise(q[:, 0], q[:, 1])[:, None]
        V, T, U = [X], [t], [q]; o = len(X); k = 0
        if skirt and depth > r:
            for L in rg:
                n = len(L.coords) - 1; i = np.arange(k, k + n); j = np.r_[i[1:], i[:1]]; c = q[i]; tg = unit(np.roll(c, -1, 0) - np.roll(c, 1, 0)); V.append(X[i] - N[i] * (depth - r)); U.append(c + np.c_[tg[:, 1], -tg[:, 0]] * sk * min(depth - r, .03)); a = np.arange(o, o + n); b = np.r_[a[1:], a[:1]]; T += [np.c_[i, a, j], np.c_[a, b, j]]; o += n; k += n
        T = np.concatenate(T); T = T if sg > 0 else T[:, ::-1]; mp = lambda a: np.asarray(a, float) * ((-1, -1) if flip else (1, -1)); s.add(cls, np.concatenate(V), T, mp(np.concatenate(U)), 'keep', angle, d, ink, g, mp, False, lr)

    def lathe(s, cls, prof, n, c, R=None, **k): v, t = lathe(prof, n, 'z', (0, 0, 0)); s.add(cls, v @ (np.eye(3) if R is None else np.asarray(R)) + c, t, **k)          # profile (height along the third row of R, radius)
    def box(s, cls, c, size, r=0., R=None, n=2, **k): v, t = rbox((0, 0, 0), size, r, n) if r > 0 else boxm((0, 0, 0), size); s.add(cls, v @ (np.eye(3) if R is None else np.asarray(R)) + c, t, angle=k.pop('angle', 50), **k)
    def tube(s, cls, path, r, n=8, **k): v, t = tube(path, r, n, k.pop('closed', False)); s.add(cls, v, t, angle=k.pop('angle', 60), **k)
    def disc(s, cls, c, R, poly, h=0., flip=False, **k):
        """flat picture plate in the frame R (rows: right, up, towards the viewer)"""
        q = np.concatenate(tri_poly(poly if isinstance(poly, shapely.Geometry) else Polygon(poly).buffer(0))); s.add(cls, c + q[:, :1] * R[0] + q[:, 1:] * R[1] + R[2] * h, np.arange(len(q)).reshape(-1, 3), q * (1, -1), R[2], inkmap=lambda a: np.asarray(a, float) * (1, -1), **k)


def pack(P, size=4096, px=1700., gap=4):
    """gives every island its place in the picture; px = pixels per metre at sharpness 1. Returns the scale that fits"""
    L = []
    for n, p in enumerate(P):
        for i in np.unique(p['i']): u = p['u'][np.unique(p['t'][p['i'] == i])]; lo, hi = u.min(0), u.max(0); L.append((n, i, lo, (hi - lo) * p['d']))
    s = px
    while True:
        R = []
        for n, i, lo, wh in L: w, h = np.ceil(wh * s).astype(int) + 2 * gap; r = h > w and not P[n].get('fix'); R.append((h, w, True) if r else (w, h, False))
        order = sorted(range(len(R)), key=lambda k: -R[k][1]); sky = [(0, 0, size)]; pos = {}; ok = True                             # skyline: (x, y, width)
        for k in order:
            w, h, _ = R[k]; best = None
            if w > size: ok = False; break
            for a in range(len(sky)):
                x = sky[a][0]
                if x + w > size: break
                y, b, left = 0, a, w
                while left > 0: y = max(y, sky[b][1]); left -= sky[b][2]; b += 1
                if y + h <= size and (best is None or (y, x) < best[:2]): best = (y, x, a)
            if best is None: ok = False; break
            y, x, a = best; pos[k] = (x, y); new = [q for q in sky if q[0] < x]; new.append((x, y + h, w))
            for q in sky[a:]:
                e = q[0] + q[2]
                if e > x + w: new.append((max(q[0], x + w), q[1], e - max(q[0], x + w)))
            sky = [new[0]]
            for q in new[1:]: sky[-1:] = [(sky[-1][0], sky[-1][1], sky[-1][2] + q[2])] if q[1] == sky[-1][1] else [sky[-1], q]
        if ok: break
        s *= .97
    for p in P: p['uv'] = np.zeros_like(p['u']); p['rect'] = {}
    for k, (n, i, lo, wh) in enumerate(L):
        p = P[n]; x, y = pos[k]; w, h, r = R[k]; f = s * p['d']; j = np.unique(p['t'][p['i'] == i]); q = (p['u'][j] - lo) * f; H = (p['u'][j].max(0) - lo)[1] * f
        A = np.array([[f, 0, x + gap - lo[0] * f], [0, f, y + gap - lo[1] * f]]) if not r else np.array([[0, -f, x + gap + H + lo[1] * f], [f, 0, y + gap - lo[0] * f]]); p['uv'][j] = (p['u'][j] @ A[:, :2].T + A[:, 2]) / size; p['rect'][int(i)] = dict(x=x, y=y, w=w, h=h, turned=r, lo=lo, f=f, gap=gap)
    return s
