"""cabpaint.py : draws the common picture of the cabin from the parts of interior.py: colour, joints, seams, letters and signs, their relief, the soft light of bake.py, and the tiled grains (plastic, cloth, felt, leather). Everything is drawn by numbers."""
import numpy as np, cv2, shapely
from shapely.geometry import LineString, Polygon, Point
from shapely import affinity
import textures as TX
import cabkit as CK
SIZE = 4096


def _font(px):
    from PIL import ImageFont
    for f in ('arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try: return ImageFont.truetype(f, max(4, int(round(px))))
        except OSError: pass
    return ImageFont.load_default()


def _arrow(a, b, w=.16, h=.34):
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]); m = b - d * h * 1.1; return [LineString([a, m]).buffer(w / 2, cap_style=2), Polygon([b, m + n * h * .62, m - n * h * .62])]


def _wave(x, y0, y1, w=.15, k=.16): t = np.linspace(0, 1, 24); return LineString(np.c_[x + k * np.sin(t * 2 * np.pi), y0 + (y1 - y0) * t]).buffer(w / 2)


def sign(kind):
    """signs in a square of -1 .. 1, x to the right, y up"""
    L = lambda p, w=.15: LineString(p).buffer(w / 2); ring = lambda c, r, w=.15: Point(c).buffer(r + w / 2).difference(Point(c).buffer(r - w / 2)); G = []
    if kind == 'hazard': t = Polygon([(-1, -.8), (1, -.8), (0, .95)]); G = [t.buffer(.02).difference(t.buffer(-.17)), t.buffer(-.34).difference(t.buffer(-.44))]
    elif kind == 'rear': b = Polygon([(-1, -.62), (1, -.62), (1, .55), (-1, .55)]).buffer(.05); G = [b.difference(b.buffer(-.15))] + [_wave(x, -.95, .20, .14, .10) for x in (-.5, 0, .5)] + [Polygon([(x - .20, .14), (x + .20, .14), (x, .44)]) for x in (-.5, 0, .5)]
    elif kind == 'beam': d = Polygon(np.r_[[(0, -.62), (0, .62)], np.c_[.80 * np.cos(q := np.linspace(np.pi / 2, -np.pi / 2, 20)), .62 * np.sin(q)]]); G = [d.difference(d.buffer(-.15))] + [L([(-.22, y), (-1, y - .28)], .14) for y in (.52, .18, -.16, -.50)]
    elif kind == 'turn': G = [Polygon([(-1, 0), (-.45, .55), (-.45, .22), (-.08, .22), (-.08, -.22), (-.45, -.22), (-.45, -.55)])]; G += [affinity.scale(G[0], -1, 1, origin=(0, 0))]
    elif kind == 'wiper': a = np.radians(np.linspace(35, 145, 24)); f = lambda r: np.c_[r * np.cos(a), r * np.sin(a) - .55]; p = Polygon(np.r_[f(1.45), f(.55)[::-1]]); G = [p.difference(p.buffer(-.13)), L([(.05, -.85), (-.45, .55)], .13), Point(.05, -.85).buffer(.13)]
    elif kind == 'fan': G = [affinity.rotate(affinity.translate(Point(0, 0).buffer(1), .34, .30), k, origin=(0, 0)) for k in ()]; b = affinity.translate(affinity.scale(Point(0, 0).buffer(1), .30, .44), .26, .48); G = [affinity.rotate(b, k, origin=(0, 0)) for k in (0, 90, 180, 270)] + [Point(0, 0).buffer(.16)]
    elif kind in ('face', 'both', 'feet', 'mix', 'wind'):
        if kind != 'wind': G = [Point(.10, .72).buffer(.20), L([(.10, .42), (.14, -.18)], .24), L([(.14, -.20), (-.34, -.14)], .20), L([(-.34, -.14), (-.46, -.72)], .16)]
        if kind in ('face', 'both'): G += _arrow((-.98, .50), (-.28, .50), .13, .28)
        if kind in ('feet', 'both', 'mix'): G += _arrow((-.98, -.32), (-.62, -.86), .13, .28)
        if kind == 'mix': G += [_wave(x, .05, .95, .12, .10) for x in (.62, .92)]
        if kind == 'wind': a = np.radians(np.linspace(50, 130, 20)); f = lambda r: np.c_[r * np.cos(a), r * np.sin(a) - 1.05]; p = Polygon(np.r_[f(1.9), f(.95)[::-1]]); G = [p.difference(p.buffer(-.14))] + [_wave(x, -.80, .45, .13, .10) for x in (-.36, 0, .36)]
    elif kind == 'window': p = Polygon([(-.95, -.45), (.95, -.45), (.95, .10), (.30, .70), (-.95, .70)]).buffer(.04); G = [p.difference(p.buffer(-.15))] + _arrow((0, -.30), (0, .50), .14, .30)
    elif kind == 'lock': p = Polygon([(-.62, -.80), (.62, -.80), (.62, .10), (-.62, .10)]); G = [p.buffer(.05), LineString([(-.36, .10), (-.36, .50), (-.20, .78), (.20, .78), (.36, .50), (.36, .10)]).buffer(.10)]
    elif kind == 'mirror': p = affinity.scale(Point(0, 0).buffer(1), .92, .60); G = [p.difference(p.buffer(-.15)), L([(-.92, -.2), (-1.05, -.75)], .16)]
    elif kind == 'noseat': G = [ring((0, 0), .88, .16), L([(-.62, .62), (.62, -.62)], .15), Point(.10, .42).buffer(.16), L([(.12, .20), (.18, -.32), (-.30, -.30)], .17)]
    return shapely.union_all([g for g in G if not g.is_empty])


def island(p, rc, col):
    """colour and relief (pixels) of one island, not yet turned"""
    f, lo, g = rc['f'], rc['lo'], rc['gap']; w, h = (rc['h'], rc['w']) if rc['turned'] else (rc['w'], rc['h']); C = np.empty((h, w, 3), np.float32); C[:] = col; H = np.zeros((h, w), np.float32); mp = p['map']; px = lambda a: (mp(np.atleast_2d(np.asarray(a, float))[:, :2]) - lo) * f + g - .5
    def mask(G):
        """picture (0..1) of a flat shape given in pixels and where it lies"""
        if G.is_empty: return None
        x0, y0, x1, y1 = G.bounds; x0, y0, x1, y1 = max(0, int(x0) - 1), max(0, int(y0) - 1), min(w, int(x1) + 3), min(h, int(y1) + 3)
        if x1 <= x0 or y1 <= y0: return None
        k = 4; m = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8); q = lambda r: np.int32(np.round(((np.array(r.coords) - (x0, y0) + .5) * k - .5) * 16))
        for a in (G.geoms if hasattr(G, 'geoms') else [G]):
            if a.geom_type == 'Polygon': cv2.fillPoly(m, [q(a.exterior)] + [q(i) for i in a.interiors], 255, cv2.LINE_8, 4)
        return cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255., (slice(y0, y1), slice(x0, x1))
    def put(G, c, relief=0.):
        r = mask(G)
        if r is None: return
        m, s = r; m3 = m[..., None]; C[s] = C[s] * (1 - m3) + (C[s] * c if np.isscalar(c) else np.asarray(c, np.float32)) * m3
        if relief: H[s] += cv2.GaussianBlur(m, (0, 0), .8) * relief * f
    def lines(a, wd): return LineString(px(a)).buffer(max(wd * f, .8) / 2, cap_style=2, join_style=1)
    for k in p['ink']:
        if k[0] in ('line', 'seam', 'stitch') and len(k[1]) < 2: continue
        if k[0] == 'line': _, a, wd, c = k; t = min(1., wd * f / .8); put(lines(a, wd), (1 - (1 - c) * t) if np.isscalar(c) else c, -.0012 if np.isscalar(c) else 0.)
        elif k[0] == 'dot': put(Point(px(k[1])[0]).buffer(max(k[2] * f, .5)), k[3], -.0015 if np.isscalar(k[3]) else 0.)
        elif k[0] == 'ring': q = Point(px(k[1])[0]); put(q.buffer((k[2] + k[3] / 2) * f, 32).difference(q.buffer((k[2] - k[3] / 2) * f, 32)), k[4], -.0006 if np.isscalar(k[4]) else 0.)
        elif k[0] == 'poly': put(Polygon(px(k[1])).buffer(0), k[2], -.003 if sum(np.atleast_1d(k[2])) < 30 else 0.)
        elif k[0] == 'icon': _, kind, c, size, cl = k; q = px(c)[0]; put(affinity.affine_transform(sign(kind), [size * f, 0, 0, -size * f, q[0], q[1]]), cl)
        elif k[0] == 'text':
            from PIL import Image, ImageDraw
            _, t, c, hh, cl = k; q = px(c)[0]; n = 4; ft = _font(hh * f * n / .716); W_ = int(len(t) * hh * f * n * 1.4) + 8 * n; im = Image.new('L', (W_ // n * n, int(hh * f * n * 2) // n * n + n), 0); ImageDraw.Draw(im).text((im.width / 2, im.height / 2), t, font=ft, fill=255, anchor='mm'); m = cv2.resize(np.asarray(im), (im.width // n, im.height // n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.; M = np.float32([[1, 0, q[0] + .5 - m.shape[1] / 2], [0, 1, q[1] + .5 - m.shape[0] / 2]]); x0, y0 = int(M[0, 2]) - 1, int(M[1, 2]) - 1; a = cv2.warpAffine(m, np.float32([[1, 0, M[0, 2] - x0], [0, 1, M[1, 2] - y0]]), (m.shape[1] + 3, m.shape[0] + 3)); X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(w, x0 + a.shape[1]), min(h, y0 + a.shape[0])
            if X1 > X0 and Y1 > Y0: a = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]; s = (slice(Y0, Y1), slice(X0, X1)); C[s] = C[s] * (1 - a) + np.asarray(cl, np.float32) * a
        elif k[0] in ('seam', 'stitch'):
            a = px(k[1]); L = LineString(a)
            if k[0] == 'seam':
                b = L.buffer(.012 * f).bounds; x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2]) + 2), min(h, int(b[3]) + 2)
                if x1 - x0 < 2 or y1 - y0 < 2: continue
                m = np.full((y1 - y0, x1 - x0), 255, np.uint8); cv2.polylines(m, [np.int32(np.round((a - (x0, y0)) * 16))], False, 0, 1, cv2.LINE_8, 4); d = cv2.distanceTransform(m, cv2.DIST_L2, 5) / f; s = (slice(y0, y1), slice(x0, x1)); H[s] -= .0021 * f * np.exp(-(d / .0036) ** 2); C[s] *= (1 - .55 * np.exp(-(d / .0014) ** 2) - .12 * np.exp(-(d / .006) ** 2))[..., None]
            else:
                n = int(L.length / (.0062 * f))
                for i in range(n):
                    e = [L.interpolate((i + t) * .0062 * f) for t in (.12, .78)]; put(LineString(e).buffer(max(.00055 * f, .55)), k[2], .0004)
        elif k[0] == 'fun': yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); q = np.stack([(xx.ravel() + .5 - g) / f + lo[0], (yy.ravel() + .5 - g) / f + lo[1]], 1); q = mp(q); C *= np.float32(k[1](q[:, 0], q[:, 1])).reshape(h, w)[..., None]
    return C, H


def paint(P, COL, scale, light=None):
    """the whole picture: colours (without light) and relief"""
    A = np.full((SIZE, SIZE, 3), 60, np.float32); H = np.zeros((SIZE, SIZE), np.float32)
    for p in P:
        side = {}
        if p['six'] and p['ink']:                                                        # ink of parts seen from six sides belongs to one side: ('top', [...]), ('front', [...])
            for nm, ax, sg in (('top', 1, 1), ('front', 2, 1)):
                m = {i: float((p['n'][np.unique(p['t'][p['i'] == i])][:, ax] * sg).mean() * (p['i'] == i).sum()) for i in p['rect']}; side[nm] = max(m, key=m.get)
        for i, rc in p['rect'].items():
            q = p
            if p['six']: q = dict(p, ink=[k for nm, sub in [z for z in p['ink'] if len(z) == 2] if side.get(nm) == i for k in sub], map=(lambda a: np.asarray(a, float) * (-1, -1)) if side.get('top') == i else (lambda a: np.asarray(a, float) * (1, -1)))
            c, h = island(q, rc, COL[p['c']][0])
            if rc['turned']: c, h = np.rot90(c, -1), np.rot90(h, -1)
            s = (slice(rc['y'], rc['y'] + rc['h']), slice(rc['x'], rc['x'] + rc['w'])); A[s] = c; H[s] = h
    n = TX.noise(1024, 10, 31) * .6 + TX.noise(1024, 2.5, 32) * .4; A *= 1 + .012 * np.tile(n, (4, 4)).astype(np.float32)[..., None]; return A, H


def relief(H, size=2048):
    """relief (pixels) -> normal picture"""
    n = np.dstack([-(np.roll(H, -1, 1) - np.roll(H, 1, 1)) / 2, -(np.roll(H, -1, 0) - np.roll(H, 1, 0)) / 2, np.ones_like(H)]); n /= np.linalg.norm(n, axis=2, keepdims=True); n = cv2.resize(n.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA); n /= np.linalg.norm(n, axis=2, keepdims=True); return n * 127.5 + 127.5


# ---------------------------------------------------------------- tiled grains: name -> (side of the tile in metres, colour picture, relief)
def grains(n=512):
    from scipy.ndimage import gaussian_filter as gf
    N = TX.noise; norm = lambda a: (a - a.mean()) / a.std(); rng = np.random.default_rng(7); out = {}
    def cells(m, seed, k=1.):
        """leather like cells: distance to the border between the two next points"""
        from scipy.spatial import cKDTree
        r = np.random.default_rng(seed); q = r.uniform(0, n, (m, 2)); q = np.concatenate([q + (a * n, b * n) for a in (-1, 0, 1) for b in (-1, 0, 1)]); y, x = np.mgrid[0:n, 0:n]; d, _ = cKDTree(q).query(np.c_[x.ravel() + 5 * N(n, 9, seed + 1).ravel() * k, y.ravel() + 5 * N(n, 9, seed + 2).ravel() * k], k=2); return (d[:, 1] - d[:, 0]).reshape(n, n)
    c = cells(2100, 3); h = np.clip(c / 5., 0, 1) ** .7; h = gf(h, .8, mode='wrap'); out['soft'] = (.050, 236 + 16 * (h - h.mean()) / h.std() * .55, h * 1.9)                      # soft pad: about 1.1 mm cells
    c = cells(3600, 5); h = gf(np.clip(c / 4., 0, 1), .8, mode='wrap'); out['hard'] = (.055, 240 + 7 * norm(h) * .6, h * 1.25)                                                             # hard plastic, finer and flatter
    x = np.arange(n); y = x[:, None]; rib = np.abs(np.sin(np.pi * x / (n / 12.)))[None] ** .55; weave = .5 + .5 * np.sin(2 * np.pi * (y / (n / 40.) + .5 * (np.floor(x / (n / 24.)) % 2)[None])); h = rib * (.80 + .20 * weave); th = norm(N(n, 1.0, 41)); out['cloth'] = (.045, 226 + 26 * (h - h.mean()) / h.std() * .55 + 5 * th, (h * 5.0 + .25 * th))          # ribbed cloth: 3.75 mm ribs
    f = norm(N(n, .9, 51)) * .7 + norm(gf(rng.normal(size=(n, n)), (.7, 3.), mode='wrap')) * .5 + norm(gf(rng.normal(size=(n, n)), (3., .7), mode='wrap')) * .5; out['felt'] = (.060, 236 + 11 * f, f * .55)
    c = cells(2600, 9, 1.4); h = gf(np.clip(c / 4.5, 0, 1) ** .6, .7, mode='wrap'); out['skin'] = (.040, 236 + 12 * norm(h) * .7, h * 2.0)
    f = norm(gf(rng.normal(size=(n, n)), (.6, 22.), mode='wrap')); out['metal'] = (.10, 238 + 5 * f + 5 * norm(N(n, 14, 61)), f * .10)
    f = norm(N(n, 1.2, 71)); out['sat'] = (.06, 246 + 2.5 * f, f * .22); out['gloss'] = (.10, np.full((n, n), 250.), np.zeros((n, n))); return out


def write_grains():
    T = {}
    for k, (m, a, h) in grains().items(): T[k] = m; a = np.dstack([a] * 3 + [np.full_like(a, 255.)]); TX.save('g_%s.dds' % k, a[..., :3]); TX.save('g_%s_nm.dds' % k, TX.normal_map(h, 1.))
    TX.save('maps1.dds', np.full((16, 16, 3), 255.)); return T
