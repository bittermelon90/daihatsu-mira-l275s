"""emblem.py : the maker's emblem as on the front of the real car (a D in an oval ring), drawn from measured numbers.
icon(size) -> picture for ui/badge.png and logo.png ; livery(paint, door) -> skins/*/livery.png ; D, HOLE, RING (mm, centre of the oval = 0) also give the shape for the body.
The emblem is a trade mark of Daihatsu Motor Co., Ltd.; it is used here only to show which maker the real car is from."""
import numpy as np, cv2

RING = (60.0, 38.5); FIELD = (52.8, 32.8)          # half axes of the chrome ring and of the black field in it
D = [(-47.2, 17.2), (-27.2, 17.9), (-7.2, 17.7), (12.8, 16.7), (22.8, 15.4), (32.8, 13.4), (42.8, 10.2), (48.8, 7.1), (51.9, 3.9), (50.6, .8), (42.8, -3.1), (32.8, -7.0), (22.8, -11.0), (12.8, -14.9), (2.8, -18.4), (-7.2, -21.4), (-17.2, -24.1), (-31.2, -27.2), (-25.2, -8.3)]
HOLE = [(-22.2, 10.3), (-7.2, 10.4), (12.8, 9.5), (22.8, 8.3), (32.8, 6.3), (38.0, 4.3), (32.8, 1.6), (22.8, -1.0), (12.8, -3.4), (2.8, -5.8), (-4.2, -7.2)]
FOLD = [(-25.2, -8.3), (-23.6, -10.6), (-4.2, -7.9), (12.8, -4.1), (32.8, .9)]                     # edge between the upper face and the lower one, which looks down


def curve(p, corners, n=12):
    """closed outline: smooth between the corners (numbers of the points that stay sharp)"""
    p = np.array(p, float); o = []
    for a, b in zip(corners, corners[1:] + [corners[0] + len(p)]):
        q = p[np.arange(a, b + 1) % len(p)]
        if len(q) < 3: o.append(q[:1]); continue
        e = np.r_[[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]]; t = np.linspace(0, 1, n, endpoint=False)[:, None]
        o += [.5 * (2 * e[i] + (e[i + 1] - e[i - 1]) * t + (2 * e[i - 1] - 5 * e[i] + 4 * e[i + 1] - e[i + 2]) * t ** 2 + (3 * e[i] - e[i - 1] - 3 * e[i + 1] + e[i + 2]) * t ** 3) for i in range(1, len(q))]
    return np.vstack(o)


def outline(): return curve(D, [0, 17, 18]), curve(HOLE, [0, 5, 10])


def chrome(n):
    """what polished chrome shows for a surface direction n: bright sky above, a dark band at the horizon, grey ground"""
    u = n[..., 1] + .10 * n[..., 0]; g = np.interp(u, [-1, -.75, -.45, -.16, -.02, .12, .34, .62, 1], [70, 96, 142, 118, 60, 150, 226, 252, 232]); return np.dstack([g * .985, g * .992, g * 1.01])


def icon(size=128, k=8):
    """transparent square picture, as wide as the badges of the cars that come with the game"""
    N = size * k; s = N / 2 / (RING[0] + .9); y, x = np.mgrid[:N, :N]; X, Y = (x + .5 - N / 2) / s, (N / 2 - y - .5) / s
    fill = lambda q: cv2.fillPoly(np.zeros((N, N), 'u1'), [np.int32(np.c_[N / 2 + q[:, 0] * s, N / 2 - q[:, 1] * s])], 255); a, b = outline(); d = fill(a) & ~fill(b); e = lambda r: (X / r[0]) ** 2 + (Y / r[1]) ** 2
    rgb = np.dstack([11 + 16 * ((Y / 33 + 1) / 2).clip(0, 1) ** 2 + q for q in (0, 1, 5)]); inner = e(FIELD) < 1; rgb = np.where(d[..., None] > 0, rgb, rgb)
    dist = cv2.distanceTransform(d, cv2.DIST_L2, 5) / s; h = np.minimum(dist, 1.5); h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), .28 * s); gx, gy = np.gradient(h, axis=1) * s, np.gradient(h, axis=0) * s                                                  # bevelled edge
    low = cv2.fillPoly(np.zeros((N, N), 'u1'), [np.int32([(N / 2 + p * s, N / 2 - q * s) for p, q in FOLD + [(60, 6), (60, -40), (-34, -40), (-31.2, -27.2)]])], 255) > 0
    n = np.dstack([-gx + .10 * (X / 50), gy + np.where(low, -.36 + .10 * (Y + 27) / 34, .30 + .22 * (Y - 2) / 16), np.full((N, N), .95)]); n /= np.linalg.norm(n, axis=2, keepdims=True); c = chrome(n); shade = cv2.GaussianBlur(d, (0, 0), 1.0 * s) / 255.; rgb = rgb * (1 - .45 * shade[..., None]); rgb = np.where(d[..., None] > 0, c, rgb)
    r = np.sqrt(e(FIELD)); R = np.sqrt(e(RING)); w = ((r - 1) / (r - 1 + (1 - R) * RING[0] / FIELD[0] + 1e-9)).clip(0, 1); t = (w * 2 - 1) * .96; g = np.dstack([X / RING[0] ** 2, Y / RING[1] ** 2]); g /= np.linalg.norm(g, axis=2, keepdims=True) + 1e-9      # round ring
    m = np.dstack([g * t[..., None], np.sqrt(1 - t ** 2)]); ring = (r >= 1) & (R < 1); rgb = np.where(ring[..., None] & (d[..., None] == 0), chrome(m) * (.78 + .22 * np.sqrt(1 - t ** 2))[..., None], rgb)
    al = (R < 1).astype(np.float32); f = lambda q: cv2.resize(q.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA); A = f(al); C = f(rgb * al[..., None]) / np.maximum(A, 1e-3)[..., None]; return np.dstack([C, A * 255]).clip(0, 255).round().astype('u1')


def livery(body, second=None, size=64):
    """small picture of a paint (skins/*/livery.png), shaded like those of the cars that come with the game. The colours are those of the paint textures; a second colour (the door) shows in the lower right corner"""
    def seen(c): c = np.array(c, float) * 1.53; return c * min(1, 238 / c.max())                       # as it looks in daylight
    k = 8; y, x = (np.mgrid[:size * k, :size * k] + .5) / k * 64 / size; a = np.broadcast_to(seen(body), x.shape + (3,)).copy()
    if second is not None: a[x + y > 84] = seen(second)
    d = np.hypot(x + 18.7, y + 65.9) / 114.3; g = (d < 1) & (x > 1) & (y > 1); a[g] = (a * .77 + 255 * .25 * (((d - .64) / .36).clip(0) ** 1.8)[..., None])[g]; a = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA); return np.dstack([a, np.full((size, size), 255.)]).clip(0, 255).round().astype('u1')


if __name__ == '__main__':
    import sys; cv2.imencode('.png', icon(int(sys.argv[2]) if len(sys.argv) > 2 else 128)[..., [2, 1, 0, 3]])[1].tofile(sys.argv[1])
