"""atlas.py : the paint picture (shade of the paint, shut lines), drawn in the four views of body.py"""
import numpy as np, cv2
from shapely.geometry import LineString
import body, shape

DIR = dict(side=(1, 0, 0), top=(0, 1, 0), front=(0, 0, 1), rear=(0, 0, -1))


def on_body(view, p):
    """points of a line given in one view -> places on the surface"""
    p = np.asarray(p, float); n = len(p); o = np.ones(n)
    if view == 'side': return body.side3(p)
    if view == 'front': return body.front3(p)
    if view == 'rear': return body.rear3(p)
    return shape.cast(np.c_[p[:, 0], 1.7 * o, p[:, 1]], np.c_[p[:, 0], .5 * o, p[:, 1]])


def lines(size=2048, over=4):
    """1 = paint, 0 = dark joint. Every line is drawn in all views that see its place well"""
    from scipy.ndimage import gaussian_filter1d as gf
    k = size / 2048 * over; img = np.zeros((size * over, size * over), np.uint8); soft = np.zeros((size, size), np.uint8)
    for v, p, w in body.LINES:
        q = np.array(LineString(p).segmentize(.01).coords)
        if len(p) > 4: a, b = q[0].copy(), q[-1].copy(); q = gf(q, 1.5, axis=0, mode='nearest'); q[0], q[-1] = a, b
        X = on_body(v, q); N = shape.normal(X)
        for c, d in DIR.items():
            ok = N @ np.array(d, float) > .33; a, b = body.CH[c][1](X); P = np.c_[a, b]; i = 0
            while i < len(ok):
                j = i
                while j < len(ok) and ok[j]: j += 1
                if j - i > 1: f = max(.6, float((N[i:j] @ np.array(d, float)).mean())); cv2.polylines(img, [np.int32(np.round(P[i:j] * k * 16)).reshape(-1, 1, 2)], False, 255, max(1, int(round(w / 1000 * body.S * k * f))), cv2.LINE_AA, 4); cv2.polylines(soft, [np.int32(P[i:j] * size / 2048 * 16).reshape(-1, 1, 2)], False, 255, max(1, int(6 * size / 2048)), cv2.LINE_AA, 4)
                i = max(j, i + 1)
    a = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA) / 255.; s = cv2.GaussianBlur(soft, (0, 0), 4 * size / 2048) / 255.; return (1 - .93 * a.clip(0, 1)) * (1 - .22 * s)
