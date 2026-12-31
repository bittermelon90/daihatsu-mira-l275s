"""textures.py : all pictures of the car, drawn by numbers (no photos, no maker's marks)."""
import os
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import gaussian_filter as gf, gaussian_filter1d as gf1
from scipy.interpolate import PchipInterpolator as Pchip
import dds, atlas
HERE = Path(__file__).resolve().parent; TEX = HERE / 'build' / '_tex'; rng = np.random.default_rng(275)
u8 = lambda a: np.uint8(np.clip(np.rint(a), 0, 255))
GOLD, ROSE, PALE, WHITE_, BLACK_ = (141, 139, 127), (146, 130, 124), (138, 146, 149), (196, 195, 190), (30, 30, 32)
# folder: name, colour of the body, of the driver's door, of the rear bumper, front wheels, rear wheels
FIRST = '00_champagne'; COLOURS = ('paint_colour.dds', 'door_colour.dds', 'bumper_colour.dds')
# names: the maker's paint names
SKINS = {'00_champagne': ('Champagne Gold Metallic, Light Rose door', GOLD, ROSE, PALE, WHITE_, BLACK_), '01_champagne_plain': ('Champagne Gold Metallic', GOLD, GOLD, GOLD, WHITE_, BLACK_), '02_silver': ('Bright Silver Metallic', *[(126, 127, 129)] * 3, WHITE_, BLACK_), '03_white': ('White', *[(226, 226, 222)] * 3, BLACK_, BLACK_), '04_black': ('Black Metallic', *[(20, 20, 22)] * 3, WHITE_, BLACK_), '05_red': ('Shining Red', *[(142, 15, 17)] * 3, WHITE_, BLACK_), '06_blue': ('Blue', *[(22, 50, 112)] * 3, WHITE_, BLACK_)}


def save(name, a): TEX.mkdir(parents=True, exist_ok=True); dds.write(TEX / name, u8(a))


def noise(n, s, seed=0): a = gf(np.random.default_rng(seed).normal(size=(n, n)), s, mode='wrap'); return a / a.std()


def normal_map(h, k, wrap=True):
    """height (pixels) -> normal picture"""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 * k; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 * k; n = np.dstack([-gx, -gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True); return n * 127.5 + 127.5


def paint_colour(c): n = noise(64, .8, 3) * .2; a = np.dstack([np.full((64, 64), q, float) + n for q in c]); return np.dstack([a, np.full((64, 64), 23.)])


def rim_colour(c): n = noise(128, 1.5, 4) * 1.2; return np.dstack([np.full((128, 128), q, float) + n for q in c])


def paint(ao=None, size=2048):
    L = atlas.lines(size); A = np.ones((size, size)) if ao is None else cv2.resize(np.float32(ao), (size, size)); g = 255 * L * (.22 + .78 * A.clip(0, 1)); save('paint_ao.dds', np.dstack([g, g, g, np.zeros_like(g)])); s = cv2.resize(np.float32(L * (.35 + .65 * A.clip(0, 1))), (1024, 1024), interpolation=cv2.INTER_AREA)
    save('paint_maps.dds', np.dstack([235 * s, 225 * s, 255 * s])); save('flat_nm.dds', np.full((16, 16, 3), (128, 128, 255), float))


def hexmesh(n=256):
    y, x = np.mgrid[0:n, 0:n] / n * 4; h = np.zeros((n, n)) + 9
    for ox, oy in ((0, 0), (.5, .5)):
        a, b = (x + ox) % 1 - .5, (y + oy) % 1 - .5; d = np.maximum(abs(a) * 1.0 + abs(b) * .55, abs(b)) ; h = np.minimum(h, d)
    e = np.clip((h - .335) / .05, 0, 1); g = 7 + 40 * e; save('hexmesh.dds', np.dstack([g, g, g * 1.02])); 


NET = (.062, .0268)                                                                             # grille: width and height of one diamond (photo of the real car)


def net(n=768):
    """plastic net of the grille: flat diamonds with short links, 3 x 3 on the picture; the strands are deep, so their upper sides show as a band over each of them"""
    W, H = NET[0] * 1000, NET[1] * 1000; X, Y = np.meshgrid((np.arange(n) + .5) / n * 3 * W, (np.arange(n) + .5) / n * 3 * H); x, y = abs((X + W / 2) % W - W / 2), abs((Y + H / 2) % H - H / 2)          # mm from the next node

    def strand(x, y, r):
        l = np.array([W / 2 - 7., H / 2]); u = np.stack([x - 3.5, y], -1); t = np.clip(u @ l / (l @ l), 0, 1)[..., None]; q = np.stack([x - W / 2 + 3.5, y - H / 2], -1) * 1.; d = np.linalg.norm(u - t * l, axis=-1); k = np.hypot(np.clip(x - 3.5, 0, None), y); m = np.hypot(np.clip(W / 2 - 3.5 - x, 0, None), y - H / 2)          # slanted strand, links at both nodes
        return np.clip((np.minimum(np.minimum(d, k - .35), m - .35) - r) / -.45, 0, 1)
    g = np.full((n, n), 6.); [np.maximum(g, 6 + (30 - 3.4 * q) * strand(x, abs((Y + q + H / 2) % H - H / 2), .9), out=g) for q in np.arange(0, 5.6, .7)]; e = strand(x, y, .75); g = g * (1 - e) + 76 * e; save('net.dds', np.dstack([g, g, g * 1.04]))


def tail(n=1024, png=None):
    """tail lamp of the Mira Custom in the slanted view: smoked cover, four white ovals, round red and clear lamps, red lower end, bright edge (left half of the car, lamp off)"""
    from body import TU, TAILL, TRED, TWHITE
    k = n / (TU[2] / 2); ky = n / TU[2]; px = lambda P: np.int32(np.round(np.c_[(np.asarray(P)[:, 0] - TU[0]) * k, (TU[2] - (np.asarray(P)[:, 1] - TU[1])) * ky] * 16)); X, Y = np.meshgrid((np.arange(n) + .5) / k + TU[0], TU[1] + TU[2] - (np.arange(n) + .5) / ky); ns = noise(n, 1.2, 5)
    v = np.clip((Y - .70) / .6, 0, 1)[..., None]; a = np.array([40., 46, 52]) * (1 - v) + np.array([26., 32, 37]) * v; a = a * (1 + .10 * np.exp(-((X - np.interp(Y, [.7, .9, 1.0, 1.3], [-.50, -.46, -.475, -.468])) / .016) ** 2)[..., None])
    m = np.zeros((n, n), np.uint8); cv2.fillPoly(m, [px(TAILL)], 255, cv2.LINE_AA, 4); D = cv2.distanceTransform(np.uint8(cv2.resize(m, (n, 2 * n)) > 127), cv2.DIST_L2, 5)[::2] / k       # metres to the edge
    mix = lambda a, w, c: a * (1 - w[..., None]) + np.asarray(c, float) * w[..., None]; d0 = np.hypot(X - TRED[0][0], Y - TRED[0][1]); d1 = np.hypot(X - TWHITE[0][0], Y - TWHITE[0][1]); rib = .5 + .5 * np.sin(Y * 2 * np.pi / .0052)
    out = np.clip((X + .505) / .012, 0, 1) * np.clip((.985 - Y) / .03, 0, 1) * np.clip((Y - .72) / .03, 0, 1); a = mix(a, out * .55, (150, 156, 164)); a = a * (1 - (.35 * rib * out * np.exp(-((Y - .905) / .030) ** 2) + .35 * rib * out * np.exp(-((Y - .785) / .028) ** 2))[..., None])      # bright part beside the lamps with fine ribs
    low = np.clip((.752 - .25 * np.maximum(0, -.52 - X) - Y) / .004, 0, 1) * np.clip((D - .007) / .002, 0, 1); a = mix(a, low, (138, 9, 16)); a = a * (1 - (low * .30 * (.5 + .5 * np.sin(X * 2 * np.pi / .0050)))[..., None])
    for y, x in ((1.183, -.508), (1.1456, -.512), (1.1033, -.5167), (1.0578, -.521)):
        q = np.hypot((X - x) / .0345, (np.abs(Y - y) / .0132)) if False else (np.abs((X - x) / .0345) ** 3 + np.abs((Y - y) / .0130) ** 2.4); w = np.clip((1 - q) / .12, 0, 1); a = mix(a, np.clip((1.35 - q) / .2, 0, 1) * .7, (12, 14, 16)); a = mix(a, w, (226, 230, 232)); a = a * (1 - (w * .30 * (.5 + .5 * np.sin(X * 2 * np.pi / .0088)))[..., None])
    for d, r, col in ((d0, TRED[1], (166, 9, 18)), (d1, TWHITE[1], (196, 201, 205))):
        w = np.clip((r - .0025 - d) / .002, 0, 1); ring = np.exp(-((d - r) / .0022) ** 2); q = d / r; f = (.80 + .20 * np.cos(q * 26) * (q > .25) - .10 * (np.abs(np.sin(np.arctan2(Y - TRED[0][1], X - TRED[0][0]) * 2)) < .06) * (q > .15)) if col[1] < 50 else (.62 + .38 * np.cos(q * 9.) ** 2) * (1 - .45 * (np.abs(np.sin(np.arctan2(Y - TWHITE[0][1], X - TWHITE[0][0]) * 4)) < .22) * (q > .35)); a = a * (1 - w[..., None]) + np.array(col, float) * f[..., None] * w[..., None]; a = mix(a, ring * .85, (186, 190, 196) if col[1] > 50 else (60, 8, 10)); a = mix(a, np.exp(-((d - r - .006) / .003) ** 2) * .55, (14, 15, 18))
    e = np.exp(-((D - .0050) / .0017) ** 2) * (X > -.56); a = mix(a, e * .75, (205, 210, 214)); a = mix(a, np.clip((.0026 - D) / .001, 0, 1), (16, 17, 19)); a = a + ns[..., None] * .8; save('tail.dds', a)
    if png: cv2.imwrite(png, u8(a)[:, :, ::-1])


def tyre(kind, w=2048, h=512):
    """tyre pictures: f = 175/50R13 (few big blocks, almost a slick), r = 165/55R15 (sport tyre with slanted grooves)"""
    from wheels import TYRES, along
    T = TYRES[kind]; pr, tv, L = along(T); y = (np.arange(h) + .5) / h; x = np.arange(w) / w; X, Yv = np.meshgrid(x, y); mm = (Yv - .5) * L * 1000; half = T['tread'] / 2 * 1000 + 6; tr = abs(mm) < half; H = np.zeros((h, w)); noise2 = lambda sg, sd: noise(512, sg, sd)[np.arange(h) % 512][:, np.arange(w) % 512]; band = lambda c, wd: np.exp(-((mm - c) / (wd / 2)) ** 8) * tr
    if kind == 'f':
        for g, wd in ((-22, 7.5), (22, 7.5)): H -= 5 * band(g, wd)
        ph = X * 26
        for sg in (-1, 1): q = (ph + sg * mm * .0085) % 1; H -= 4 * np.exp(-((q - .5) / .045) ** 8) * tr * (sg * mm > 24) * (sg * mm < half); q = (ph + .5 - sg * mm * .012) % 1; H -= 3 * np.exp(-((q - .5) / .030) ** 8) * tr * (sg * mm > -4) * (sg * mm < 18)
    else:
        for g, wd in ((-26, 7), (4, 8), (30, 5)): H -= 5 * band(g, wd)
        ph = X * 34
        for a, b, k, wd in ((-half, -30, .012, .07), (-22, 0, .020, .045), (8, 28, -.016, .05), (32, half, .012, .06)): q = (ph + mm * k) % 1; H -= 4 * np.exp(-((q - .5) / wd) ** 8) * tr * (mm > a) * (mm < b)
    side = ~tr; e = L * 500; rim = np.exp(-((abs(mm) - half - 9) / 1.4) ** 2) + .6 * np.exp(-((abs(mm) - e + 12) / 2.0) ** 2) + .4 * np.exp(-((abs(mm) - half - 17) / 1.0) ** 2); H += .8 * rim * side; t = np.zeros((h, w), np.uint8); c = (half + e) / 2 + 3
    for k in range(4): cv2.putText(t, T['name'], (int(w * (k / 4 + .04)), int((.5 + c / 1000 / L) * h) + 9), cv2.FONT_HERSHEY_DUPLEX, .95, 255, 2, cv2.LINE_AA)
    t[: h // 2] = t[h // 2:][::-1]; H += 1.0 * t / 255.; H += noise2(.7, 7) * .10; base = np.where(tr, 40, 33) + H.clip(-5, 0) * 5.0 + H.clip(0, 2) * 9 + noise2(6, 8) * 1.0; n = 'tyre_%s' % kind; save(n + '_d.dds', np.dstack([base, base, base * 1.02])); save(n + '_nm.dds', normal_map(gf(H, .7), .55)); B = np.uint8(np.clip(np.dstack([base, base, base * 1.02]).mean(1, keepdims=True) * np.ones((1, 256, 1)), 0, 255)); save(n + '_blur.dds', cv2.resize(B, (256, h)))
    HB = H.mean(1, keepdims=True) * np.ones((1, 256)); save(n + '_blur_nm.dds', normal_map(HB, .4)); n = noise(256, 3, 9); d = np.dstack([np.full((256, 256), q, float) + n * 6 for q in (96, 84, 66)] + [(60 + 30 * n).clip(0, 160)]); save('tyre_dirty.dds', d)


def rim_blur_f(c=(176, 176, 172), n=256):
    """turning steel wheel: closed disc with a grey band where the holes are"""
    r = np.linspace(1, 0, n); k = np.interp(r, [0, .16, .22, .62, .68, .84, .90, 1], [.55, .75, .95, .95, .42, .42, .92, .85])[:, None] * np.ones((1, n)); return np.dstack([np.full((n, n), q, float) * k for q in c] + [np.full((n, n), 255.)])


def rim_blur(c=(172, 176, 180), n=256):
    r = np.linspace(1, 0, n)[:, None] * np.ones((1, n)); dens = np.interp(r[:, 0], [0, .12, .2, .5, .8, .93, 1], [1, 1, .62, .42, .36, .50, 1])[:, None] * np.ones((1, n)); sh = np.interp(r[:, 0], [0, .1, .16, .5, .9, 1], [.8, .55, .7, .8, .85, .95])[:, None]; a = np.dstack([np.full((n, n), q, float) * sh for q in c] + [dens * 255]); return a


def misc():
    one = lambda n, c, k=1.5, s=128, sd=1.: save(n, np.dstack([np.full((s, s), q, float) + noise(s, k, 11) * sd for q in c]))
    y_, x_ = (np.mgrid[0:64, 0:64] - 31.5) / 32; save('lamp.dds', np.repeat((226 - 46 * np.clip(np.hypot(x_, y_), 0, 1) ** 3)[..., None], 3, 2)); save('cap.dds', np.repeat(np.where(np.arange(64)[:, None, None] < 32, (140, 135, 138), (172, 165, 167)).astype(float), 64, 1)); one('black.dds', (13, 13, 14)); dds.write_plain(TEX / 'trim.dds', np.dstack([np.full((256, 256), q, float) + noise(256, 1.1, 11) * 1.5 for q in (24, 24, 25)])); one('chrome.dds', (188, 190, 194), 1.5, 64, .5); one('bucket.dds', (158, 161, 160), 1.5, 64, .5); y_, x_ = np.mgrid[0:64, 0:64]; save('lamp_rim.dds', np.repeat((84 + 34 * np.sin(2 * np.pi * (x_ * 8 / 64 + y_ / 64)) + 40 * np.exp(-((y_ - 6) / 5.) ** 2))[..., None], 3, 2) * (1, 1.01, 1.02)); d_, w_ = np.meshgrid((np.arange(256) + .5) / 128, (np.arange(64) + .5) / 64 - .5); save('bowl.dds', np.repeat((236 * (.15 + .85 * np.exp(-(d_ / .62) ** 1.6)) * (.40 + .60 * np.cos(np.pi * w_) ** 2))[..., None], 3, 2) * (1, 1.005, 1.015)); one('orange.dds', (206, 84, 10), 1.5, 64, .5); one('needle_red.dds', (222, 30, 26), 1.5, 64, .5); one('bulb.dds', (225, 228, 232), 1.5, 64, .5); one('caliper.dds', (74, 72, 70), 1.2, 128, 5); one('hub.dds', (58, 55, 53), 1.6, 128, 6); one('rim_in.dds', (44, 44, 46), 2, 64, 1)
    a = np.zeros((16, 16, 4)); a[..., :3] = (9, 13, 12); a[..., 3] = 118; save('glass.dds', a); a[..., 3] = 46; save('glass_front.dds', a); a[..., :3] = (8, 9, 10); a[..., 3] = 176; save('glass_rear.dds', a); a[..., :3] = (188, 190, 188); a[..., 3] = 30; save('lens.dds', a); a[..., :3] = (15, 15, 17); a[..., 3] = 214; save('visor.dds', a); a[..., :3] = (11, 11, 12); a[..., 3] = 255; save('seal.dds', a)
    n = 512; y, x = np.mgrid[0:n, 0:n] / n * 2 - 1; r = np.hypot(x, y) / (.118 * 4.2 * 2) ; g = 104 + 10 * np.sin(r * 160) + 6 * noise(n, .8, 12); g = np.where((r > .93), 62, g); g = np.where(r < .66, 52, g); save('disc.dds', np.dstack([g, g * .985, g * .97])); save('disc_glow.dds', np.dstack([np.clip((r - .60) / .3, 0, 1) * 255 * q for q in (1., .25, .05)] + [np.clip((r - .6) / .3, 0, 1) * 255]))
    one('pipe.dds', (92, 86, 78), 2.5, 128, 7); one('stop.dds', (112, 8, 12), 1.2, 128, 1.); one('red.dds', (188, 34, 44), 1.5, 64, 1); one('polish.dds', (196, 198, 202), 1.2, 128, 2)
    n = 256; a = np.zeros((n, 2 * n, 3)) + (232, 184, 22); y, x = np.mgrid[0:n, 0:2 * n]; e = np.minimum(np.minimum(x, 2 * n - 1 - x), np.minimum(y, n - 1 - y)); a *= (1 - .22 * np.exp(-((e - 9) / 2.) ** 2) - .3 * (e < 2))[..., None]
    for u in (.22, .78): d = np.hypot(x - u * 2 * n, y - .12 * n); a[d < 8] = (150, 150, 152); a[(d >= 8) & (d < 10)] = (120, 96, 20)
    save('plate.dds', a + noise(2 * n, 1.2, 21)[:n, :, None] * .8)
    y = np.arange(256); g = 20 + 34 * (np.sin(y * 2 * np.pi / 8) > 0)[:, None] * np.ones((1, 256)); g = g * (.8 + .2 * (np.sin(np.arange(256) * 2 * np.pi / 4) > 0)); save('radiator.dds', np.dstack([g, g, g]))


def shadows(out, half):
    """soft shadow pictures under the car and the tyres"""
    from PIL import Image
    n = 512; X, Z = 1.475 * 1.35, 3.395 * 1.18; m = np.zeros((n, n), np.float32); V, T = half[0], half[3]
    for s in (1, -1): cv2.fillPoly(m, [np.int32(q) for q in np.dstack([(V[T][:, :, 0] * s / X + .5) * n, (.5 - V[T][:, :, 2] / Z) * n])], 1.) if False else [cv2.fillConvexPoly(m, np.int32(q), 1.) for q in np.dstack([(V[T][:, :, 0] * s / X + .5) * n, (.5 - V[T][:, :, 2] / Z) * n])]
    e = cv2.erode(m, np.ones((21, 21))); g = np.clip(gf(e, 26) * 1.12, 0, 1) * 160 ; Image.fromarray(np.dstack([u8(g)] * 3 + [np.full((n, n), 255, 'u1')])).save(out / 'body_shadow.png'); y, x = np.mgrid[0:64, 0:64] / 63. * 2 - 1; g = 150 * np.exp(-(abs(x / .46) ** 3.2)) * np.exp(-(abs(y / .52) ** 3.2))
    for i in range(4): Image.fromarray(np.dstack([u8(g)] * 3 + [np.full((64, 64), 255, 'u1')])).save(out / f'tyre_{i}_shadow.png')


def exterior(ao=None):
    paint(ao); hexmesh(); net(); tail(); tyre('f'); tyre('r'); misc(); sk = SKINS[FIRST]
    for f, c in zip(COLOURS, sk[1:4]): save(f, paint_colour(c))
    save('rim_f.dds', rim_colour(sk[4])); save('rim_f_blur.dds', rim_blur_f(sk[4])); save('rim_r.dds', rim_colour(sk[5])); save('rim_r_blur.dds', rim_blur(sk[5]))


if __name__ == '__main__': exterior(); print(sorted(p.name for p in TEX.glob('*.dds')))


RPM = [(0, -230.6), (500, -218.1), (1000, -205.6), (2000, -168.1), (3000, -130.6), (4000, -93.1), (5000, -55.6), (6000, -18.2), (7000, 19.3), (8000, 35.0), (9000, 50.6)]        # added rev counter: angle of the needle, degrees clockwise from the top (measured on the maker's picture of the dial: wide scale up to 7000, narrow above)
SPEED0, SPEED1 = -115.7, 64.6                                                                       # speedometer: angles of 0 and 140 km/h (measured in a photo of the real dial)


def dials(I):
    """faces of the speedometer (white oval, 0-140 km/h, small oval with a display) and of the added rev counter; drawn from sizes read in photos of the real dials"""
    from PIL import Image, ImageDraw, ImageFont
    def font(px, bold=True):
        for f in (('arialbd.ttf', 'DejaVuSans-Bold.ttf') if bold else ('arial.ttf', 'DejaVuSans.ttf')):
            try: return ImageFont.truetype(f, int(px))
            except OSError: pass
        return ImageFont.load_default()
    def slant(px, bold=False):
        for f in (('arialbi.ttf', 'DejaVuSans-BoldOblique.ttf') if bold else ('ariali.ttf', 'DejaVuSans-Oblique.ttf')):
            try: return ImageFont.truetype(f, int(px))
            except OSError: pass
        return font(px, bold)
    # speedometer in millimetres from the needle's axis (right, up); every place and size read in a photo of the real dial made straight
    W, H = 4096, 2048; k = W / 300.; im = Image.new('RGB', (W, H), (34, 33, 34)); d = ImageDraw.Draw(im); hx, hy = np.array(I.HUB) * 1000; X = lambda p: (W / 2 + (p[0] + hx) * k, H / 2 + (5. - p[1] - hy) * k); (c, (ea, eb)), (c2, (e2a, e2b)) = I.BIG, I.SMALL; c, c2 = np.array(c) * 1000 - (hx, hy), np.array(c2) * 1000 - (hx, hy); u = lambda a: np.array([np.sin(a), np.cos(a)]); white, ink, sign = (203, 200, 195), (50, 49, 50), (66, 65, 66)
    def oval(c, a, b, col): x, y = X(c); d.ellipse((x - a * k, y - b * k, x + a * k, y + b * k), fill=col)
    d.rectangle((0, 0, 400, 300), fill=(66, 65, 66)); oval(c, ea * 1000 + 4, eb * 1000 + 4, (52, 51, 52)); oval(c, ea * 1000, eb * 1000, white)
    A = lambda v: np.radians(SPEED0 + (SPEED1 - SPEED0) * np.asarray(v, float) / 140); q = np.array([(0, 35.9), (11.1, 36.3), (30.5, 39.4), (37.2, 41.3), (50.1, 45.7), (63.3, 52.05), (70.1, 55.6), (79.1, 58.1), (84.1, 58.6), (88, 58.3), (91, 57.2), (94.9, 55.2), (101.4, 51.0), (106.6, 47.4), (112.7, 43.6), (117.6, 40.2), (121, 38.2), (180, 30.)])
    Ro = lambda a: Pchip(*q.T)(abs(np.degrees(a))); Ri = lambda a: 1 / np.hypot(np.sin(a) / 43.5, np.cos(a) / 22.5); at = lambda a, r: np.c_[np.sin(a) * r, np.cos(a) * r]; vs = np.linspace(-4, 144.9, 300)
    m = Image.new('L', (W, H), 0); e = ImageDraw.Draw(m); e.polygon([X(p) for p in np.r_[at(A(vs), Ro(A(vs))), at(A(vs), Ri(A(vs)))[::-1]]], fill=255)
    for v in range(0, 141, 5):                                                               # white marks in the brown band: every 20 km/h right through, 10 long, 5 short, with round ends
        a_ = float(A(v)); r0, r1 = float(Ri(a_)), float(Ro(a_)); s, wd = (1.2, 1.65) if v % 20 == 0 else (np.interp(abs(np.degrees(a_)), (55, 77, 103), (.86, .75, .67)), 1.25) if v % 10 == 0 else (.525, .85); p0, p1 = X(u(a_) * (r0 - 2)), X(u(a_) * (r0 + s * (r1 - r0))); e.line([p0, p1], fill=0, width=int(round(wd * k))); r = wd * k / 2; e.ellipse((p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r), fill=0)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(r * k)) + 1,) * 2); m = cv2.morphologyEx(np.asarray(m), cv2.MORPH_OPEN, disc(.55)); core = cv2.erode(m, disc(.17)); im.paste((74, 64, 60), (0, 0), Image.fromarray(m)); im.paste((172, 143, 128), (0, 0), Image.fromarray(core))
    for v, p in zip(range(0, 141, 20), [(-39.2, -21.3), (-63.5, -.3), (-52.4, 25.7), (-28.4, 36.5), (-9.1, 39.6), (9.9, 39.6), (30.4, 36.5), (50.2, 28.5)]): d.text(X(p), str(v), font=slant(6.0 * k / .716, True), fill=ink, anchor='mm')
    d.text(X((0, 18.4)), 'km/h', font=slant(4.4 * k / .716, True), fill=ink, anchor='mm'); lw = lambda w: max(2, int(round(w * k)))
    line = lambda *p, w=.24: d.line([X(q_) for q_ in p], fill=sign, width=lw(w), joint='curve'); poly = lambda *p: d.polygon([X(q_) for q_ in p], fill=sign)
    def ring(c, r, w=.24, a0=0, a1=360): x, y = X(c); r = r * k; d.arc((x - r, y - r, x + r, y + r), a0, a1, fill=sign, width=lw(w))
    def dot(c, r): x, y = X(c); r = r * k; d.ellipse((x - r, y - r, x + r, y + r), fill=sign)
    line((-19.7, -14.2), (-14.1, -14.2), (-14.1, -17.25), (-19.7, -17.25), (-19.7, -14.2)); [line((x - .55, -13.85), (x + .55, -13.85), w=.5) for x in (-18.5, -15.3)]; line((-18.9, -15.4), (-18.1, -15.4), w=.2); line((-15.8, -15.4), (-14.9, -15.4), w=.2); line((-15.35, -14.95), (-15.35, -15.85), w=.2)          # battery
    line((-8.4, -14.7), (-7.6, -14.7), (-7.1, -14.1), (-5.2, -14.1), (-4.7, -14.8), (-4.1, -14.8), (-4.1, -15.7), (-3.7, -15.7), (-3.7, -15.1), (-3.2, -15.1), (-3.2, -17.0), (-3.7, -17.0), (-3.7, -16.4), (-4.2, -16.4), (-4.8, -17.35), (-7.2, -17.35), (-7.6, -16.7), (-8.4, -16.7), (-8.4, -14.7)); line((-9.2, -14.7), (-9.2, -16.7)); line((-9.2, -15.7), (-8.4, -15.7)); line((-7.1, -13.45), (-5.3, -13.45)); line((-6.2, -13.45), (-6.2, -14.1))          # engine
    dot((5.2, -14.2), 1.15); dot((7.3, -14.2), .52); line((3.6, -16.9), (4.6, -15.9), (5.9, -15.9), (6.6, -15.2), w=.38); line((5.2, -16.0), (6.3, -17.7), w=.38); line((5.6, -16.1), (4.2, -17.8), w=.38); line((6.9, -15.2), (8.7, -14.5), w=.32); line((7.0, -15.6), (8.1, -16.6), w=.28); dot((16.8, -14.15), 2.0)          # airbag, plain dot
    line((-24.8, -23.6), (-24.8, -25.3), (-22.2, -25.3), (-20.1, -22.9), (-22.0, -23.9), (-22.8, -23.6), (-24.8, -23.6)); line((-24.8, -24.1), (-26.3, -23.5), (-26.4, -22.8), (-24.8, -23.5)); line((-23.8, -23.6), (-23.8, -22.7)); line((-24.4, -22.7), (-23.2, -22.7)); dot((-19.8, -24.3), .26)          # oil
    for s, x in ((1, -16.2), (-1, 13.2)): poly((x, -25.4), (x + s * 3.8, -22.0), (x + s * 3.8, -23.95), (x + s * 7.0, -23.95), (x + s * 7.0, -26.9), (x + s * 3.8, -26.9), (x + s * 3.8, -28.8))
    [line((-5.0, y), (-2.6, y), w=.26) for y in (-23.4, -24.4, -25.4, -26.4, -27.4)]; w_ = np.linspace(np.pi / 2, -np.pi / 2, 24); line((-2.1, -25.4), (-1.85, -23.9), (-1.4, -23.2), *[(-.4 + 2.45 * np.cos(a), -25.4 + 2.2 * np.sin(a)) for a in w_], (-1.4, -27.6), (-1.85, -26.9), (-2.1, -25.4), w=.26)          # high beam
    dot((19.9, -21.9), .62); poly((19.3, -22.8), (20.5, -22.8), (21.3, -25.6), (18.7, -25.6)); line((18.7, -25.7), (18.0, -27.2), w=.34); line((21.2, -25.7), (21.3, -27.3), w=.34); line((19.3, -26.0), (20.6, -26.6), (19.5, -27.4), w=.3); d.line([X((18.9, -25.5)), X((20.7, -22.9))], fill=white, width=lw(.3))          # seat belt
    ring((28.4, -22.2), 2.15); line((28.4, -21.1), (28.4, -22.7), w=.34); dot((28.4, -23.4), .2); ring((28.4, -22.2), 3.2, .24, -38, 38); ring((28.4, -22.2), 3.2, .24, 142, 218)          # brake
    for (x, y), n in (((39.1, -18.4), 'C'), ((49.8, -14.1), 'H')):          # cold, hot water
        d.text(X((x - 2.7, y + 1.15)), n, font=font(2.7 * k / .716, False), fill=sign, anchor='mm'); line((x, y + 2.6), (x, y - 1.5), w=.6); [line((x, y + j), (x + 1.5, y + j), w=.24) for j in (2.0, 1.0, .0)]; [line(*[(x - 2.8 + i * .25, y + j + .32 * np.sin(i * .25 * 2 * np.pi / 1.9)) for i in range(23)], w=.24) for j in (-1.9, -2.8)]
    oval(c2, e2a * 1000, e2b * 1000, (199, 196, 191)); x, y = X(c2 + (.2, .1)); a, b = 15.9 * k, 8.05 * k; d.rounded_rectangle((x - a - 5, y - b - 5, x + a + 5, y + b + 5), 12, fill=(120, 119, 116)); d.rounded_rectangle((x - a, y - b, x + a, y + b), 9, fill=(170, 178, 157)); q = (52, 58, 46)
    for i in range(6): x0 = x - a * .56 + i * a * .19; d.rectangle((x0, y - b * .74, x0 + a * .15, y - b * .24), fill=q)
    f = lambda h, bold=True: font(h * k / .716, bold); d.text((x - a * .74, y - b * .48), 'E', font=f(2.6), fill=q, anchor='mm'); d.text((x + a * .74, y - b * .48), 'F', font=f(2.6), fill=q, anchor='mm'); d.text((x + a * .16, y + b * .42), '0.0', font=f(5.2), fill=q, anchor='mm'); d.text((x + a * .76, y + b * .55), 'km', font=f(2.0, False), fill=q, anchor='mm'); d.text((x - a * .62, y + b * .42), 'TRIP', font=f(1.9, False), fill=q, anchor='mm')
    save('speed.dds', np.asarray(im.resize((2048, 1024), Image.LANCZOS), float))
    # added rev counter, 60 mm: rings, marks and slanted figures at the measured places (mm from the centre: right, up); no lettering of the maker
    n = 4096; k = n / 56.; im = Image.new('RGB', (n, n), (13, 13, 14)); d = ImageDraw.Draw(im); X = lambda p: (n / 2 + p[0] * k, n / 2 - p[1] * k); T = lambda r: np.interp(r, *zip(*RPM)); w = (226, 228, 228); P = lambda r, q: u(np.radians(T(r))) * q; ring = lambda r, a0, a1, b: d.arc((n / 2 - (r + b / 2) * k, n / 2 - (r + b / 2) * k, n / 2 + (r + b / 2) * k, n / 2 + (r + b / 2) * k), a0 - 90, a1 - 90, fill=w, width=int(b * k))
    d.ellipse((n / 2 - 26.5 * k, n / 2 - 26.5 * k, n / 2 + 26.5 * k, n / 2 + 26.5 * k), fill=(17, 17, 18)); ring(26.5, 0, 360, .32); ring(23.5, T(0), T(9000), .28)
    for r in [500, 750] + list(range(1000, 7001, 200)) + list(range(7000, 9001, 500)): d.line([X(P(r, 26.5)), X(P(r, 23.4))], fill=w, width=int(.30 * k))
    for r in range(0, 9001, 1000): d.line([X(P(r, 26.5)), X(P(r, 22.2))], fill=w, width=int(.48 * k))
    for i, p in enumerate([(15.2, -12.8), (9.0, -17.6), (-4.0, -18.9), (-14.6, -12.6), (-19.9, -1.7), (-16.6, 11.1), (-6.4, 18.3), (6.7, 17.8), (11.9, 15.9), (15.4, 11.8)]): q = 3.0 if i == 8 else 3.9; d.text(X(p), str(i), font=slant(q * k / .716), fill=w, anchor='mm', stroke_width=int(.05 * k), stroke_fill=w)
    d.text(X((0, 8.5)), 'SHIFT LAMP', font=slant(1.4 * k / .716), fill=(206, 208, 208), anchor='mm'); d.text(X((13.6, -5.7)), 'x1000rpm', font=slant(1.6 * k / .716), fill=(206, 208, 208), anchor='mm')
    for x in (-7.2, 0, 7.2): x, y = X((x, 12.1)); d.ellipse((x - 2.1 * k, y - 1.25 * k, x + 2.1 * k, y + 1.25 * k), fill=(74, 76, 76))
    x, y = X((22.4, -6.9)); d.ellipse((x - 1.9 * k, y - 1.9 * k, x + 1.9 * k, y + 1.9 * k), fill=(6, 6, 6)); d.ellipse((x - 1.6 * k, y - 1.6 * k, x + 1.6 * k, y + 1.6 * k), fill=(34, 34, 35))
    for x in (-25.0, 25.0): x, y = X((x, .4)); d.ellipse((x - .6 * k, y - .6 * k, x + .6 * k, y + .6 * k), fill=(70, 70, 71)); d.line((x - .4 * k, y, x + .4 * k, y), fill=(20, 20, 20), width=int(.15 * k))
    save('rpm.dds', np.asarray(im.resize((1024, 1024), Image.LANCZOS), float))


# ---------------------------------------------------------------- display of the tyre pressure monitor: places read in the shop's straight picture (its pixels: 10.18 per mm across, middle 543)
TU, TV = lambda x: 512 + (np.asarray(x, float) - 543) * 1.1177, lambda y: 35.84 + (np.asarray(y, float) - 302) * 1.1833                    # -> pixels of the picture 1024 x 256 (90 x 22.5 mm)
TPMS_W, TPMS_Y = (214, 224, 250), (196, 208, 52)
# numbers: left edges of both figures, upper edge, width, height, thickness; order of the wheels in the game: front left, front right, rear left, rear right
TPMS_P = [((376, 436), 316, 51, 50, 7.2), ((594, 653), 316, 51, 50, 7.2), ((376, 436), 381, 51, 51, 7.2), ((594, 653), 381, 51, 51, 7.2)]
TPMS_T = [((290, 320), 338, 27, 30, 4.4), ((760, 790), 338, 27, 30, 4.4), ((290, 320), 402, 27, 30, 4.4), ((760, 790), 402, 27, 30, 4.4)]
SEG7 = ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgedc', 'abc', 'abcdefg', 'abcdfg')


def seg7(n, x, y, w, h, t):
    """outlines of the lit bars of one figure (x, y = upper left corner)"""
    a, b, c, d, e = x + t / 2, x + w - t / 2, y + t / 2, y + h / 2, y + h - t / 2; g, k = t * .16, t / 2; H = lambda q: [(a + g, q), (a + g + k, q - k), (b - g - k, q - k), (b - g, q), (b - g - k, q + k), (a + g + k, q + k)]; V = lambda q, u, v: [(q, u + g), (q + k, u + g + k), (q + k, v - g - k), (q, v - g), (q - k, v - g - k), (q - k, u + g + k)]
    A = dict(a=H(c), g=H(d), d=H(e), f=V(a, c, d), b=V(b, c, d), e=V(a, d, e), c=V(b, d, e)); return [A[s] for s in SEG7[n]]


def tpms(psi=28., deg=25):
    """tpms.dds: above the display with the cold pressures (seen without Custom Shaders Patch), below the same without figures (the live display draws them, extension/tpms.lua)"""
    from PIL import Image, ImageDraw, ImageFont
    k = 4; im = Image.new('RGB', (1024 * k, 256 * k), (7, 7, 8)); d = ImageDraw.Draw(im); X = lambda p: (float(TU(p[0])) * k, float(TV(p[1])) * k); P = lambda q, c: d.polygon([X(p) for p in q], fill=c); L = lambda q, c, w=2.2: d.line([X(p) for p in q], fill=c, width=int(w * 1.15 * k), joint='curve'); W, Y = TPMS_W, TPMS_Y
    d.rounded_rectangle((*X((193.5, 302)), *X((892.5, 452))), 2 * 11.4 * k / 2, fill=(4, 4, 5), outline=(17, 17, 19), width=k)
    c = np.array((228, 319.)); q = lambda r, a: c + r * np.array([np.cos(a), np.sin(a) * .95]); [P([q(10, a - .17), q(15.5, a), q(10, a + .17)], Y) for a in np.arange(10) * 2 * np.pi / 10]; P([q(8, a) for a in np.linspace(0, 2 * np.pi, 40)], Y)                     # sun: the solar plate charges
    try: f = ImageFont.truetype('arialbd.ttf', int(17 * k)); g = ImageFont.truetype('arialbd.ttf', int(22 * k))
    except OSError: f = g = ImageFont.load_default()
    d.text(X((326, 388)), 'Bar', font=f, fill=W, anchor='mm'); d.text(X((770, 386)), '°C', font=g, fill=Y, anchor='mm')
    P([(507, 336), (517, 334), (517, 356), (507, 354)], W); P([(564, 334), (574, 336), (574, 354), (564, 356)], W); P([(507, 399), (517, 398), (517, 419), (507, 417)], W); P([(564, 398), (574, 399), (574, 417), (564, 419)], W)          # car from above: wheels, body, glass, roof
    L([(520, 357), (520, 338), (526, 330), (541, 326), (555, 330), (561, 338), (561, 357)], W); L([(520, 396), (520, 415), (526, 422), (541, 424), (555, 422), (561, 415), (561, 396)], W); L([(514, 368), (522, 355), (541, 350), (559, 355), (567, 368)], W, 2.8); L([(522, 366), (520, 396)], W); L([(559, 366), (561, 396)], W); P([(526, 373), (555, 373), (557, 396), (524, 396)], W); L([(522, 402), (541, 405), (559, 402)], W)
    R = (120, 14, 14); d.rounded_rectangle((*X((826, 311)), *X((868, 328))), 2 * k, outline=R, width=int(1.6 * k)); P([(821, 315), (826, 315), (826, 324), (821, 324)], R); [P([(x, 314), (x + 7, 314), (x + 7, 325), (x, 325)], R) for x in (830, 839.5, 849, 858)]          # battery
    low = im.copy(); bar = '%.1f' % (psi * .0689476)
    for S_, txt, c_ in ((TPMS_P, bar.replace('.', ''), W), (TPMS_T, '%02d' % deg, Y)):
        for xs, y, w, h, t in S_:
            for x, n in zip(xs, txt): [P(q_, c_) for q_ in seg7(int(n), x, y, w, h, t)]
            if S_ is TPMS_P: x, y_ = xs[0] + w + 4.2, y + h - 4; P([(x - 3.4, y_ - 3.4), (x + 3.4, y_ - 3.4), (x + 3.4, y_ + 3.4), (x - 3.4, y_ + 3.4)], c_)
    a = np.vstack([np.asarray(q_.resize((1024, 256), Image.LANCZOS), float) for q_ in (im, low)]); save('tpms.dds', a); return a


def tpms_lua():
    """live display for Custom Shaders Patch: pressures in bar and temperatures of the four tyres, drawn over the lower half of tpms.dds"""
    r = lambda a: '{' + ','.join('%.1f' % v for v in a) + '}'; box = lambda q: r([TU(q[0][0]), TU(q[0][1]), TV(q[1]), q[2] * 1.1177, q[3] * 1.1833, q[4] * 1.15]); col = lambda c: 'rgbm(%.3f,%.3f,%.3f,1)' % tuple(v / 255 for v in c)
    return '''-- display of the tyre pressure monitor on the dashboard (made by textures.py; needs Custom Shaders Patch)
local ON = {[0]=%s}
local W, Y = %s, %s
local P = {[0]=%s}
local T = {[0]=%s}
local function shape(c, ...)
  for _, p in ipairs({...}) do ui.pathLineTo(p) end
  ui.pathFillConvex(c)
end
local function figure(n, x, y, w, h, t, col)
  local a, b, c, d, e, g, k = x + t / 2, x + w - t / 2, y + t / 2, y + h / 2, y + h - t / 2, t * .16, t / 2
  local function H(q) shape(col, vec2(a + g, q), vec2(a + g + k, q - k), vec2(b - g - k, q - k), vec2(b - g, q), vec2(b - g - k, q + k), vec2(a + g + k, q + k)) end
  local function V(q, u, v) shape(col, vec2(q, u + g), vec2(q + k, u + g + k), vec2(q + k, v - g - k), vec2(q, v - g), vec2(q - k, v - g - k), vec2(q - k, u + g + k)) end
  local s = ON[n]
  if s:find("a") then H(c) end
  if s:find("g") then H(d) end
  if s:find("d") then H(e) end
  if s:find("f") then V(a, c, d) end
  if s:find("b") then V(b, c, d) end
  if s:find("e") then V(a, d, e) end
  if s:find("c") then V(b, d, e) end
end
local function pair(q, v, col, dot)
  v = math.max(0, math.min(99, math.floor(v + .5)))
  figure(math.floor(v / 10), q[1], q[3], q[4], q[5], q[6], col)
  figure(v %% 10, q[2], q[3], q[4], q[5], q[6], col)
  if dot then local x, y = q[1] + q[4] + 4.7, q[3] + q[5] - 4.7 ui.drawRectFilled(vec2(x - 3.8, y - 3.8), vec2(x + 3.8, y + 3.8), col) end
end
function update(dt)
  ui.drawImage("car::tpms.dds", vec2(0, 0), vec2(1024, 256), rgbm(1, 1, 1, 1), vec2(0, .5), vec2(1, 1))
  for i = 0, 3 do
    local w = car.wheels[i]
    pair(P[i], w.tyrePressure * .689476, W, true)
    pair(T[i], w.tyreCoreTemperature, Y, false)
  end
end
''' % (', '.join('"%s"' % s for s in SEG7), col(TPMS_W), col(TPMS_Y), ', '.join(map(box, TPMS_P)), ', '.join(map(box, TPMS_T)))
