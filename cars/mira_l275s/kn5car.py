"""kn5car.py : KN5 v6 writer for cars (node tree, tangents, car shaders). Written from the public format, based on source/kn5.py of the Honjo track.

Node  = dict(name, m=4x4 row-vector matrix (last row = position), ch=[...])
Mesh  = dict(name, v, n, uv, t (triangles), mat, shadow=True, transparent=False)  -> put in ch of a node; with bones = [(name of a node, 4x4 matrix from the car to the node at rest)] and w (points x bones) it bends between these nodes (shader ksSkinnedMesh)
Axes: +x left, +y up, +z forward. Triangles are wound so that cross(b-a, c-a) points along the normal. v = 0 is the top row of a picture.
"""
import struct
from pathlib import Path
import numpy as np

COM = dict(ksAmbient=.3, ksDiffuse=.3, ksSpecular=.1, ksSpecularEXP=20., ksEmissive=0., ksAlphaRef=0.)
REF = dict(fresnelC=.02, fresnelEXP=3., isAdditive=0., fresnelMaxLevel=.2)
MM = dict(fresnelC=.05, fresnelEXP=3.5, fresnelMaxLevel=.5, nmObjectSpace=0., isAdditive=2., useDetail=0., detailUVMultiplier=1., shadowBiasMult=0., damageZones=0., dirt=0., sunSpecular=0., sunSpecularEXP=200.)
SH = {  # shader: (extra properties, texture slots)
    'ksPerPixel': ({}, {'txDiffuse': 0}),
    'ksPerPixelAT': ({}, {'txDiffuse': 0}),
    'ksPerPixelReflection': (REF, {'txDiffuse': 0}),
    'ksPerPixelNM': ({**REF, 'nmObjectSpace': 0., 'boh': 0.}, {'txDiffuse': 0, 'txNormal': 1}),
    'ksPerPixelMultiMap': (MM, {'txDiffuse': 0, 'txNormal': 1, 'txMaps': 2, 'txDetail': 3}),
    'ksPerPixelMultiMap_NMDetail': ({**MM, 'detailNormalBlend': 1.}, {'txDiffuse': 0, 'txNormal': 1, 'txMaps': 2, 'txDetail': 3, 'txNormalDetail': 4}),
    'ksPerPixelMultiMap_damage_dirt': (MM, {'txDiffuse': 0, 'txNormal': 1, 'txMaps': 2, 'txDetail': 3, 'txDamage': 4, 'txDust': 5, 'txDamageMask': 21}),
    'ksSkinnedMesh': ({'bones': 0., **MM, 'boh': 0.}, {'txDiffuse': 0, 'txNormal': 1, 'txMaps': 2, 'txDetail': 3}),
    'ksWindscreen': ({}, {'txDiffuse': 0}),
    'ksTyres': ({'blurLevel': 0., 'dirtyLevel': 0., 'fresnelC': 0., 'fresnelEXP': 2., 'isAdditive': 0., 'fresnelMaxLevel': .03}, {'txDiffuse': 0, 'txNormal': 1, 'txDirty': 2, 'txBlur': 3, 'txNormalBlur': 4}),
    'ksBrakeDisc': ({'blurLevel': 0., 'glowLevel': 0., 'fresnelC': 0., 'fresnelEXP': 5., 'isAdditive': 0., 'fresnelMaxLevel': .1}, {'txDiffuse': 0, 'txNormal': 1, 'txGlow': 2, 'txBlur': 3, 'txNormalBlur': 4}),
    'ksBrokenGlass': ({**REF, 'nmObjectSpace': 0., 'glassDamage': 1., 'boh': 0.}, {'txDiffuse': 0, 'txNormal': 1}),
}


def T(x=0., y=0., z=0., R=None):
    m = np.eye(4); m[3, :3] = x, y, z
    if R is not None: m[:3, :3] = R
    return m


def node(name, m=None, ch=None): return dict(name=name, m=np.eye(4) if m is None else np.asarray(m, float), ch=list(ch or []))


def _s(f, v): b = v.encode('utf-8'); f.write(struct.pack('<I', len(b))); f.write(b)


def tangents(v, n, uv, t):
    a, b, c = t.T; e1, e2 = v[b] - v[a], v[c] - v[a]; d1, d2 = uv[b] - uv[a], uv[c] - uv[a]; det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    tg = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * np.sign(det)[:, None]; tg /= np.maximum(np.linalg.norm(tg, axis=1), 1e-12)[:, None]; T_ = np.zeros_like(v)
    for k in range(3): np.add.at(T_, t[:, k], tg)
    T_ -= n * (T_ * n).sum(1)[:, None]; l = np.linalg.norm(T_, axis=1); bad = l < 1e-6
    if bad.any(): q = np.where(abs(n[bad][:, :1]) < .9, [[1., 0, 0]], [[0, 0, 1.]]); q = q - n[bad] * (q * n[bad]).sum(1)[:, None]; T_[bad] = q; l = np.linalg.norm(T_, axis=1)
    return T_ / np.maximum(l, 1e-12)[:, None]


def plain(n):
    """tangents for surfaces without a relief picture: the same on both halves of the car (a flat normal map cannot store exact zero, mirrored tangents would show a faint line in the middle)"""
    t = np.stack([n[:, 2], np.zeros(len(n)), -n[:, 0]], 1); l = np.linalg.norm(t, axis=1); t[l < 1e-4] = (1, 0, 0); return t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]


def split(m):
    """a mesh with more than 65000 vertices -> several"""
    if len(m['v']) <= 65000: return [m]
    out, t = [], np.asarray(m['t']); k = 0
    while len(t):
        lo, hi = 0, len(t)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(np.unique(t[:mid])) <= 65000: lo = mid
            else: hi = mid - 1
        u, inv = np.unique(t[:lo], return_inverse=True); out.append({**m, 'name': f"{m['name']}_{k}", 'v': m['v'][u], 'n': m['n'][u], 'uv': m['uv'][u], 't': inv.reshape(-1, 3)}); t = t[lo:]; k += 1
    return out


def write(path, root, materials, texdir):
    used = []

    def scan(n):
        for c in n.get('ch', []):
            if 'v' in c: used.append(c['mat'])
            else: scan(c)
    scan(root); mats = [m for m in materials if m['name'] in set(used)]; miss = set(used) - {m['name'] for m in mats}; assert not miss, f'materials missing: {miss}'
    ids = {m['name']: i for i, m in enumerate(mats)}; tex = []
    for m in mats:
        for s in SH[m['shader']][1]:
            if m['tex'][s] not in tex: tex.append(m['tex'][s])
    stat = dict(meshes=0, tris=0, verts=0); flat = {m['name'] for m in mats if all(m['tex'][q] == 'flat_nm.dds' for q in SH[m['shader']][1] if 'Normal' in q)}
    with open(path, 'wb') as f:
        f.write(b'sc6969' + struct.pack('<2I', 6, 0) + struct.pack('<I', len(tex)))
        for t in tex:
            d = (Path(texdir) / t).read_bytes(); f.write(struct.pack('<I', 1)); _s(f, t); f.write(struct.pack('<I', len(d))); f.write(d)
        f.write(struct.pack('<I', len(mats)))
        for m in mats:
            ex, slots = SH[m['shader']]; _s(f, m['name']); _s(f, m['shader']); f.write(struct.pack('<BBI', int(m.get('blend', 0)), int(m.get('at', m['shader'].endswith('AT'))), int(m.get('depth', 0))))
            p = {**COM, **ex, **m.get('props', {})}; f.write(struct.pack('<I', len(p)))
            for k, v in p.items(): _s(f, k); f.write(struct.pack('<f', float(v)) + bytes(36))
            f.write(struct.pack('<I', len(slots)))
            for s, i in slots.items(): _s(f, s); f.write(struct.pack('<I', i)); _s(f, m['tex'][s])

        def head(kind, name, n): f.write(struct.pack('<I', kind)); _s(f, name); f.write(struct.pack('<IB', n, 1))

        def mesh(m):
            v, n, uv, t = np.asarray(m['v'], float), np.asarray(m['n'], float), np.asarray(m['uv'], float), np.asarray(m['t'], np.int64); assert np.isfinite(v).all() and np.isfinite(n).all() and np.isfinite(uv).all(), m['name']
            assert len(t) and t.max() < len(v) <= 65535, m['name']; tg = plain(n) if m['mat'] in flat else tangents(v, n, uv, t); bo = m.get('bones'); head(3 if bo else 2, m['name'], 0); f.write(struct.pack('<3B', int(m.get('shadow', True)), 1, int(m.get('transparent', False))))
            if bo:
                f.write(struct.pack('<I', len(bo)))
                for k, B in bo: _s(f, k); f.write(np.asarray(B, '<f4').tobytes())
                w = np.asarray(m['w'], float); assert w.shape == (len(v), len(bo)) and len(bo) <= 4 and np.allclose(w.sum(1), 1); z = np.zeros((len(v), 4 - len(bo))); f.write(struct.pack('<I', len(v))); f.write(np.hstack((v, n, uv, tg, w, z, np.tile(np.arange(len(bo)), (len(v), 1)), z - 1)).astype('<f4').tobytes()); f.write(struct.pack('<I', t.size)); f.write(t.astype('<u2').tobytes()); f.write(struct.pack('<II2f', ids[m['mat']], int(m.get('layer', 0)), float(m.get('lod_in', 0)), float(m.get('lod_out', 0)))); stat['meshes'] += 1; stat['tris'] += len(t); stat['verts'] += len(v); return
            f.write(struct.pack('<I', len(v))); f.write(np.hstack((v, n, uv, tg)).astype('<f4').tobytes()); f.write(struct.pack('<I', t.size)); f.write(t.astype('<u2').tobytes()); c = (v.min(0) + v.max(0)) / 2
            f.write(struct.pack('<II2f4fB', ids[m['mat']], int(m.get('layer', 0)), float(m.get('lod_in', 0)), float(m.get('lod_out', 0)), *c, float(np.linalg.norm(v - c, axis=1).max()), 1)); stat['meshes'] += 1; stat['tris'] += len(t); stat['verts'] += len(v)

        def walk(n):
            ch = []
            # plain meshes, then bending meshes, then nodes: the game without the Custom Shaders Patch sets the matrix only when it enters a node, so a plain mesh behind a child node or behind a bending mesh is drawn somewhere else (seen on 31 Dec 2026)
            for c in sorted(n['ch'], key=lambda c: 2 if 'v' not in c else 1 if c.get('bones') else 0): ch += split(c) if 'v' in c else [c]
            head(1, n['name'], len(ch)); f.write(np.asarray(n['m'], '<f4').tobytes())
            for c in ch: mesh(c) if 'v' in c else walk(c)
        walk(root)
    return stat


def smooth_normals(v, t, angle=40.):
    """split vertices where faces meet at more than `angle` degrees; returns v, n, t and the index of the source vertex"""
    v, t = np.asarray(v, float), np.asarray(t, np.int64); fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); ar = np.linalg.norm(fn, axis=1); keep = ar > 1e-14; t, fn, ar = t[keep], fn[keep], ar[keep]; u = fn / ar[:, None]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cor = t.ravel(); face = np.repeat(np.arange(len(t)), 3); e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); ef = np.tile(np.arange(len(t)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, ef = e[o], ef[o]; same = (e[1:] == e[:-1]).all(1); a, b = ef[:-1][same], ef[1:][same]; ev = e[1:][same]; ok = (u[a] * u[b]).sum(1) > np.cos(np.radians(angle)); a, b, ev = a[ok], b[ok], ev[ok]
    idx = {}   # corner id of (face, vertex)
    cid = np.full((len(t), 3), -1); cid[:] = np.arange(len(t) * 3).reshape(-1, 3)
    def corner(fc, vx): return cid[fc][np.arange(len(fc)), (t[fc] == vx[:, None]).argmax(1)]
    r, c = [], []
    for k in (0, 1): r.append(corner(a, ev[:, k])); c.append(corner(b, ev[:, k]))
    r, c = np.concatenate(r), np.concatenate(c); lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(t.size, t.size)), directed=False)[1]; m = lab.max() + 1
    # angle weighted normals
    w = np.zeros((len(t), 3)); P = v[t]
    for k in range(3): p, q = P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]; w[:, k] = np.arccos(np.clip((p * q).sum(1) / np.maximum(np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1), 1e-15), -1, 1))
    N = np.zeros((m, 3)); np.add.at(N, lab, (u[:, None] * w[:, :, None]).reshape(-1, 3)); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]; src = np.zeros(m, np.int64); src[lab] = cor
    return v[src], N, lab.reshape(-1, 3), src
