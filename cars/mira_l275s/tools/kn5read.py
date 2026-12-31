"""kn5read.py file.kn5 [tree|mats|tex] [filter] : structure of a kn5 (node names, positions, sizes, shaders). Used only to check the format; no shapes or textures of other cars are copied."""
import sys, struct
import numpy as np

class R:
    def __init__(s, b): s.b, s.p = b, 0
    def u(s): v = struct.unpack_from('<I', s.b, s.p)[0]; s.p += 4; return v
    def f(s, n=1): v = struct.unpack_from('<%df' % n, s.b, s.p); s.p += 4 * n; return v
    def by(s): v = s.b[s.p]; s.p += 1; return v
    def s(s): n = s.u(); v = s.b[s.p:s.p + n].decode('utf-8', 'replace'); s.p += n; return v

def read(path, geom=True):
    r = R(open(path, 'rb').read()); assert r.b[:6] == b'sc6969'; r.p = 6; ver = r.u()
    if ver > 5: r.u()
    tex = []
    for _ in range(r.u()):
        act = r.u(); n = r.s(); z = r.u(); tex.append((n, z)); r.p += z
    mats = []
    for _ in range(r.u()):
        m = dict(name=r.s(), shader=r.s(), blend=r.by(), at=r.by(), depth=r.u() if ver > 4 else 0, props={}, tex={})
        for _ in range(r.u()):
            k = r.s(); v = r.f(); a = r.f(9); m['props'][k] = (v[0], a)
        for _ in range(r.u()):
            sl = r.s(); i = r.u(); m['tex'][sl] = (i, r.s())
        mats.append(m)
    def node(depth, parent):
        kind = r.u(); d = dict(kind=kind, name=r.s(), depth=depth); nc = r.u(); d['active'] = r.by()
        if kind == 1:
            d['m'] = np.array(r.f(16)).reshape(4, 4); w = d['m'] @ parent
        else:
            w = parent; d['flags'] = (r.by(), r.by(), r.by())
            if kind == 3:
                nb = r.u(); d['bones'] = [(r.s(), r.f(16)) for _ in range(nb)]
            nv = r.u(); st = 44 if kind == 2 else 76
            V = np.frombuffer(r.b, '<f4', nv * st // 4, r.p).reshape(nv, st // 4); r.p += nv * st; ni = r.u(); I = np.frombuffer(r.b, '<u2', ni, r.p); r.p += ni * 2
            d['nv'], d['ni'] = nv, ni; d['mat'] = r.u(); d['layer'] = r.u(); d['lod'] = r.f(2)
            if kind == 2: d['sph'] = r.f(4); d['rend'] = r.by()
            P = V[:, :3]; d['lo'], d['hi'] = (P @ w[:3, :3] + w[3, :3]).min(0), (P @ w[:3, :3] + w[3, :3]).max(0)
            if geom: d['V'], d['I'] = V, I
        d['w'] = w; d['ch'] = [node(depth + 1, w) for _ in range(nc)]
        return d
    return ver, tex, mats, node(0, np.eye(4))

def walk(d):
    yield d
    for c in d['ch']: yield from walk(c)

if __name__ == '__main__':
    ver, tex, mats, root = read(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else 'tree'; flt = [q.lower() for q in sys.argv[3:]]
    if mode == 'tree':
        for d in walk(root):
            if flt and not any(q in d['name'].lower() for q in flt): continue
            t = '  ' * d['depth'] + d['name']
            if d['kind'] == 1:
                m = d['m']; w = d['w']; rot = '' if np.allclose(m[:3, :3], np.eye(3), atol=1e-4) else ' R ' + np.array2string(m[:3, :3].round(3).ravel(), separator=',', max_line_width=200)
                print(f"{t:<52} D at {np.array2string(w[3,:3].round(3), separator=',')}{rot}")
            else: print(f"{t:<52} {'M' if d['kind']==2 else 'S'} v{d['nv']} t{d['ni']//3} {mats[d['mat']]['name']}/{mats[d['mat']]['shader']} lo {d['lo'].round(2)} hi {d['hi'].round(2)} f{d['flags']} lay{d['layer']} lod{d['lod']} rend{d.get('rend')}")
    elif mode == 'mats':
        for m in mats:
            if flt and not any(q in (m['name'] + m['shader']).lower() for q in flt): continue
            print(m['name'], m['shader'], 'blend', m['blend'], 'at', m['at'], 'depth', m['depth'])
            print('   ', {k: round(v[0], 4) if not any(v[1]) else (round(v[0], 4), [round(q, 3) for q in v[1]]) for k, v in m['props'].items()})
            print('   ', m['tex'])
    else:
        print(ver, len(tex)); [print(n, z) for n, z in tex]
