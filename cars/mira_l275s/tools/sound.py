"""sound.py [car folder in the game] : engine sound of the car.
The engine tones are our own (engine_loops.py: computed from levels measured in recordings of the real car). Everything else (skids, gears, wind, horn ..) and the frame of the bank
come from the sample project of the official modding kit (sdk/audio), in the built form the game itself has as car tatuusfa1. The kit was made for being used in mods.
sound.py [car folder] writes sfx/ there; sound.py --plain [car] puts an unchanged bank there (for comparing)."""
import sys, re, shutil, struct, uuid, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from acpath import CONTENT as CONTENT_
sys.path.insert(1, str(HERE.parent)); from physics import NAME; CONTENT = CONTENT_; SOURCE = 'tatuusfa1'; NOTE = 'source.txt'; CACHE = HERE.parent / 'sound'
MARK = bytes.fromhex('275a0c13e07b')      # ids of the changed bank differ from the original ones in the last bytes, both cars can be on the track together
LOW = 4e-4      # never quite silent: a silent loop would be put aside by the player and lose its step with the others
# per bank: tracks (gas, no gas) that get our tones; level in dB (inside as loud as the standard cars, compared in the game); other volume curves (event, parameter, track): points; events left out / silent
FRAMES = {'tatuusfa1': dict(track={'engine_int': ('46cc5be5', '3058148a'), 'engine_ext': ('b31646e4', '35c177df')}, level={'engine_int': 3., 'engine_ext': -3.}, drop=('turbo',), silent=('limiter',),
                            curve={('wind', 'speed', '4b2e5ece'): ((10, -42, .23), (80, -6, -1), (280, 1, 0)), ('bodywork', 'susp_travel_speed', '48c5d12a'): ((.1, -42, 0), (.2, -24, 0), (.3, -5, 0), (.5, 3, 0), (.7, 6, 0), (1, 10, 0))})}
# volume of the two groups against the throttle (dB)
GAS = {'on': ((0, -41), (.06, -26), (.2, -13), (.45, -5.5), (.75, -1.2), (1, 0)), 'off': ((0, 0), (.12, -1.5), (.35, -6), (.7, -18), (.95, -41))}


def events(src):
    L = [q for q in (CONTENT / 'sfx' / 'GUIDs.txt').read_text(encoding='utf-8', errors='replace').splitlines() if q.strip()]; own = [q for q in L if '/cars/%s/' % src in q]
    return own, [q for q in L if 'event:/cars/' not in q and 'bank:/' not in q], [q for q in L if q.endswith('bank:/' + src)]


def loops():   # computed once, kept in cars/mira_l275s/sound
    import engine_loops as E
    key = hashlib.md5((HERE / 'engine_loops.py').read_bytes() + (HERE / 'engine_tone.npz').read_bytes()).hexdigest(); f = CACHE / 'engine_loops.npz'
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if str(z['key']) == key: return {tuple([n.split('|')[0], n.split('|')[1], int(n.split('|')[2])]): (z['d%d' % i], *z['v'][i]) for i, n in enumerate(z['names'])}
    A = E.make(); CACHE.mkdir(exist_ok=True); N = list(A); np.savez_compressed(f, key=key, names=['%s|%s|%d' % k for k in N], v=np.array([[A[k][1], A[k][2], A[k][3]] for k in N]), **{'d%d' % i: (np.clip(A[k][0], -1, 1) * 32767).round().astype('<i2') for i, k in enumerate(N)}); return loops()


def build(src, target):
    from bank import Bank, Node, arr, lst, f32, gid
    own, _, _ = events(src); F = FRAMES[src]; ev = {q.split('/')[-1]: uuid.UUID(q.split('}')[0].strip('{')).bytes_le for q in own}; b = Bank(CONTENT / 'cars' / src / 'sfx' / (src + '.bank')); P = b.proj; rng = np.random.default_rng(5); new = lambda: rng.bytes(16); A = loops()
    get = lambda kind, sub: {n.first(sub).data[:16]: n for n in P.first(kind).kids if n.id != 'LCNT'}; W = get('WAIS', 'WAIB'); C = {n.data[:16]: n for n in P.all('CTRL')}; V = {n.data[:16]: n for n in P.all('CURV')}; tmpl = next(n for n in W.values() if n.first('PROP')); head = tmpl.first('PROP').data[:24]; gone_i, gone_c = set(), set(); samples = []
    def curve(pts): i = new(); return i, i + i + lst([f32(x, y, s) + b'\0' * 4 for x, y, s in pts])
    for e, tracks in F['track'].items():
        par = b.params(ev[e]); top = max(q[2] for g, q in b.par.items() if g == par['rpms']); tr = {k: next(n.data[:16] for n in P.all('GBSB') if n.data[:4].hex() == t) for k, t in zip(('on', 'off'), tracks)}
        for name, g in par.items():       # the old engine samples and their fades go
            sh = b.sheet(g); pm = sh.first('PMLB'); T, _ = arr(pm.data, 48); T = [t[:16] for t in T]; gone_i |= set(T); ct = next(k for k in sh.kids if k.id == 'CTRO'); keep = []
            for c in arr(ct.data)[0]:
                if C[c].data[16:32] in T or C[c].data[16:32] in tr.values(): gone_c.add(c)
                else: keep.append(c)
            pm.data = pm.data[:48] + lst([]); ct.data = lst(sorted(keep))
        sh = b.sheet(par['rpms']); trig, ctl = [], []
        for kind, t in tr.items():
            bus = next(n for n in P.all('GBUS') if n.first('GBSB').data[:16] == t); pr = bus.first('PRPS'); q = next((k for k in pr.kids if k.id == 'PROP'), None); c, (ci, cv) = new(), curve([(x, y, 0.) for x, y in GAS[kind]])     # volume of the group by the throttle
            q.data = q.data[:24] + lst([c]) + q.data[arr(q.data, 24)[1]:]; P.first('CTRS').kids.append(Node('CTRL', data=c + t + par['throttle'] + ci + struct.pack('<I', 0))); P.first('CRVS').kids.append(Node('CURV', data=cv)); th = next(k for k in b.sheet(par['throttle']).kids if k.id == 'CTRO'); th.data = lst(sorted(arr(th.data)[0] + [c]))
            R = sorted(r for (x, k, r) in A if x == e and k.startswith(kind))
            for i, r in enumerate(R):
                pcm, root, n, vol = A[next(k for k in A if k[0] == e and k[1].startswith(kind) and k[2] == r)]; w, wav = new(), new(); d = bytearray(tmpl.first('INST').data); struct.pack_into('<ff', d, 16, (vol + F['level'][e]) / 2, 0.);      # the player counts this field twice (measured)
                d[53:69] = par['rpms']; struct.pack_into('<f', d, 69, root); at = next(j for j in range(73, len(d) - 16) if any(d[j:j + 16] == g for g in b.bus)); d[at:at + 16] = t; struct.pack_into('<f', d, 115, 0.); f = []      # 115: start inside the sample (percent)
                if i: f.append(((R[i - 1], LOW, 0.), (r, 1, 0.)))
                if i + 1 < len(R): f.append(((r, 1, 0.), (R[i + 1], LOW, 0.)))
                fc = []
                for pts in f: c = new(); ci, cv = curve(pts); P.first('CTRS').kids.append(Node('CTRL', data=c + w + par['rpms'] + ci + struct.pack('<I', 4))); P.first('CRVS').kids.append(Node('CURV', data=cv)); fc.append(c)
                node = Node('LIST', 'WAIT', kids=[Node('WAIB', data=w + wav), Node('INST', data=bytes(d)), Node('LIST', 'PRPS', kids=[Node('LCNT', data=struct.pack('<I', 1)), Node('PROP', data=head + lst(sorted(fc)) + lst([]))])]); P.first('WAIS').kids.append(node); trig.append(w + f32(0, top)); ctl += fc; samples.append((wav, pcm))
        pm = sh.first('PMLB'); pm.data = pm.data[:48] + lst(sorted(trig)); ct = next(k for k in sh.kids if k.id == 'CTRO'); ct.data = lst(sorted(arr(ct.data)[0] + ctl))
    for (e, name, t), pts in F.get('curve', {}).items():      # other volume curves of our own
        hit = [C[c] for c in arr(next(k for k in b.sheet(b.params(ev[e])[name]).kids if k.id == 'CTRO').data)[0] if C[c].data[16:20].hex() == t and struct.unpack_from('<I', C[c].data, 64)[0] == 0]; assert len(hit) == 1, (e, name, len(hit))
        q = hit[0].data[48:64]; V[q].data = V[q].data[:32] + lst([f32(*x) + struct.pack('<I', i + 1 < len(pts) and any(z[2] for z in pts)) for i, x in enumerate(pts)])      # last field 1: bent as the editor draws a volume curve
    for e in F.get('silent', ()):
        for g in b.params(ev[e]).values():
            for c in arr(next(k for k in b.sheet(g).kids if k.id == 'CTRO').data)[0]:
                if struct.unpack_from('<I', C[c].data, 64)[0] == 0: q = C[c].data[48:64]; V[q].data = V[q].data[:32] + lst([f32(x, -80, 0) + b'\0' * 4 for x in (0, 1)])
    X = P.first('WAIS'); X.kids = [n for n in X.kids if n.id == 'LCNT' or n.first('WAIB').data[:16] not in gone_i]
    for n in P.first('CTRS').kids: 
        if n.id == 'CTRL' and n.data[16:32] in gone_i: gone_c.add(n.data[:16])
    cur = {n.data[48:64] for n in P.all('CTRL') if n.data[:16] in gone_c}
    for kind in ('CTRS', 'CRVS'): X = P.first(kind); X.kids = [n for n in X.kids if n.id == 'LCNT' or n.data[:16] not in (gone_c if kind == 'CTRS' else cur)]
    # samples: only those that are still played, then ours
    used = {n.data[16:32] for n in P.all('WAIB')}; X = P.first('WAVS'); keep, smp = [], []
    for n in X.kids:
        if n.id == 'LCNT': keep.append(n)
        elif n.data[:16] in used: k = struct.unpack_from('<I', n.data, 22)[0]; n.data = n.data[:22] + struct.pack('<I', len(smp)) + n.data[26:]; smp.append(b.smp[k]); keep.append(n); like = n.data
    for wav, pcm in samples: keep.append(Node('WAV ', data=wav + like[16:22] + struct.pack('<I', len(smp)) + like[26:])); smp.append(dict(freq=8, ch=1, off=0, n=len(pcm), ext=[(13, f32(abs(pcm).max() / 32768.))], data=pcm.tobytes()))
    X.kids = keep; b.smp = smp
    for kind, key in (('WAIS', lambda n: n.first('WAIB').data[:16]), ('WAVS', lambda n: n.data[:16]), ('CTRS', lambda n: n.data[:16]), ('CRVS', lambda n: n.data[:16])): X = P.first(kind); h = [n for n in X.kids if n.id == 'LCNT']; X.kids = h + sorted((n for n in X.kids if n.id != 'LCNT'), key=key); b.count(kind)
    own_ids = set(b.ids()); m = {g: g[:10] + bytes(x ^ y for x, y in zip(g[10:], MARK)) for g in own_ids}
    for n in P.all_data(): n.data = b.swap(n.data, m)
    b.save(target); return {k: str(uuid.UUID(bytes_le=m[g])) for k, g in ev.items()}, m


def install(dst, src=None, plain=False):
    d = Path(dst) / 'sfx'; src = src or SOURCE; bank = CONTENT / 'cars' / src / 'sfx' / (src + '.bank')
    if not bank.exists() or not (CONTENT / 'sfx' / 'GUIDs.txt').exists(): return 'sound: %s not found, car stays silent' % src
    own, common, bk = events(src); d.mkdir(exist_ok=True); t = d / (NAME + '.bank')
    if not own: return 'sound: no events of %s' % src
    ren = lambda q: q.replace('/cars/%s/' % src, '/cars/%s/' % NAME)
    if plain: shutil.copyfile(bank, t); own = [ren(q) for q in own]; note = src + ' (unchanged)'
    else:
        ids, m = build(src, t); own = ['{%s} event:/cars/%s/%s' % (ids[q.split('/')[-1]], NAME, q.split('/')[-1]) for q in own if q.split('/')[-1] not in FRAMES[src].get('drop', ())]; bk = [q.replace(q[1:37], str(uuid.UUID(bytes_le=m.get(uuid.UUID(q[1:37]).bytes_le, uuid.UUID(q[1:37]).bytes_le)))) for q in bk]; note = 'engine: own computed tones; other sounds and frame: ' + ('sample project of the official Assetto Corsa modding kit (sdk/audio)' if src == 'tatuusfa1' else src)
    (d / 'GUIDs.txt').write_text('\n'.join(own + common + [re.sub(r'bank:/%s$' % re.escape(src), 'bank:/' + NAME, q) for q in bk]) + '\n', encoding='utf-8'); (d / NOTE).write_text(note); return 'sound: %s (%d events, %.1f MB%s)' % (note, len(own), t.stat().st_size / 1e6, '' if src == 'tatuusfa1' else ', this PC only')


if __name__ == '__main__':
    a = [q for q in sys.argv[1:] if not q.startswith('--')]
    plain = '--plain' in sys.argv; print(install(CONTENT / 'cars' / NAME if plain or not a else a[0], a[0] if plain and a else None, plain))
