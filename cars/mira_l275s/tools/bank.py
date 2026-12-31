"""bank.py : reads, changes and writes FMOD sound banks (RIFF 'FEV ' tables + FSB5 samples) as Assetto Corsa uses them (format 0x50, FMOD 1.08).
Tables (all numbers little endian, ids are 16 byte GUIDs, lists are  u16 count*2+1, u16 element size, elements):
  EVTB event: id, 0, timeline, input bus, master bus .. , list of parameters          PRMB parameter: id, flags, name, min, max ..
  PMLB parameter sheet: id, id, event, list of (instrument, start, length)             CTRO: list of the controllers that hang on it
  WAIB instrument: id, wave     INST: 16 volume dB, 20 pitch, 24 loops, 53 auto pitch parameter, 69 root value, then the track     PRPS/PROP: its controllers
  CTRL controller: id, target, parameter, curve, type (0 volume dB, 4 fade 0..1, 1000.. effect values)     CURV: id, id, list of (x, y, shape, kind)
  WAV: id, .., u32 sample number     SNDH: offset and size of the FSB5 block"""
import struct, uuid


class Node:
    __slots__ = ('id', 'kind', 'data', 'kids')
    def __init__(s, i, kind=None, data=b'', kids=None): s.id, s.kind, s.data, s.kids = i, kind, data, kids
    def all(s, name):   # every chunk of that id (or list of that kind) below this one
        for k in s.kids or ():
            if (k.kind or k.id) == name: yield k
            yield from k.all(name)
    def first(s, name): return next(s.all(name), None)
    def all_data(s):
        for k in s.kids or ():
            if k.kids is None: yield k
            else: yield from k.all_data()


def _read(b, o, e):
    r = []
    while o + 8 <= e:
        t = b[o:o + 4]; n = struct.unpack_from('<I', b, o + 4)[0]; q = o + 8
        r.append(Node('LIST', b[q:q + 4].decode('latin1'), kids=_read(b, q + 4, q + n)) if t == b'LIST' else Node(t.decode('latin1'), data=b[q:q + n])); o = q + n + (n & 1)
    return r


def _size(n, at):   # bytes of the chunk with its head and padding
    k = 4 + sum(_size(c, 0) for c in n.kids) if n.kids is not None else len(n.data); return 8 + k + (k & 1)


def _write(n, out):
    if n.kids is None: out += struct.pack('<4sI', n.id.encode('latin1'), len(n.data)) + n.data; out += b'\0' * (len(n.data) & 1); return
    k = 4 + sum(_size(c, 0) for c in n.kids); out += struct.pack('<4sI4s', b'LIST', k, n.kind.encode('latin1'))
    for c in n.kids: _write(c, out)


def arr(b, o=0):   # list -> (elements, end)
    c = struct.unpack_from('<H', b, o)[0]; n = c >> 1
    if not n: return [], o + 2
    z = struct.unpack_from('<H', b, o + 2)[0]; return [b[o + 4 + z * i:o + 4 + z * i + z] for i in range(n)], o + 4 + z * n


def lst(el): return struct.pack('<H', 1) if not el else struct.pack('<HH', len(el) * 2 + 1, len(el[0])) + b''.join(el)
def gid(): return uuid.uuid4().bytes_le
def f32(*v): return struct.pack('<%df' % len(v), *v)


class Bank:
    def __init__(s, path):
        b = open(path, 'rb').read(); assert b[:4] == b'RIFF' and b[8:12] == b'FEV '; s.top = _read(b, 12, 8 + struct.unpack_from('<I', b, 4)[0]); s.proj = next(n for n in s.top if n.kind == 'PROJ'); s.raw = b
        o = b.find(b'FSB5'); s.fsb_at = o; _, s.ver, s.ns, hs, nn, ds, s.mode, _ = struct.unpack_from('<4s7I', b, o); s.fsb_head = b[o:o + 60]; q = o + 60; s.smp = []; d = o + 60 + hs + nn; s.names = b[o + 60 + hs:d]
        for i in range(s.ns):
            a = q; r = struct.unpack_from('<Q', b, q)[0]; q += 8; more = r & 1; x = []
            while more: h = struct.unpack_from('<I', b, q)[0]; more = h & 1; z = (h >> 1) & 0xffffff; x.append((h >> 25, b[q + 4:q + 4 + z])); q += 4 + z
            s.smp.append(dict(freq=(r >> 1) & 15, ch=(r >> 5) & 3, off=((r >> 7) & 0x7ffffff) * 32, n=r >> 34, ext=x))
        en = sorted(m['off'] for m in s.smp) + [ds]
        for m in s.smp: m['data'] = b[d + m['off']:d + en[en.index(m['off']) + 1]]
        s.orig = list(s.smp); s.ev = {n.data[:16]: n for n in s.proj.all('EVTB')}; s.par = {}
        for n in s.proj.all('PRMB'): k = struct.unpack_from('<H', n.data, 21)[0]; s.par[n.data[:16]] = (n.data[23:23 + k].decode('latin1').strip('\0'),) + struct.unpack_from('<ff', n.data, 23 + k)
        s.bus = {n.data[:16] for k in ('GBSB', 'MBSB', 'IBSB') for n in s.proj.all(k)}
    def ids(s):   # everything that is defined in this bank
        for k in ('BNKI', 'IBSB', 'GBSB', 'MBSB', 'BEFB', 'PEFB', 'EVTB', 'TLNB', 'PMLB', 'PRMB', 'CTRL', 'CURV', 'MAP ', 'WAIB', 'WAV ', 'MODU', 'TRNB'):
            for n in s.proj.all(k): yield n.data[:16]
    @staticmethod
    def swap(d, m):   # ids stand at any byte position
        if len(d) < 16: return d
        d = bytearray(d); i = 0
        while i + 16 <= len(d):
            q = m.get(bytes(d[i:i + 16]))
            if q: d[i:i + 16] = q; i += 16
            else: i += 1
        return bytes(d)
    def params(s, event): return {s.par[g][0]: g for g in arr(s.ev[event].data, 93)[0]}
    def sheet(s, param):   # PMLO of a parameter
        return next(n for n in s.proj.all('PMLO') if n.first('PMLB').data[:16] == param)
    def count(s, kind): n = s.proj.first(kind); c = next(k for k in n.kids if k.id == 'LCNT'); c.data = struct.pack('<I', len(n.kids) - 1)
    def save(s, path):
        s.same = len(s.smp) == s.ns and all('t' not in m and m is q for m, q in zip(s.smp, s.orig))
        # samples first
        head, data = b'', bytearray()
        for m in s.smp:
            while len(data) % 32: data += b'\0'
            x = b''.join(struct.pack('<I', (t << 25) | (len(e) << 1) | (i + 1 < len(m['ext']))) + e for i, (t, e) in enumerate(m['ext'])); head += struct.pack('<Q', bool(m['ext']) | m['freq'] << 1 | m['ch'] << 5 | (len(data) // 32) << 7 | m['n'] << 34) + x; data += m['data']
        while len(data) % 32: data += b'\0'
        nm = s.names if s.same else b''.join(struct.pack('<I', 4 * len(s.smp) + 6 * i) for i in range(len(s.smp))) + b''.join(b's%04d\0' % i for i in range(len(s.smp))); nm += b'\0' * (-(60 + len(head) + len(nm)) % 32)
        fsb = struct.pack('<4s7I', b'FSB5', s.ver, len(s.smp), len(head), len(nm), len(data), s.mode, 0) + s.fsb_head[32:60] + head + nm + bytes(data)
        sh = s.proj.first('SNDH'); sh.data = sh.data[:4] + struct.pack('<II', 0, len(fsb)); out = bytearray(b'FEV ')
        for n in s.top:
            if n.id != 'SND ': _write(n, out)
        at = 8 + len(out) + 8; gap = -at % 32; old = next((n for n in s.top if n.id == 'SND '), None); at += gap; body = b'\0' * gap + fsb
        i = bytes(out).rfind(b'SNDH'); struct.pack_into('<II', out, i + 12, at, len(fsb)); out += struct.pack('<4sI', b'SND ', len(body)) + body + b'\0' * (len(body) & 1); open(path, 'wb').write(struct.pack('<4sI', b'RIFF', len(out)) + bytes(out))
