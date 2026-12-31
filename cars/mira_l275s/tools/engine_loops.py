"""engine_loops.py : makes the engine loops of the car by calculation, from the harmonic levels that were measured in the onboard recordings of the real car (engine_tone.npz, numbers only, see engine_measure.py).
Nothing of the recordings themselves is in the loops: every harmonic is a computed tone, its level follows  source(order) + cabin(frequency) + load.
All loops share the same phases and hold whole engine cycles, so loops of different speeds that run together stay in step and can be blended without beating."""
import os, sys, zlib
from pathlib import Path
import numpy as np
SR = 44100; HERE = Path(__file__).resolve().parent; KM = 120
ON_IN, OFF_IN = (1000, 1500, 2100, 2700, 3300, 3900, 4500, 5100, 5700, 6300, 6900, 7500, 8100), (900, 1500, 2200, 3000, 3800, 4600, 5400, 6200, 7000, 7800)
ON_EX, OFF_EX = (1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000), (950, 2300, 3800, 5300, 6800, 8000)
# loudness wanted, dB(A) of the loop against engine speed (inside as loud as the standard cars)
WANT = {'on_in': ((800, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500), (-37, -32.5, -27.5, -24, -21.3, -19.4, -18, -17, -16.6)), 'off_in': ((800, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500), (-37, -35.5, -33, -30.5, -28.5, -26.8, -25.5, -24.6, -24)),
        'on_ex': ((800, 2000, 3000, 4000, 5000, 6000, 7000, 8000), (-31, -27, -24, -21.5, -19.5, -18, -17, -16.5)), 'off_ex': ((800, 2000, 3000, 4000, 5000, 6000, 7000, 8000), (-32, -31, -30, -29, -28, -27, -26, -25.5))}
PRES = ((20, 200, 300, 900, 2000, 4000, 12000), (0, 0, 5.5, 6.5, 6, 5, 3))      # a little more middle than the microphone of the dash camera gave
EX_EQ = ((15, 30, 60, 90, 150, 200, 500, 1000, 2000, 4000, 8000), (-24, -15, -7.5, -4, -1.5, 0, 0, 2.5, 5, 6, 6))      # less boom at low revs; a little more treble, because the game's own distance filter takes some away again
EX_O = (1.5, 3, 4.5, 6, 7.5, 9, 10.5, 12, 13.5, 15, 18, 21, 24, 30, 45, 90); EX_L = (0, -6.5, -10, -12, -19, -25, -27, -31, -35, -38, -43, -47, -51, -56, -64, -80)   # beside the track (phone recordings of the passing car)
NOISE_IN = ((44, 88, 177, 354, 707, 1414, 2828, 5657, 11314, 20000), (-34, -24, -18, -14, -14, -16.5, -21.5, -26.5, -36, -50)); NOISE_EX = ((63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000), (-40, -36, -28, -23, -22, -23, -26, -32, -42))   # octave levels against the engine tones


def aw(f): f2 = np.asarray(f, float) ** 2; return (1.2589 * 12194 ** 2 * f2 * f2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2) + 1e-30)) ** 2


class Tone:
    def __init__(s, f=HERE / 'engine_tone.npz'):
        z = np.load(f); s.lf, s.g = np.log(z['nodes']), z['g'].copy(); s.a = {k: z[k + '_a'] for k in ('on', 'off')}; s.b = {k: (z[k + '_rpm'], z[k + '_b']) for k in ('on', 'off')}
        i = np.searchsorted(z['nodes'], 1500); base = s.g[i]; hz = z['nodes'][i:]; s.g[i:] = np.maximum(s.g[i:], base - np.log(10) / 10 * 8. * np.log2(hz / hz[0]))      # above 1.5 kHz the measured tones fade because the speed is not known exactly enough: falls 8 dB per octave instead
        s.res = {}
        for k in ('on', 'off'):      # half of what the model does not explain, where it was measured well
            r, H, N, n = z[k + '_rpm'], z[k + '_H'], z[k + '_N'], z[k + '_n']; o = np.arange(1, KM + 1); f = o[None] * r[:, None] / 120; sd = (np.maximum(H, 0) + N / 3) / np.sqrt(np.maximum(n[:, None] / 6, 3)); m = s.a[k][None] + np.interp(np.log(f), s.lf, z['g']) + s.b[k][1][:, None]; s.res[k] = (r, np.where(H > 2.5 * sd, np.clip((np.log(np.maximum(H, 1e-12)) - m) * .5, -.8, .8), 0))
    def amp(s, kind, rpm):   # amplitude of the harmonics of order .5, 1, 1.5 ..
        o = np.arange(1, KM * 4 + 1); f = o * rpm / 120; a = np.concatenate([s.a[kind], np.resize(s.a[kind][-12:], KM * 3)]); r, e = s.res[kind]; x = np.array([np.interp(rpm, r, e[:, i], left=0, right=0) for i in range(KM)]); p = a + np.interp(np.log(f), s.lf, s.g); p[:KM] += x; q = np.exp(p / 2) * 10 ** (np.interp(f, *PRES) / 20); q[f > 14000] = 0; return q


def curve(n, tau, rng):   # slow random change over the cycles, closed to a ring, rms 1
    w = np.exp(-.5 * (np.minimum(np.arange(n), n - np.arange(n)) / tau) ** 2); x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.fft.rfft(w), n); return x / x.std()


def loop(kind, rpm, amp, noise, sec=3., wide=1.):
    sec = 9. if rpm < 1600 else sec      # long loops near idle, so that no repeating pattern is heard while the car stands
    n = max(int(round(sec * rpm / 120)), 24); L = int(round(n * 120 / rpm * SR)); L += L & 1; root = n * 120 * SR / L; t = np.arange(L) * n / L; rng = np.random.default_rng(zlib.crc32(('%s%d' % (kind, rpm)).encode())); fix = np.random.default_rng(275); K = len(amp); phi = np.random.default_rng(68).uniform(-np.pi, np.pi, 480)[:K];      # phases chosen for low peaks
    side = fix.uniform(-1, 1, (K, 2)); amp = amp * 10 ** (np.clip((np.arange(1, K + 1) / 2 - 3) / 6, 0, 1) * fix.normal(0, 3., K) / 20); y = np.zeros((L, 2)); com = curve(n, 3., rng); fr = np.arange(1, K + 1) * rpm / 120; ref = amp.max(); ring = np.arange(n + 1)
    for k in np.where(amp > ref * 10 ** (-85 / 20))[0]:
        o = (k + 1) / 2; own = curve(n, 2.6, rng); sg = 1.1 if o == 1.5 else 2. if o <= 6 else 3.2; pj = min(.06 + .05 * o, 1.15);      # high tones are less steady, as in the recordings
        w = np.clip((fr[k] - 220) / 500, 0, 1) * wide
        for c in (0, 1):
            m = 10 ** (sg / 20 * (.55 * com + .83 * ((1 - .5 * w) * own + .7 * w * curve(n, 2.6, rng)))); q = pj * ((1 - .5 * w) * curve(n, 2.4 if o > 6 else 3.2, np.random.default_rng([k, n])) + .7 * w * curve(n, 2.4 if o > 6 else 3.2, rng)); mt = np.interp(t, ring, np.r_[m, m[0]]); qt = np.interp(t, ring, np.r_[q, q[0]]); y[:, c] += amp[k] * 10 ** (w * side[k, c] * 1.2 / 20) * mt * np.cos(2 * np.pi * (k + 1) * t + phi[k] + qt + w * side[k, c] * .5)
    P = (amp ** 2 / 2).sum(); f = np.fft.rfftfreq(L, 1 / SR); od = np.interp(np.log2(np.maximum(f, 20)), np.log2(noise[0]), noise[1]); psd = P * 10 ** (od / 10) / np.maximum(f, 20) * 1.414; psd[f < 40] = 0; pulse = 1 + .55 * np.cos(2 * np.pi * 3 * t + phi[2]) + .25 * np.cos(2 * np.pi * 6 * t + phi[5]); cm = np.fft.rfft(rng.standard_normal(L))
    for c in (0, 1): z = .55 * cm + .83 * np.fft.rfft(rng.standard_normal(L)); v = np.fft.irfft(z * np.sqrt(psd * SR / 2), L); y[:, c] += v * np.maximum(pulse, .1) / np.sqrt(1 + .55 ** 2 / 2 + .25 ** 2 / 2)
    X = abs(np.fft.rfft(y.mean(1))) ** 2; X[1:] *= 2; lev = 10 * np.log10((X * aw(f)).sum() / L ** 2 + 1e-20); return y, root, n, lev


def ex_amp(rpm, off=False):
    o = np.arange(1, 4 * KM + 1) / 2; f = o * rpm / 60; l = np.interp(np.log(o), np.log(EX_O), EX_L, left=-3); m3 = (np.arange(1, 4 * KM + 1) % 3 == 0); l = np.where(m3, l, l - (17 if off else 24)); l = l + (np.where(o >= 4.5, 2., 0) if off else 0) + np.interp(f, *EX_EQ); a = 10 ** (l / 20); a[f > 15000] = 0; return a


def make(verbose=False):
    T = Tone(); out = {}
    for ev, sets in (('engine_int', (('on_in', ON_IN), ('off_in', OFF_IN))), ('engine_ext', (('on_ex', ON_EX), ('off_ex', OFF_EX)))):
        for kind, R in sets:
            for r in R:
                a = T.amp(kind.split('_')[0], r) if kind.endswith('_in') else ex_amp(r, kind == 'off_ex'); y, root, n, lev = loop(kind, r, a, NOISE_IN if kind.endswith('_in') else NOISE_EX, wide=1. if kind.endswith('_in') else .5); y *= 10 ** ((np.interp(r, *WANT[kind]) - lev) / 20); pk = abs(y).max(); vol = 20 * np.log10(pk / .89); out[(ev, kind, r)] = (y / pk * .89, root, n, vol)
                if verbose: print('%-7s %5d root %.3f cycles %3d len %.2f s rms %5.1f dB peak %.2f' % (kind, r, root, n, len(y) / SR, 20 * np.log10(y.std()), pk))
    return out


if __name__ == '__main__': make(True)
