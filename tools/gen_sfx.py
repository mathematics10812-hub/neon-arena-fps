"""Offline renderer for Neon Arena sound effects.

Builds each sound from physical parts (crack, blast, body, mechanics, room echo)
and writes ordinary WAV files. The game only plays the resulting files.
"""
import numpy as np, os, sys
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR = 44100
OUT = sys.argv[1] if len(sys.argv) > 1 else 'wav'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)

def t(d): return np.arange(int(d * SR)) / SR
def noise(d): return rng.standard_normal(int(d * SR))
def filt(x, kind, f, order=2):
    if kind == 'band':
        sos = butter(order, [f[0] / (SR / 2), min(.999, f[1] / (SR / 2))], 'bandpass', output='sos')
    else:
        sos = butter(order, min(.999, f / (SR / 2)), kind, output='sos')
    return sosfilt(sos, x)
def env(d, a, dec, shape=1.0):
    tt = t(d); e = np.exp(-tt / dec) ** shape
    if a > 0: e *= np.clip(tt / a, 0, 1)
    return e
def pad(x, n):
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros(n - len(x))])
def mix(n, *parts):
    y = np.zeros(n)
    for off, x, g in parts:
        i = int(off * SR); x = x[:max(0, n - i)]; y[i:i + len(x)] += g * x
    return y
def modes(d, freqs, decays, amps, jitter=0.0):
    tt = t(d); y = np.zeros(len(tt))
    for f, dc, a in zip(freqs, decays, amps):
        f = f * (1 + jitter * rng.uniform(-1, 1))
        y += a * np.sin(2 * np.pi * f * tt + rng.uniform(0, 6.28)) * np.exp(-tt / dc)
    return y
def thump(d, f0, f1, dec):
    tt = t(d); f = f1 + (f0 - f1) * np.exp(-tt / (dec * .5))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / dec)
def A(*xs):
    n = max(len(x) for x in xs); return sum(pad(x, n) for x in xs)
def click(d=.012, lo=1800, hi=9000, dec=.002):
    return filt(noise(d), 'band', (lo, hi)) * env(d, 0, dec)
def room_ir(d, dec, bright=4000, early=((.011, .5), (.023, .35), (.041, .3), (.09, .22), (.17, .14))):
    """Outdoor arena: walls give a few early slaps, then a diffuse decaying tail."""
    n = int(d * SR); ir = np.zeros(n); ir[0] = 1
    for dt, g in early:
        i = int(dt * SR)
        if i < n: ir[i] += g * rng.choice([-1, 1])
    tail = filt(noise(d), 'low', bright) * np.exp(-t(d) / dec) * .06
    tail[:int(.02 * SR)] *= np.linspace(0, 1, int(.02 * SR))
    return ir + tail
def verb(x, d, dec, wet=.35, bright=4000):
    w = fftconvolve(x, room_ir(d, dec, bright))[:len(x) + int(d * SR)]
    return pad(x, len(w)) * (1 - wet) + w * wet
def finish(x, peak=.89, drive=1.4):
    x = np.tanh(drive * x / (np.max(np.abs(x)) + 1e-9))
    fade = int(.01 * SR); x[-fade:] *= np.linspace(1, 0, fade)
    # remove DC and sub-audible rumble
    x = filt(x, 'high', 25)
    return x / (np.max(np.abs(x)) + 1e-9) * peak
def save(name, x, peak=.89, drive=1.4):
    x = finish(x, peak, drive)
    wavfile.write(f'{OUT}/{name}.wav', SR, (x * 32767).astype(np.int16))

# ---------------------------------------------------------------- gunshots
def gunshot(crack, blast_dec, body_f, body_dec, lp, mech=None, tail=1.2, tail_dec=.35, sub=1.0, wet=.32, extra_low=0):
    n = int((tail + .2) * SR)
    c = filt(noise(.006), 'high', 2500) * env(.006, 0, .0012) * crack       # supersonic crack
    bl = noise(.5) * env(.5, .0004, blast_dec, 1.0)                          # muzzle blast
    bl = filt(bl, 'low', lp, 2) + .7 * filt(bl, 'band', (700, 3200), 1)
    body = thump(.45, body_f * 2.2, body_f, body_dec) * sub                   # chest punch
    lowb = filt(noise(.6), 'low', 160, 2) * env(.6, .002, body_dec * 1.8) * extra_low
    y = mix(n, (0, c, 1.0), (.0008, bl, 1.4), (.0005, body, .55), (0, lowb, .45))
    if mech is not None: y = mix(n, (0, y, 1), *mech)
    return verb(y, tail, tail_dec, wet)[:n]

def action(f0, dec=.018, g=.12):
    return (0, A(modes(.06, [f0, f0 * 1.47, f0 * 2.31, f0 * 3.12], [dec, dec * .7, dec * .5, dec * .3], [1, .6, .4, .25], .03), click(.01) * .8), g)

for v in range(3):
    j = 1 + rng.uniform(-.06, .06)
    save(f'pistol_{v}', gunshot(1.0, .022, 140 * j, .05, 3800 * j, [(.012, action(2600 * j)[1], .1)], tail=1.0, tail_dec=.28, sub=.9))
    save(f'smg_{v}', gunshot(.8, .016, 170 * j, .035, 4200 * j, [(.01, action(3100 * j)[1], .08)], tail=.8, tail_dec=.22, sub=.7, wet=.26))
    save(f'rifle_{v}', gunshot(1.3, .03, 110 * j, .06, 3000 * j, [(.014, action(2200 * j)[1], .08)], tail=1.3, tail_dec=.36, sub=1.1, extra_low=.5))
    save(f'shotgun_{v}', gunshot(.9, .05, 85 * j, .09, 2800 * j, None, tail=1.6, tail_dec=.45, sub=1.0, wet=.36, extra_low=.5), drive=1.8)
    save(f'sniper_{v}', gunshot(1.8, .06, 70 * j, .11, 3400 * j, None, tail=2.4, tail_dec=.7, sub=1.1, wet=.42, extra_low=.55), drive=1.9)

# ---------------------------------------------------------------- weapon handling
def metal_hit(f0, dec=.03, d=.12, bright=1.0):
    return A(modes(d, [f0, f0 * 1.58, f0 * 2.7, f0 * 3.9, f0 * 5.2], [dec, dec * .8, dec * .5, dec * .35, dec * .25],
                 [1, .7, .5 * bright, .35 * bright, .2 * bright], .02), click(.012, 1500, 9000, .0025) * 1.2)
def friction(d, lo, hi, rough=1.0):
    g = filt(noise(d), 'band', (lo, hi))
    grain = 1 + rough * filt(np.abs(noise(d)), 'low', 60)
    return g * grain * np.sin(np.linspace(0, np.pi, len(g))) ** .7
def short_verb(x): return verb(x, .35, .07, .18, 6000)

save('mag_out', short_verb(mix(int(.35 * SR), (0, metal_hit(1900, .02), .9), (.02, friction(.13, 1200, 5000), .25), (.15, metal_hit(1300, .015), .3))))
save('mag_in', short_verb(mix(int(.35 * SR), (0, friction(.07, 900, 4500), .25), (.07, metal_hit(900, .03), 1.0), (.07, thump(.1, 260, 160, .03), .8), (.1, metal_hit(2400, .015), .7))))
save('charge', short_verb(mix(int(.45 * SR), (0, metal_hit(2100, .02), .6), (.01, friction(.1, 1500, 6000), .3), (.13, metal_hit(1500, .04), 1.0), (.13, thump(.08, 300, 180, .025), .6))))
save('slide_rel', short_verb(mix(int(.35 * SR), (0, metal_hit(1700, .035), 1.0), (0, thump(.08, 320, 200, .02), .6))))
save('pump_back', short_verb(mix(int(.4 * SR), (0, friction(.12, 500, 3000, 1.5), .5), (.11, metal_hit(900, .035), 1.0), (.11, thump(.1, 200, 120, .04), .9))))
save('pump_fwd', short_verb(mix(int(.4 * SR), (0, friction(.1, 600, 3500, 1.5), .45), (.09, metal_hit(1200, .04), 1.0), (.09, thump(.1, 240, 140, .035), .8))))
save('bolt_open', short_verb(mix(int(.4 * SR), (0, metal_hit(2300, .02), .8), (.06, friction(.12, 1800, 7000), .35), (.17, metal_hit(1600, .03), .8))))
save('bolt_close', short_verb(mix(int(.4 * SR), (0, friction(.1, 1800, 7000), .3), (.1, metal_hit(1400, .035), 1.0), (.16, metal_hit(2600, .02), .8))))
save('shell_in', short_verb(mix(int(.3 * SR), (0, friction(.06, 700, 3000), .3), (.05, thump(.07, 420, 300, .02), .8), (.055, metal_hit(2900, .012), .5))))
save('draw', short_verb(mix(int(.45 * SR), (0, friction(.25, 300, 2500, 2), .35), (.12, metal_hit(1800, .02), .5), (.22, metal_hit(2700, .015), .35))), drive=1.0)
save('dry', short_verb(metal_hit(3000, .012, .08)), drive=1.0)
for v in range(3):  # brass casing: two or three tiny bounces
    f = 4200 * (1 + rng.uniform(-.08, .08))
    b = lambda g: modes(.15, [f, f * 1.36, f * 2.05, f * 2.9], [.06, .04, .025, .015], [1, .6, .5, .3], .01) * g
    save(f'casing_{v}', mix(int(.45 * SR), (0, b(1), 1), (.11, b(.55), 1), (.19, b(.3), 1), (.24, b(.15), 1)), peak=.6, drive=1.0)
save('shellcase', mix(int(.4 * SR), (0, A(thump(.06, 520, 380, .015), click(.01, 800, 4000) * .5), 1), (.13, thump(.05, 520, 380, .012), .5)), peak=.6, drive=1.0)

# ---------------------------------------------------------------- body / movement
def step(heavy=1.0):
    d = .14
    y = filt(noise(d), 'low', 1600 * (1 + rng.uniform(-.2, .2))) * env(d, .002, .022)
    y += thump(d, 140, 80, .03) * .8 * heavy
    y += filt(noise(d), 'band', (2500, 7000)) * env(d, .004, .03) * .12   # grit
    return verb(y, .3, .06, .15, 3000)
for v in range(4): save(f'step_{v}', step(), peak=.5, drive=1.2)
save('land', verb(mix(int(.3 * SR), (0, step(1.6), 1), (.03, filt(noise(.12), 'band', (1500, 6000)) * env(.12, .005, .04), .2)), .35, .07, .15, 3000), peak=.7)
save('slide', verb(A(friction(.65, 500, 5000, 2.5) * np.linspace(1, .4, int(.65 * SR)), mix(int(.65 * SR), (0, thump(.1, 120, 70, .03), .6))), .4, .08, .15, 4000), peak=.55, drive=1.3)
def cloth(d): return friction(d, 400, 4000, 3) * .8
save('cloth', cloth(.22), peak=.4, drive=1.0)
save('hurt', verb(mix(int(.35 * SR), (0, thump(.2, 120, 60, .05), 1.2), (0, filt(noise(.15), 'low', 900) * env(.15, .002, .03), .6), (.02, cloth(.12), .4)), .3, .06, .15, 3000), peak=.8)

# ---------------------------------------------------------------- feedback
save('hitmark', A(modes(.08, [3100, 4650, 6900], [.02, .012, .008], [1, .5, .3]), click(.01, 3000, 9000, .0015) * .7), peak=.55, drive=1.2)
def bell(f, d=.9): return modes(d, [f, f * 2.0, f * 2.76, f * 4.07, f * 5.4], [.35, .25, .14, .08, .05], [1, .45, .3, .18, .1])
save('kill', mix(int(1.0 * SR), (0, bell(1046), 1), (.07, bell(1568), .8)), peak=.55, drive=1.0)

# ---------------------------------------------------------------- grenades
save('pin', verb(mix(int(.4 * SR), (0, friction(.06, 2500, 8000), .3), (.05, modes(.25, [3700, 5600, 8200], [.08, .05, .03], [1, .6, .3]), 1)), .3, .06, .15, 6000), peak=.6, drive=1.0)
save('spoon', verb(A(modes(.4, [2900, 4100, 6300, 8700], [.1, .07, .04, .02], [1, .7, .4, .2]), click(.008)), .3, .06, .15, 6000), peak=.55, drive=1.0)
save('throw', filt(noise(.35), 'band', (500, 2500)) * np.sin(np.linspace(0, np.pi, int(.35 * SR))) ** 2, peak=.45, drive=1.0)
save('nade_bounce', verb(A(metal_hit(760, .05, .2), thump(.15, 220, 140, .03) * .8), .3, .06, .15, 4000), peak=.55)

def explosion(d=3.2, dec=.35, lp=900, sub=60, deb=True):
    n = int(d * SR)
    crack = filt(noise(.01), 'high', 1500) * env(.01, 0, .002)
    roar = noise(d) * env(d, .002, dec)
    cut = np.maximum(120, lp * np.exp(-t(d) / .5))      # darkens as it rolls away
    seg = 2048; r2 = np.zeros(n)
    for i in range(0, n, seg):                          # time-varying low-pass in blocks
        blk = roar[max(0, i - 4096):i + seg]
        r2[i:i + seg] = filt(blk, 'low', cut[i], 2)[-len(roar[i:i + seg]):]
    boom = thump(d, sub * 2, sub * .6, dec * .8) * .7
    cr = np.zeros(n)                                    # crackle
    for k in rng.integers(int(.02 * SR), int(.7 * SR), 70):
        b = filt(noise(.004), 'band', (1500, 7000)) * env(.004, 0, .0008); cr[k:k + len(b)] += b * rng.uniform(.1, .5) * np.exp(-k / SR / .35)
    y = mix(n, (0, crack, 1.2), (0, r2, 2.2), (0, boom, 1.0), (0, cr, 1.6), (0, filt(noise(d), 'band', (400, 2500), 1) * env(d, .002, dec * .45), .9))
    if deb:                                             # debris raining down
        for k in rng.integers(int(.5 * SR), int(1.8 * SR), 26):
            b = filt(noise(.03), 'band', (800, 5000)) * env(.03, .001, .006); y[k:k + len(b)] += b * rng.uniform(.03, .12)
    return verb(y, 2.0, .6, .45, 2500)[:n]
save('explode', explosion(), drive=2.2)
save('flashbang', mix(int(2.4 * SR), (0, explosion(2.4, .12, 3000, 110, False), 1.0), (0, filt(noise(.03), 'high', 3000) * env(.03, 0, .004), 1.5)), drive=2.4)
tt = t(4.0); ring = np.sin(2 * np.pi * 3400 * tt) * (.7 + .3 * np.sin(2 * np.pi * .7 * tt)) * np.minimum(1, tt / .05) * np.exp(-tt / 1.6)
save('ring', ring + .02 * filt(noise(4.0), 'band', (3000, 4000)) * np.exp(-tt / 1.6), peak=.35, drive=1.0)

# ---------------------------------------------------------------- drones
tt = t(.35)
fm = 900 * np.exp(-tt / .08) + 180
zap = np.sin(2 * np.pi * np.cumsum(fm) / SR + 3 * np.sin(2 * np.pi * 70 * tt)) * env(.35, .002, .09)
save('drone_shot', verb(zap + filt(noise(.35), 'band', (2000, 8000)) * env(.35, 0, .02) * .5, .5, .12, .3, 5000), peak=.5)
save('drone_die', mix(int(2.0 * SR), (0, explosion(2.0, .18, 1600, 90, True), .8), (0, metal_hit(620, .12, .6), .6), (.05, metal_hit(1150, .1, .5), .5)), drive=1.8)
print('ok', len(os.listdir(OUT)))
