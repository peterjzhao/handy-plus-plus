"""Generated test signals for the whisper tagger and the whisper converter (numpy only).

A voiced vowel is a glottal-like pulse train (impulses at F0, low-passed twice and differentiated:
about -6 dB per octave, as glottal flow plus lip radiation) through four formant resonators. A
whispered vowel is white noise through the same resonators. Levels are RMS in dBFS.
"""

import numpy as np

SR = 16000
FORMANTS = ((700, 90), (1220, 110), (2600, 160), (3500, 200))


def resonate(x, formants=FORMANTS, sr=SR):
    y = np.asarray(x, dtype=np.float64)
    for f, bw in formants:
        r = np.exp(-np.pi * bw / sr)
        a1, a2 = -2.0 * r * np.cos(2 * np.pi * f / sr), r * r
        out = np.zeros_like(y)
        y1 = y2 = 0.0
        for i in range(len(y)):
            o = y[i] - a1 * y1 - a2 * y2
            out[i] = o
            y2, y1 = y1, o
        y = out
    return y


def glottal(pulses):
    y = np.asarray(pulses, dtype=np.float64)
    for _ in range(2):
        o = np.zeros_like(y)
        s = 0.0
        for i in range(len(y)):
            s = 0.97 * s + y[i]
            o[i] = s
        y = o
    return np.diff(y, prepend=0.0)


def pulse_train(seconds, f0_start, f0_end=None, sr=SR):
    """Impulses whose rate glides linearly from f0_start to f0_end."""
    n = int(seconds * sr)
    f0 = np.linspace(f0_start, f0_end or f0_start, n)
    phase = np.cumsum(f0 / sr)
    x = np.zeros(n)
    x[1:][np.diff(np.floor(phase)) > 0] = 1.0
    return x


def at_level(x, dbfs):
    return x * (10.0 ** (dbfs / 20.0)) / np.sqrt(np.mean(x ** 2))


def voiced_vowel(seconds=2.0, f0=120.0, f0_end=None, dbfs=-20.0):
    return at_level(resonate(glottal(pulse_train(seconds, f0, f0_end))), dbfs)


def whispered_vowel(seconds=2.0, dbfs=-30.0, seed=3):
    rng = np.random.default_rng(seed)
    return at_level(resonate(rng.standard_normal(int(seconds * SR))), dbfs)


def with_pauses(x, pause_s=0.5):
    z = np.zeros(int(pause_s * SR))
    return np.concatenate([z, x, z])


def room_noise(n, dbfs, hum_dbfs=None, seed=9):
    """Brown-ish room tone (high-passed), plus 60 Hz mains hum with harmonics if hum_dbfs is set."""
    rng = np.random.default_rng(seed)
    b = np.cumsum(rng.standard_normal(n))
    b = b - np.convolve(b, np.ones(400) / 400.0, mode="same")
    out = at_level(b, dbfs)
    if hum_dbfs is not None:
        t = np.arange(n) / float(SR)
        h = sum(np.sin(2 * np.pi * 60 * k * t) / k for k in (1, 2, 3, 5))
        out = out + at_level(h, hum_dbfs)
    return out


def ltas_db(x, edges=(1000, 1500, 2000, 3000, 4000), sr=SR):
    """Long-term average spectrum in bands, in dB relative to the total of those bands."""
    n = 1024
    count = 1 + (len(x) - n) // 512
    idx = np.arange(n)[None, :] + 512 * np.arange(count)[:, None]
    p = (np.abs(np.fft.rfft(x[idx] * np.hanning(n), axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    b = np.array([p[(f >= lo) & (f < hi)].mean() for lo, hi in zip(edges, edges[1:])])
    return 10.0 * np.log10(b / b.sum())
