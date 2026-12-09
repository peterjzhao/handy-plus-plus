"""Whisper tagger: how much of a recording's speech is voiced, and is it whispered?

Whispering has no vocal-fold vibration, so its speech frames carry no pitch. This measures, per
recording, the share of speech frames that have a pitch, and calls the recording whispered when that
share is under WHISPER_THRESHOLD. Used to score whispered dictations separately (EXPERIMENTS.md, E6).
Python 3 standard library plus numpy; runs on this Mac.

    python3 eval/voicing.py FILE.wav [FILE.wav ...]          # one JSON line per file
    python3 eval/voicing.py --testset TESTSET [--out tags.jsonl]   # every manifest row's wav

Method (all thresholds are module constants):
- Frames of 40 ms every 10 ms. The signal is high-passed at 70 Hz first (in each frame's spectrum),
  so mains hum and rumble neither count as speech nor as pitch.
- Speech frames: frame level at least SPEECH_OVER_FLOOR_DB above the recording's floor (the 10th
  percentile of frame levels), within SPEECH_BELOW_PEAK_DB of its loud frames (95th percentile),
  and above ABS_FLOOR_DBFS. All relative, so a recording at -42 dBFS is treated like one at -20.
- Voiced frames: the normalised autocorrelation, corrected for the window (Boersma 1993, the method
  in Praat), has a peak of at least VOICED_CORR at a lag between 1/400 s and 1/60 s. A frame only
  counts when it sits in a run of at least MIN_VOICED_RUN such frames (30 ms) whose period moves by
  less than 15% from one frame to the next: noise shaped by sharp formants makes chance peaks of
  0.4 to 0.7, but at lags that jump about, while a voice's period glides. Normalised autocorrelation
  does not depend on level.
- voiced_fraction = voiced speech frames / speech frames. whispered = voiced_fraction <
  WHISPER_THRESHOLD, or None when there are fewer than MIN_SPEECH_FRAMES speech frames (under about
  0.3 s of speech: an empty press or a clip too short to call).

Threshold, WHISPER_THRESHOLD = 0.2. Measured (2026-12-08): six macOS voices reading a sentence
gave 0.87 to 0.95, and 0.83 to 0.97 when set to -42 dBFS under room tone and 60 Hz hum at -65 to
-52 dBFS; the same clips through training/data/whisperize.py gave 0.00 to 0.01, the macOS
"Whisper" voice 0.00, the generated voiced vowel 1.0 and noise through its resonators 0.00. Normal
speech sits far above the line because unvoiced consonants are short; whispering far below it.
Not checked on real whispered recordings (WHISPER_DATA.md, "What is not verified"). A soft,
half-voiced voice falls between the two and is called whispered only below 0.2.
"""

import argparse
import json
import math
import os
import struct
import sys

FRAME_S = 0.040
HOP_S = 0.010
HIGHPASS_HZ = 70.0
F0_MIN = 60.0
F0_MAX = 400.0
SPEECH_OVER_FLOOR_DB = 9.0
SPEECH_BELOW_PEAK_DB = 35.0
ABS_FLOOR_DBFS = -80.0
VOICED_CORR = 0.6
MAX_PERIOD_JUMP = 0.15
OCTAVE_MARGIN = 0.9
MIN_VOICED_RUN = 3
MIN_SPEECH_FRAMES = 30
WHISPER_THRESHOLD = 0.2


def read_wav(path):
    """(samples as float64 numpy array in -1..1, mono; sample rate). PCM 8/16/24/32 bit or float32/64,
    any channel count (channels are averaged). Standard library parser: `wave` cannot read float."""
    import numpy as np
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("%s: not a RIFF WAVE file" % path)
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:  # WAVE_FORMAT_EXTENSIBLE: real tag in the GUID
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError("%s: no fmt or data chunk" % path)
    tag, ch, sr, bits = fmt
    if tag == 3:
        x = np.frombuffer(raw[:len(raw) // (bits // 8) * (bits // 8)], dtype="<f4" if bits == 32 else "<f8")
        x = x.astype(np.float64)
    elif tag == 1:
        if bits == 8:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif bits == 16:
            x = np.frombuffer(raw[:len(raw) // 2 * 2], dtype="<i2").astype(np.float64) / 32768.0
        elif bits == 24:
            b = np.frombuffer(raw[:len(raw) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            x = v.astype(np.float64) / float(1 << 23)
        elif bits == 32:
            x = np.frombuffer(raw[:len(raw) // 4 * 4], dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError("%s: %d-bit PCM not supported" % (path, bits))
    else:
        raise ValueError("%s: WAVE format tag %d not supported" % (path, tag))
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    return x, sr


def _frames(x, n, hop):
    import numpy as np
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x))])
    count = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    return x[idx]


def analyse(x, sr):
    """Per-recording voicing: dict with speech_frames, voiced_frames, voiced_fraction (None without
    enough speech), whispered (True, False or None), active_dbfs (level of the speech frames)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    n = int(round(FRAME_S * sr))
    hop = int(round(HOP_S * sr))
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    out = {"speech_frames": 0, "voiced_frames": 0, "voiced_fraction": None, "whispered": None,
           "active_dbfs": None, "threshold": WHISPER_THRESHOLD}
    if len(x) < n:
        return out
    x = x - np.mean(x)
    w = np.hanning(n + 2)[1:-1]
    fr = _frames(x, n, hop) * w
    spec = np.fft.rfft(fr, nfft, axis=1)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    spec[:, freqs < HIGHPASS_HZ] = 0.0
    power = np.abs(spec) ** 2
    # frame level in dBFS of the high-passed, windowed frame (window power normalised away)
    energy = power.sum(axis=1) / nfft / np.sum(w ** 2)
    level = 10.0 * np.log10(np.maximum(energy, 1e-20))
    floor = np.percentile(level, 10)
    peak = np.percentile(level, 95)
    speech = (level >= floor + SPEECH_OVER_FLOOR_DB) & (level >= peak - SPEECH_BELOW_PEAK_DB) & \
             (level >= ABS_FLOOR_DBFS)
    # a recording that is all speech has its floor inside the speech: then nothing is 9 dB over it,
    # so fall back to everything within SPEECH_BELOW_PEAK_DB of the peak and above the absolute floor
    if peak - floor < SPEECH_OVER_FLOOR_DB:
        speech = (level >= peak - SPEECH_BELOW_PEAK_DB) & (level >= ABS_FLOOR_DBFS)
    ac = np.fft.irfft(power, nfft, axis=1)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2, nfft)[:n]
    lo, hi = int(sr / F0_MAX), min(int(sr / F0_MIN), n - 1)
    r0 = np.maximum(ac[:, :1], 1e-30)
    norm = (ac[:, lo:hi + 1] / r0) / (wac[lo:hi + 1] / wac[0])[None, :]
    # only peaks of the lag curve count (a local maximum), so the slope from lag 0 does not
    inner = norm[:, 1:-1]
    is_peak = (inner >= norm[:, :-2]) & (inner >= norm[:, 2:])
    cand = np.where(is_peak, inner, -1.0)
    best = cand.max(axis=1)
    # the period is the shortest lag whose peak is within 10% of the best one: a periodic signal
    # peaks as high at two periods as at one, and picking the longer one would break the runs below
    near = cand >= (OCTAVE_MARGIN * best)[:, None]
    lag = (near.argmax(axis=1) + lo + 1).astype(np.float64)
    voiced = (best >= VOICED_CORR) & speech
    # keep runs of at least MIN_VOICED_RUN frames whose period changes by under MAX_PERIOD_JUMP
    # from frame to frame: a voice glides, the chance peaks of shaped noise jump about
    keep = np.zeros_like(voiced)
    i = 0
    m = len(voiced)
    while i < m:
        if voiced[i]:
            j = i + 1
            while j < m and voiced[j] and abs(math.log(lag[j] / lag[j - 1])) < MAX_PERIOD_JUMP:
                j += 1
            if j - i >= MIN_VOICED_RUN:
                keep[i:j] = True
            i = j
        else:
            i += 1
    ns, nv = int(speech.sum()), int(keep.sum())
    out.update({"speech_frames": ns, "voiced_frames": nv})
    if ns:
        out["active_dbfs"] = round(float(10.0 * np.log10(np.mean(energy[speech]))), 2)
    if ns >= MIN_SPEECH_FRAMES:
        frac = nv / float(ns)
        out["voiced_fraction"] = round(frac, 4)
        out["whispered"] = bool(frac < WHISPER_THRESHOLD)
    return out


def tag_file(path):
    x, sr = read_wav(path)
    r = analyse(x, sr)
    r["file"] = path
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description="tag recordings as whispered from their voicing")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--testset", help="a test set folder: tags every manifest row's wav, by id")
    ap.add_argument("--out", help="write JSON lines here instead of stdout")
    a = ap.parse_args(argv)
    lines = []
    if a.testset:
        with open(os.path.join(a.testset, "manifest.jsonl"), encoding="utf-8") as f:
            for row in (json.loads(x) for x in f if x.strip()):
                wav = row.get("wav") or os.path.join("wav", row["id"] + ".wav")
                path = wav if os.path.isabs(wav) else os.path.join(a.testset, wav)
                r = tag_file(path) if os.path.exists(path) else {"error": "missing wav"}
                r["id"] = row["id"]
                lines.append(r)
    for p in a.files:
        lines.append(tag_file(p))
    text = "".join(json.dumps(r) + "\n" for r in lines)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
