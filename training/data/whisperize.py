"""Turn normal speech into whispered-sounding speech (pseudo-whisper), for training data.

Why: the proof mix has 1.5 h of real whispering, all read passages with unchanged targets. Converting
spontaneous clips, which have rewrite targets, gives whispered audio paired with the rewrite.
WHISPER_DATA.md has the plan; EXPERIMENTS.md E6 has the question it serves.

What it follows. Lin, Patel and Scharenborg, "Improving whispered speech recognition performance
using pseudo-whispered based data augmentation", ASRU 2023 (arXiv 2311.05179), itself after
Cotescu et al. (Amazon, "Voice conversion for whispered speech synthesis", IEEE SPL 2020). Their
recipe: (1) cancel the glottal source by glottal inverse filtering (GFM-IAIF), (2) resynthesise
with no pitch and fully aperiodic excitation (WORLD: F0 = 0, aperiodicity = 1), (3) smooth the
spectral envelope across frequency with a 400 Hz triangular moving average, which widens formant
bandwidths and shifts the formants up, as in real whispering. 3 h of such speech (9 h with speed
perturbation) cut a Conformer's word errors on real whispering (wTIMIT) by 18% relative; adding far
more (LibriSpeech 100 h converted) helped the matched accent and hurt the other one. Their finding
on which part matters: removing the glottal information (the pitch) has the largest effect.

This is the same recipe without the WORLD dependency, numpy only, frame by frame:
  1. Short-time spectrum (32 ms Hann frames, 8 ms hop).
  2. Glottal tilt removed, IAIF's first step: the frame's first-order predictor a1 = r1 / r0 is the
     glottal pulse's low-pass tilt in voiced frames (a1 near 1) and near zero or negative in
     fricatives; the frame's power is multiplied by |1 - s * max(a1, 0) e^-jw|^2, s drawn per clip.
  3. Vocal-tract envelope: LPC of order p (drawn 16 to 22) from that power spectrum (Levinson-Durbin,
     all frames at once), scaled to the frame's energy. Pitch harmonics do not survive an LPC fit.
  4. Formants as in whispering: the envelope is smoothed across frequency with a triangular window
     (drawn 200 to 500 Hz wide; Lin et al. used 400) and its frequency axis warped up below 3 kHz by
     up to `f1_shift` (drawn 0 to 12%; whispered F1 sits higher, Cotescu et al.).
  5. Whisper's low end: below a corner drawn at 300 to 700 Hz the envelope falls linearly in dB to
     `low_cut_db` (drawn 6 to 18 dB) at 0 Hz.
  6. Excitation: white Gaussian noise, filtered frame by frame by the envelope (weighted overlap-add),
     so there is no pitch anywhere.
  7. Level: the speech level (RMS of the loudest half of 20 ms frames, as augment.py) is lowered by
     `level_drop_db` (drawn 3 to 12 dB). augment.py's quiet-level step can still move it later.
     Peaks are limited to 0.999.
Everything is drawn per clip from a seeded generator (draw_params), so the model does not learn one
filter and a rerun gives the same file. Length and sample rate are unchanged.

Speed on this Mac (Apple Silicon, one process, load average about 5): see WHISPER_DATA.md. Batch mode
uses one process per CPU.

    python3 training/data/whisperize.py IN.wav OUT.wav [--seed 7]
    python3 training/data/whisperize.py --root /content/data/mix --whisper-share 0.10 --apply [--workers N]

Batch mode reads ROOT/manifest.jsonl, picks rows of the given kinds (default rewrite) by a hash of
their id (whisper_plan), writes ROOT/wav_whisper/<id>.wav and ROOT/whisper.jsonl:
{"id", "audio", "params"}. With --apply it also swaps the new audio into those manifest rows and
marks them whispered, so augment.py and build_jsonl.py pick them up unchanged. Run it after
prepare_corpora.py and before augment.py (WHISPER_DATA.md).
"""

import argparse
import hashlib
import json
import os
import random
import sys

SR = 16000
N_FFT = 512
HOP = 128
PEAK = 0.999
ACTIVE_FRAME = 320  # 20 ms, as augment.active_rms

RANGES = {
    "tilt": (0.3, 0.7),           # share of the glottal tilt removed
    "lpc_order": (16, 22),
    "smooth_hz": (200.0, 500.0),  # triangular moving average across frequency
    "f1_shift": (0.0, 0.12),      # warp of the frequency axis below 3 kHz
    "low_corner_hz": (300.0, 700.0),
    "low_cut_db": (6.0, 18.0),
    "level_drop_db": (3.0, 12.0),
}


def item_rng(seed, item_id):
    h = hashlib.sha256(("whisper|%s|%s" % (seed, item_id)).encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def draw_params(rng):
    p = {}
    for k, (lo, hi) in RANGES.items():
        p[k] = rng.randint(lo, hi) if isinstance(lo, int) else round(rng.uniform(lo, hi), 4)
    p["noise_seed"] = rng.randrange(1 << 31)
    return p


def share_for(rows, whisper_share, kinds=("rewrite",)):
    """The share of eligible rows to convert so that whispered audio (real plus converted) is about
    `whisper_share` of all hours. Real whispering is a row with whispered true, or EARS (whose rows
    predate the flag). 0 when real whispering already covers it."""
    total = sum(r["duration"] for r in rows)
    real = sum(r["duration"] for r in rows if r.get("whispered") or r.get("corpus") == "ears")
    eligible = sum(r["duration"] for r in rows if r.get("kind") in kinds and not r.get("whispered")
                   and r.get("corpus") != "ears")
    if eligible <= 0:
        return 0.0
    return min(1.0, max(0.0, (whisper_share * total - real) / eligible))


def whisper_plan(rows, share, seed=7, kinds=("rewrite",)):
    """{id: params} for the rows to convert: about `share` of the speech rows of the given kinds,
    chosen by a hash of the id so the choice does not depend on row order. Rows already whispered
    (real whispering) are never converted."""
    out = {}
    for r in rows:
        if r.get("kind") not in kinds or r.get("whispered"):
            continue
        rng = item_rng(seed, r["id"])
        if rng.random() < share:
            out[r["id"]] = draw_params(rng)
    return out


# --- signal (numpy) ---------------------------------------------------------------------------

def _stft(x, win):
    import numpy as np
    pad = N_FFT // 2
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + N_FFT)])
    count = 1 + (len(x) + pad) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]
    return np.fft.rfft(xp[idx] * win, axis=1)


def _istft(spec, win, length):
    import numpy as np
    frames = np.fft.irfft(spec, N_FFT, axis=1) * win
    total = HOP * (frames.shape[0] - 1) + N_FFT
    y = np.zeros(total)
    norm = np.zeros(total)
    w2 = win ** 2
    for i in range(frames.shape[0]):
        s = i * HOP
        y[s:s + N_FFT] += frames[i]
        norm[s:s + N_FFT] += w2
    pad = N_FFT // 2
    return y[pad:pad + length] / np.maximum(norm[pad:pad + length], 1e-8)


def _levinson(r, order):
    """LPC polynomials a (frames x order+1, a[:,0] = 1) and prediction error, for every frame."""
    import numpy as np
    f = r.shape[0]
    a = np.zeros((f, order + 1))
    a[:, 0] = 1.0
    err = r[:, 0].copy()
    for i in range(1, order + 1):
        acc = r[:, i] + np.sum(a[:, 1:i] * r[:, i - 1:0:-1], axis=1) if i > 1 else r[:, 1].copy()
        k = -acc / np.maximum(err, 1e-30)
        k = np.clip(k, -0.9999, 0.9999)
        prev = a[:, 1:i].copy()
        a[:, 1:i] = prev + k[:, None] * prev[:, ::-1]
        a[:, i] = k
        err = err * (1.0 - k ** 2)
    return a, err


def active_rms(x):
    import numpy as np
    n = len(x) // ACTIVE_FRAME
    if n < 2:
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    e = np.mean(x[: n * ACTIVE_FRAME].reshape(n, ACTIVE_FRAME) ** 2, axis=1)
    e.sort()
    return float(np.sqrt(np.mean(e[n // 2:])))


def whisperize(x, params, sr=SR):
    """Whispered version of mono float speech x (any level). Returns float32, same length."""
    import numpy as np
    if sr != SR:
        raise ValueError("whisperize expects %d Hz audio, got %d" % (SR, sr))
    x = np.asarray(x, dtype=np.float64)
    length = len(x)
    if length == 0 or float(np.max(np.abs(x))) == 0.0:
        return np.zeros(length, dtype=np.float32)
    x = x - np.mean(x)
    win = np.hanning(N_FFT + 1)[:-1]
    X = _stft(x, win)
    P = np.abs(X) ** 2                                       # frames x bins
    bins = P.shape[1]
    freqs = np.arange(bins) * (SR / float(N_FFT))
    w = np.pi * freqs / (SR / 2.0)

    # 2. glottal tilt, IAIF step 1 (first-order predictor per frame)
    r = np.fft.irfft(P, N_FFT, axis=1)
    a1 = np.clip(r[:, 1] / np.maximum(r[:, 0], 1e-30), 0.0, 0.98) * params["tilt"]
    inv = np.abs(1.0 - a1[:, None] * np.exp(-1j * w)[None, :]) ** 2
    Pg = P * inv

    # 3. LPC envelope scaled to the frame's energy
    order = int(params["lpc_order"])
    r = np.fft.irfft(Pg, N_FFT, axis=1)[:, :order + 1]
    r[:, 0] *= 1.0 + 1e-6                                    # white-noise correction
    lag = np.exp(-0.5 * (2 * np.pi * 60.0 * np.arange(order + 1) / SR) ** 2)  # 60 Hz lag window
    a, _ = _levinson(r * lag[None, :], order)
    A = np.abs(np.fft.rfft(a, N_FFT, axis=1)) ** 2
    env = 1.0 / np.maximum(A, 1e-12)
    env *= (Pg.sum(axis=1) / np.maximum(env.sum(axis=1), 1e-30))[:, None]

    # 4. formants: triangular smoothing across frequency, then warp up below 3 kHz
    half = max(1, int(round(params["smooth_hz"] / 2.0 / (SR / float(N_FFT)))))
    tri = np.concatenate([np.arange(1, half + 1), np.arange(half - 1, 0, -1)]).astype(np.float64)
    tri /= tri.sum()
    padded = np.concatenate([env[:, half - 1:0:-1] if half > 1 else env[:, :0], env,
                             env[:, -2:-half - 1:-1] if half > 1 else env[:, :0]], axis=1)
    env = _conv_rows(padded, tri)
    s = 1.0 + params["f1_shift"] * np.clip(1.0 - freqs / 3000.0, 0.0, 1.0)
    src = freqs / s                                          # output at f reads the envelope at f/s
    pos = src / (SR / float(N_FFT))
    i0 = np.floor(pos).astype(int)
    frac = pos - i0
    i1 = np.minimum(i0 + 1, bins - 1)
    env = env[:, i0] * (1.0 - frac) + env[:, i1] * frac

    # 5. whisper's weak low end
    corner = params["low_corner_hz"]
    cut_db = -params["low_cut_db"] * np.clip(1.0 - freqs / corner, 0.0, 1.0)
    env = env * (10.0 ** (cut_db / 10.0))[None, :]

    # 6. noise excitation, filtered by the envelope frame by frame
    rng = np.random.default_rng(int(params["noise_seed"]))
    noise = rng.standard_normal(length)
    N = _stft(noise, win)
    N = N[: env.shape[0]]
    # white noise through this window has E|N|^2 = sum(win^2) per bin; match the frame power to env
    Y = N * np.sqrt(env / np.sum(win ** 2))
    y = _istft(Y, win, length)

    # 7. level and peaks
    target = active_rms(x) * 10.0 ** (-params["level_drop_db"] / 20.0)
    cur = active_rms(y)
    if cur > 0:
        y = y * (target / cur)
    peak = float(np.max(np.abs(y)))
    if peak > PEAK:
        y = y * (PEAK / peak)
    return y.astype(np.float32)


def _conv_rows(m, kernel):
    """Valid convolution of every row with a short kernel, vectorised over rows."""
    import numpy as np
    k = len(kernel)
    out = np.zeros((m.shape[0], m.shape[1] - k + 1))
    for j in range(k):
        out += kernel[k - 1 - j] * m[:, j:j + out.shape[1]]
    return out


# --- files ------------------------------------------------------------------------------------

def read_wav16(path):
    """float64 mono samples and sample rate (uses eval/voicing.read_wav: standard library)."""
    here = os.path.dirname(os.path.abspath(__file__))
    ev = os.path.join(os.path.dirname(os.path.dirname(here)), "eval")
    if ev not in sys.path:
        sys.path.insert(0, ev)
    import voicing
    return voicing.read_wav(path)


def write_wav16(path, y, sr=SR):
    import wave
    import numpy as np
    pcm = np.clip(np.round(np.asarray(y) * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def _convert_one(job):
    rid, src, dst, params = job
    x, sr = read_wav16(src)
    y = whisperize(x, params, sr)
    write_wav16(dst, y, sr)
    return rid, dst


def main(argv=None):
    ap = argparse.ArgumentParser(description="convert normal speech to pseudo-whisper")
    ap.add_argument("inp", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--root", help="batch mode: ROOT/manifest.jsonl")
    ap.add_argument("--share", type=float, default=None, help="share of eligible rows to convert")
    ap.add_argument("--whisper-share", type=float, default=None,
                    help="instead of --share: whispered hours (real plus converted) as a share of all hours")
    ap.add_argument("--kinds", default="rewrite", help="comma-separated row kinds to convert")
    ap.add_argument("--apply", action="store_true",
                    help="also rewrite ROOT/manifest.jsonl: converted rows get the new audio, "
                         "whispered true and whisper_source converted (original kept as "
                         "manifest.prewhisper.jsonl)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    if a.root is None:
        if not (a.inp and a.out):
            ap.error("give IN.wav OUT.wav, or --root")
        rng = item_rng(a.seed, os.path.basename(a.inp))
        params = draw_params(rng)
        _convert_one(("one", a.inp, a.out, params))
        print(json.dumps(params))
        return
    with open(os.path.join(a.root, "manifest.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    kinds = tuple(a.kinds.split(","))
    if (a.share is None) == (a.whisper_share is None):
        ap.error("give one of --share and --whisper-share")
    share = a.share if a.share is not None else share_for(rows, a.whisper_share, kinds)
    plan = whisper_plan(rows, share, a.seed, kinds)
    out_dir = os.path.join(a.root, "wav_whisper")
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(r["id"], r["audio"], os.path.join(out_dir, r["id"] + ".wav"), plan[r["id"]])
            for r in rows if r["id"] in plan]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.Pool(a.workers) as pool:
            done = dict(pool.imap_unordered(_convert_one, jobs, chunksize=16))
    else:
        done = dict(_convert_one(j) for j in jobs)
    with open(os.path.join(a.root, "whisper.jsonl"), "w", encoding="utf-8") as f:
        for rid, _, dst, params in jobs:
            f.write(json.dumps({"id": rid, "audio": done[rid], "params": params}) + "\n")
    if a.apply:
        mpath = os.path.join(a.root, "manifest.jsonl")
        backup = os.path.join(a.root, "manifest.prewhisper.jsonl")
        if not os.path.exists(backup):
            os.replace(mpath, backup)
        with open(mpath, "w", encoding="utf-8") as f:
            for r in rows:
                r.setdefault("whispered", False)
                if r["id"] in done:
                    r.update({"audio": done[r["id"]], "whispered": True, "whisper_source": "converted"})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["duration"] for r in rows if r["id"] in plan) / 3600.0
    print(json.dumps({"share": round(share, 4), "converted": len(jobs), "hours": round(hours, 3),
                      "of_rows": len(rows)}))


if __name__ == "__main__":
    main()
