"""Noise and level augmentation for the proof mix (runs on the VM, numpy and soundfile).

What it does, per speech clip, decided by a seeded plan so a rerun gives the same files:
- noise on --noise-share (30%) of clips: a random stretch of a MUSAN noise file mixed at a
  signal-to-noise ratio drawn uniformly from 0 to 20 dB, measured against the speech's active level
  (RMS of its loudest half of 20 ms frames, so pauses do not count);
- level on --quiet-share (40%) of clips: the whole clip, noise included, scaled so its RMS lands
  uniformly between -48 and -32 dBFS. The owner's real dictations sit at about -36 to -42 dBFS; corpus
  audio is mostly -20 to -30. The rest keep their level. Peaks are limited to 0.999;
- no-speech clips are left alone (prepare_corpora.py already set their levels).

Noise source: MUSAN `noise/` (openslr.org/17; 929 files, about 6 h; CC BY 4.0 per OpenSLR, files
from Freesound public domain and Sound Bible CC), fetched once by prepare_corpora.fetch_musan into
ROOT/musan_noise. A clip in the dev slice only gets noise files hashed to dev, and train only
train files (the same file split that the no-speech clips use). Alternatives if more variety is
wanted: FSD50K clips filtered to CC0 and CC BY by its clip-info JSON. Not WHAM! or ESC-50
(non-commercial).

    python3 training/data/augment.py --root /content/data/mix [--seed 5]

Reads ROOT/manifest.jsonl, writes ROOT/wav_aug/<id>.wav for changed clips and ROOT/aug.jsonl:
{"id", "audio" (the file to train on), "noise", "snr_db", "level_dbfs", "gain_db", "changed"}.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SNR_RANGE = (0.0, 20.0)
QUIET_RANGE = (-48.0, -32.0)
FRAME = 320  # 20 ms at 16 kHz
PEAK = 0.999


def db(x):
    return 20.0 * math.log10(max(x, 1e-12))


def undb(d):
    return 10.0 ** (d / 20.0)


def item_rng(seed, item_id):
    h = hashlib.sha256(("aug|%s|%s" % (seed, item_id)).encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def plan(rows, noise_by_split, seed=5, noise_share=0.30, quiet_share=0.40):
    """{id: decision} for every row. noise_by_split: {"train": [files], "dev": [files]}."""
    out = {}
    for r in rows:
        rng = item_rng(seed, r["id"])
        d = {"id": r["id"], "noise": None, "snr_db": None, "noise_pos": None, "level_dbfs": None}
        if r["kind"] != "nospeech":
            u_noise, u_quiet = rng.random(), rng.random()
            files = noise_by_split.get(r["split"]) or []
            if u_noise < noise_share and files:
                d["noise"] = files[rng.randrange(len(files))]
                d["snr_db"] = round(rng.uniform(*SNR_RANGE), 2)
                d["noise_pos"] = rng.random()
            if u_quiet < quiet_share:
                d["level_dbfs"] = round(rng.uniform(*QUIET_RANGE), 2)
        out[r["id"]] = d
    return out


def plan_summary(decisions):
    ds = list(decisions.values())
    n = len(ds)
    noisy = [d for d in ds if d["noise"]]
    quiet = [d for d in ds if d["level_dbfs"] is not None]
    return {"clips": n, "noise_share": round(len(noisy) / float(n), 4) if n else 0,
            "quiet_share": round(len(quiet) / float(n), 4) if n else 0,
            "snr_min": min((d["snr_db"] for d in noisy), default=None),
            "snr_max": max((d["snr_db"] for d in noisy), default=None)}


# --- signal (numpy) ---------------------------------------------------------------------

def active_rms(x):
    """RMS of the loudest half of 20 ms frames (speech level without the pauses)."""
    import numpy as np
    n = len(x) // FRAME
    if n < 2:
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    e = np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1)
    e.sort()
    return float(np.sqrt(np.mean(e[n // 2:])))


def noise_stretch(noise, length, pos):
    import numpy as np
    if len(noise) == 0:
        return np.zeros(length, dtype=np.float32)
    if len(noise) < length:
        noise = np.tile(noise, length // len(noise) + 1)
    start = int(pos * (len(noise) - length))
    return noise[start:start + length]


def apply(x, d, noise=None):
    """The augmented clip and the gain in dB that the level step applied."""
    import numpy as np
    y = x.astype(np.float32)
    if d.get("noise") and noise is not None:
        n = noise_stretch(noise.astype(np.float32), len(y), d["noise_pos"])
        s_rms = active_rms(y)
        n_rms = float(np.sqrt(np.mean(n ** 2))) or 1e-9
        y = y + n * (s_rms / undb(d["snr_db"]) / n_rms)
    gain = 0.0
    if d.get("level_dbfs") is not None:
        rms = float(np.sqrt(np.mean(y ** 2))) or 1e-9
        gain = d["level_dbfs"] - db(rms)
        y = y * undb(gain)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > PEAK:
        y = y * (PEAK / peak)
        gain += db(PEAK / peak)
    return y.astype(np.float32), gain


def main(argv=None):
    import soundfile as sf
    import prepare_corpora as pc
    ap = argparse.ArgumentParser(description="noise and level augmentation")
    ap.add_argument("--root", default="/content/data/mix")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--noise-share", type=float, default=0.30)
    ap.add_argument("--quiet-share", type=float, default=0.40)
    ap.add_argument("--dev-share", type=float, default=0.05, help="must match prepare_corpora")
    a = ap.parse_args(argv)
    with open(os.path.join(a.root, "manifest.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    noise_dir = pc.fetch_musan(a.root)
    noise_by_split = {s: pc.noise_files(noise_dir, s, a.dev_share) for s in ("train", "dev")}
    decisions = plan(rows, noise_by_split, a.seed, a.noise_share, a.quiet_share)
    out_dir = os.path.join(a.root, "wav_aug")
    os.makedirs(out_dir, exist_ok=True)
    cache = {}
    with open(os.path.join(a.root, "aug.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            d = decisions[r["id"]]
            line = {"id": r["id"], "audio": r["audio"], "noise": d["noise"] and os.path.basename(d["noise"]),
                    "snr_db": d["snr_db"], "level_dbfs": d["level_dbfs"], "gain_db": 0.0, "changed": False}
            if d["noise"] or d["level_dbfs"] is not None:
                x, sr = sf.read(r["audio"], dtype="float32")
                assert sr == pc.SR, r["audio"]
                noise = None
                if d["noise"]:
                    if d["noise"] not in cache:
                        if len(cache) > 64:
                            cache.clear()
                        cache[d["noise"]] = pc.decode(d["noise"])
                    noise = cache[d["noise"]]
                y, gain = apply(x, d, noise)
                path = os.path.join(out_dir, r["id"] + ".wav")
                sf.write(path, y, pc.SR, subtype="PCM_16")
                line.update({"audio": path, "gain_db": round(gain, 2), "changed": True})
            f.write(json.dumps(line) + "\n")
    print(json.dumps(plan_summary(decisions)))


if __name__ == "__main__":
    main()
