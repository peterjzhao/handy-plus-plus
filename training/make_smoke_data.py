"""Build the smoke-test JSONL on the Colab VM (never on the Mac).

Downloads LibriSpeech dev-clean (public, openslr), picks a seeded random
subset of about --hours of audio, writes 16 kHz mono WAVs and a JSONL in the
format qwen3_asr_sft.py wants:

  {"audio": "/content/data/wav/x.wav",
   "text": "language English<asr_text>Transcript.",
   "prompt": "<about 40 space-joined names and identifiers>"}

The prompt mirrors what the app puts in the system message at run time
(on-screen terms joined with single spaces, nothing else), so token counts
are realistic. It is random per sample and unrelated to the audio: this data
is for speed measurement only.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import tarfile
from pathlib import Path

import soundfile as sf

MIRRORS = [
    "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "https://us.openslr.org/resources/12/dev-clean.tar.gz",
    "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
]

# Plausible on-screen terms: people, products, code identifiers, paths.
VOCAB = """
Priya Raghunathan Okonkwo Nguyen Siobhan Bartholomew Yusuf Haddad Ingrid Kowalczyk
Matteo Esposito Aoife Brennan Tobias Lindqvist Chidi Anozie Mei-Ling Tsai Rafael
Quiroga Svetlana Ivanova Dmitri Oyelaran Keanu Kalani Beatriz Figueiredo Henrik
Marguerite Thibodeaux Jun-seo Park Anneliese Vogt Oluwaseun Adeyemi Florian Gruber
Kubernetes PostgreSQL Supabase Vercel Tauri Zustand Prisma Terraform Grafana Kafka
Redis Elasticsearch Figma Linear Notion Jira Confluence Datadog Sentry PagerDuty
useEffect useState handleSubmit onClickOutside fetchUserProfile parseISODate
getServerSideProps NoticeCode::PasteFailed TranscriptionManager AudioRecorder
send_transcription_input tray_enabled starts_hidden noticeStore settingsStore
src/lib/notices.ts src-tauri/src/lib.rs package.json tsconfig.json Cargo.toml
README.md CHANGELOG.md docker-compose.yml .env.local vite.config.ts
kubectl rustup cargo clippy pnpm bunx npx pytest ruff mypy uvicorn gunicorn
OAuth2 JWT gRPC WebSocket GraphQL REST HTTP/2 TLS SSO SAML OIDC CORS
Qwen3-ASR Whisper Parakeet SenseVoice Moonshine GGUF GGML CoreML Metal Vulkan
Q3-roadmap OKR-2027 INC-4821 PR-1193 JIRA-8812 SEV-2 v2.14.3 rc1 hotfix/payments
Mapbox Stripe Twilio SendGrid Auth0 Okta Cloudflare Netlify Heroku DigitalOcean
Anthropic OpenAI Mistral Llama Gemini HuggingFace PyTorch TensorFlow JAX ONNX
Fernandez-Ortiz McAllister O'Sullivan DeLaCruz VanderMeer St-Pierre
""".split()


def download(dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 300_000_000:
        return
    for url in MIRRORS:
        r = subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(dst), url])
        if r.returncode == 0:
            return
    raise SystemExit("could not download dev-clean from any mirror")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/data")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--holdout", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    tgz = root / "dev-clean.tar.gz"
    download(tgz)
    ls_dir = root / "LibriSpeech" / "dev-clean"
    if not ls_dir.exists():
        with tarfile.open(tgz) as tf:
            tf.extractall(root, filter="data")

    utts = []
    for trans in sorted(ls_dir.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            utts.append((uid, trans.parent / f"{uid}.flac", text))

    rng = random.Random(args.seed)
    rng.shuffle(utts)
    holdout, pool = utts[: args.holdout], utts[args.holdout :]

    wav_dir = root / "wav"
    wav_dir.mkdir(exist_ok=True)

    def to_record(uid, flac, text):
        audio, sr = sf.read(flac)
        assert sr == 16000, (flac, sr)
        wav = wav_dir / f"{uid}.wav"
        sf.write(wav, audio, sr, subtype="PCM_16")
        sentence = text.lower().capitalize() + "."
        k = rng.randint(36, 44)
        prompt = " ".join(rng.sample(VOCAB, k))
        return {
            "audio": str(wav),
            "text": f"language English<asr_text>{sentence}",
            "prompt": prompt,
        }, len(audio) / sr

    train, durs, total = [], [], 0.0
    for uid, flac, text in pool:
        if total >= args.hours * 3600:
            break
        rec, d = to_record(uid, flac, text)
        train.append(rec)
        durs.append(d)
        total += d
    held = [to_record(*u)[0] for u in holdout]

    with open(root / "train.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open(root / "holdout.jsonl", "w") as f:
        for r in held:
            f.write(json.dumps(r) + "\n")

    stats = {
        "clips": len(train),
        "hours": round(total / 3600, 3),
        "mean_s": round(statistics.mean(durs), 2),
        "median_s": round(statistics.median(durs), 2),
        "max_s": round(max(durs), 2),
        "min_s": round(min(durs), 2),
        "prompt_words_mean": round(
            statistics.mean(len(r["prompt"].split()) for r in train), 1
        ),
        "holdout_clips": len(held),
    }
    (root / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
