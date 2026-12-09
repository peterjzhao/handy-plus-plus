//! Offline speech-detector bake-off: scores labelled clips with each detector
//! and writes per-file numbers and a per-label summary as JSON.
//!
//!     cargo run --example vad_bakeoff -- --manifest <csv> --out <json> [options]
//!
//! The manifest is CSV with the header `path,label,reference`. `label` is one
//! of `whisper`, `quiet`, `normal` (speech) or `empty`, `noise` (no speech);
//! `reference` (the spoken text) may be blank and is carried through as is.
//! Relative paths are read from the manifest's folder. Every WAV must be 16 kHz
//! mono 16-bit PCM (`scripts/to-16k-mono.sh` converts).
//!
//! Options:
//!   --gain-db N         scale every speech file by N dB before mixing
//!   --mix-noise WAV     lay this noise under every speech file ...
//!   --snr-db N          ... at N dB signal-to-noise (speech measured on its
//!                       active part, noise on the part under the speech)
//!   --noise-offset-ms N start the (looped) noise this far in; default 0
//!   --pad-ms N          add N ms of the noise (or silence) before and after
//!                       every speech file
//!   --streaming         use the streaming hangover (1650 ms) instead of the
//!                       offline one (450 ms), for smoothing and the gate
//!   --silero-model P    Silero GGUF; default resources/models/silero-vad-v6.2-F32.gguf
//!   --ten-model P       TEN VAD ONNX model; TEN is skipped without it
//!   --sava-model P      SAVA GGUF; default: looked for in ~/.cache/huggingface/hub
//!
//! Detectors: Silero v6 (threshold 0.3) and Earshot (0.5) through the app's
//! wrappers, TEN VAD (0.5) through `ten-vad-rs`, SAVA if its model is on disk,
//! and the app's current speech gate (Silero OR energy) via `gate_recording`.
//! There is no frame-level truth: the numbers say what each detector scored,
//! not whether it was right.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use handy_app_lib::audio_toolkit::audio::{gate_recording, GateReport, GateVerdict};
use handy_app_lib::audio_toolkit::vad::{
    frames_for_duration_ms, SmoothedVad, VadFrame, VAD_OFFLINE_HANGOVER_MS, VAD_ONSET_MS,
    VAD_PREFILL_MS, VAD_STREAMING_HANGOVER_MS,
};
use handy_app_lib::audio_toolkit::{
    read_wav_samples, CaptureVad, EarshotVad, SileroVad, SpeechScorer, VadPolicy,
    VoiceActivityDetector,
};
use serde::Serialize;

const SAMPLE_RATE: usize = 16_000;
/// The app's thresholds (`managers/audio.rs`, private there).
const SILERO_THRESHOLD: f32 = 0.3;
const EARSHOT_THRESHOLD: f32 = 0.5;
/// TEN VAD's documented default.
const TEN_THRESHOLD: f32 = 0.5;
const TEN_HOP: usize = 256;
const SAVA_THRESHOLD: f32 = 0.5;

/// Level frames for measuring SNR: 20 ms.
const LEVEL_FRAME: usize = 320;
/// A level frame is part of the speech's active part when it is no more than
/// this far below the 95th-percentile frame level: silence between words and
/// before and after is left out, and one click cannot set the reference.
const ACTIVE_BELOW_P95_DB: f64 = 20.0;

// ---------------------------------------------------------------- manifest

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Label {
    Whisper,
    Quiet,
    Normal,
    Empty,
    Noise,
}

impl Label {
    const ALL: [Label; 5] = [
        Label::Whisper,
        Label::Quiet,
        Label::Normal,
        Label::Empty,
        Label::Noise,
    ];

    fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim() {
            "whisper" => Label::Whisper,
            "quiet" => Label::Quiet,
            "normal" => Label::Normal,
            "empty" => Label::Empty,
            "noise" => Label::Noise,
            other => {
                bail!("unknown label {other:?}: use whisper, quiet, normal, empty or noise")
            }
        })
    }

    fn is_speech(self) -> bool {
        matches!(self, Label::Whisper | Label::Quiet | Label::Normal)
    }

    fn name(self) -> &'static str {
        match self {
            Label::Whisper => "whisper",
            Label::Quiet => "quiet",
            Label::Normal => "normal",
            Label::Empty => "empty",
            Label::Noise => "noise",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Entry {
    path: String,
    label: Label,
    reference: String,
}

/// One CSV line into fields: commas split, double quotes group, `""` inside
/// quotes is a quote.
fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = vec![String::new()];
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        let field = fields.last_mut().expect("never empty");
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => fields.push(String::new()),
            _ => field.push(c),
        }
    }
    fields
}

fn parse_manifest(text: &str) -> Result<Vec<Entry>> {
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim_end_matches('\r')))
        .filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'));
    let (_, header) = lines.next().context("manifest is empty")?;
    let header: Vec<String> = split_csv_line(header)
        .into_iter()
        .map(|h| h.trim().to_string())
        .collect();
    if header != ["path", "label", "reference"] {
        bail!("manifest header must be `path,label,reference`, got `{header:?}`");
    }
    lines
        .map(|(n, line)| {
            let mut fields = split_csv_line(line).into_iter();
            let path = fields.next().unwrap_or_default().trim().to_string();
            if path.is_empty() {
                bail!("manifest line {n}: no path");
            }
            let label = Label::parse(&fields.next().unwrap_or_default())
                .with_context(|| format!("manifest line {n}"))?;
            let reference = fields.next().unwrap_or_default();
            if fields.next().is_some() {
                bail!("manifest line {n}: more than three fields (quote the reference)");
            }
            Ok(Entry {
                path,
                label,
                reference,
            })
        })
        .collect()
}

/// A 16 kHz mono 16-bit PCM WAV, as the app reads saved recordings.
fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let spec = hound::WavReader::open(path)
        .with_context(|| format!("{}: not a readable WAV", path.display()))?
        .spec();
    if spec.sample_rate as usize != SAMPLE_RATE
        || spec.channels != 1
        || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
    {
        bail!(
            "{}: {} Hz, {} channel(s), {}-bit {:?}; need 16 kHz mono 16-bit PCM \
             (convert with scripts/to-16k-mono.sh)",
            path.display(),
            spec.sample_rate,
            spec.channels,
            spec.bits_per_sample,
            spec.sample_format
        );
    }
    read_wav_samples(path).with_context(|| format!("{}: unreadable samples", path.display()))
}

// ------------------------------------------------------------------ mixing

/// Mean square per `LEVEL_FRAME` frame; a short last frame counts on its own.
fn frame_powers(pcm: &[f32]) -> Vec<f64> {
    pcm.chunks(LEVEL_FRAME)
        .map(|f| f.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / f.len() as f64)
        .collect()
}

fn mean_square(pcm: &[f32]) -> f64 {
    if pcm.is_empty() {
        return 0.0;
    }
    pcm.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / pcm.len() as f64
}

/// Mean power of the speech's active part (see `ACTIVE_BELOW_P95_DB`), or
/// `None` for digital silence.
fn active_power(pcm: &[f32]) -> Option<f64> {
    let powers: Vec<f64> = frame_powers(pcm).into_iter().filter(|&p| p > 0.0).collect();
    if powers.is_empty() {
        return None;
    }
    let mut sorted = powers.clone();
    sorted.sort_by(f64::total_cmp);
    let p95 = sorted[((sorted.len() - 1) as f64 * 0.95).round() as usize];
    let floor = p95 * 10f64.powf(-ACTIVE_BELOW_P95_DB / 10.0);
    let active: Vec<f64> = powers.into_iter().filter(|&p| p >= floor).collect();
    Some(active.iter().sum::<f64>() / active.len() as f64)
}

/// `len` samples of `noise`, looped, starting `offset` samples in.
fn noise_bed(noise: &[f32], offset: usize, len: usize) -> Vec<f32> {
    if noise.is_empty() {
        return vec![0.0; len];
    }
    (0..len)
        .map(|i| noise[(offset + i) % noise.len()])
        .collect()
}

fn db_to_gain(db: f64) -> f32 {
    10f64.powf(db / 20.0) as f32
}

#[derive(Debug, Clone, Default, Serialize)]
struct MixReport {
    /// Gain applied to the speech, dB.
    gain_db: Option<f64>,
    /// SNR as measured after mixing (equals the request up to rounding).
    snr_db: Option<f64>,
    /// Noise and silence added before and after, ms each.
    pad_ms: u64,
    /// Samples clipped to full scale after gain and mixing.
    clipped_samples: usize,
}

#[derive(Debug, Clone)]
struct MixOptions {
    gain_db: Option<f64>,
    noise: Option<Vec<f32>>,
    snr_db: Option<f64>,
    noise_offset: usize,
    pad: usize,
}

/// A speech clip as the detectors hear it: gain, then padding, then noise at
/// the requested SNR, then clipped to full scale.
fn mix_speech(speech: &[f32], opts: &MixOptions) -> Result<(Vec<f32>, MixReport)> {
    let gain = opts.gain_db.map_or(1.0, db_to_gain);
    let speech: Vec<f32> = speech.iter().map(|&x| x * gain).collect();
    let total = speech.len() + 2 * opts.pad;
    let mut out = vec![0.0f32; total];
    let mut report = MixReport {
        gain_db: opts.gain_db,
        pad_ms: (opts.pad * 1000 / SAMPLE_RATE) as u64,
        ..MixReport::default()
    };
    if let (Some(noise), Some(snr_db)) = (&opts.noise, opts.snr_db) {
        let bed = noise_bed(noise, opts.noise_offset, total);
        let under = &bed[opts.pad..opts.pad + speech.len()];
        let noise_power = mean_square(under);
        let speech_power = active_power(&speech).context("speech clip is digital silence")?;
        if noise_power <= 0.0 {
            bail!("the noise under the speech is digital silence");
        }
        let scale = (speech_power / (noise_power * 10f64.powf(snr_db / 10.0))).sqrt() as f32;
        for (o, n) in out.iter_mut().zip(&bed) {
            *o = n * scale;
        }
        let scaled_noise: Vec<f32> = under.iter().map(|n| n * scale).collect();
        report.snr_db = Some(round3(
            10.0 * (speech_power / mean_square(&scaled_noise)).log10(),
        ));
    }
    for (o, s) in out[opts.pad..].iter_mut().zip(&speech) {
        *o += s;
    }
    for o in &mut out {
        if o.abs() > 1.0 {
            *o = o.clamp(-1.0, 1.0);
            report.clipped_samples += 1;
        }
    }
    Ok((out, report))
}

// --------------------------------------------------------------- detectors

/// A speech detector scored frame by frame. Add one by implementing this and
/// listing it in `load_detectors`.
trait Detector {
    fn frame_samples(&self) -> usize;
    fn default_threshold(&self) -> f32;
    /// Whether `score` is speech at `threshold`, as the detector's own
    /// wrapper compares.
    fn is_speech(&self, score: f32, threshold: f32) -> bool {
        score >= threshold
    }
    /// One score per frame of `pcm` (whole frames), from a fresh state.
    fn score_clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>>;
}

/// Silero (and SAVA, which the engine runs the same way) through the app's
/// `SileroVad`. It keeps frames scoring above the threshold.
struct EngineVad {
    vad: SileroVad,
    threshold: f32,
}

impl Detector for EngineVad {
    fn frame_samples(&self) -> usize {
        self.vad.frame_samples()
    }
    fn default_threshold(&self) -> f32 {
        self.threshold
    }
    fn is_speech(&self, score: f32, threshold: f32) -> bool {
        score > threshold
    }
    fn score_clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.vad.reset();
        self.vad.score(pcm)
    }
}

struct Earshot(EarshotVad);

impl Detector for Earshot {
    fn frame_samples(&self) -> usize {
        self.0.frame_samples()
    }
    fn default_threshold(&self) -> f32 {
        EARSHOT_THRESHOLD
    }
    fn score_clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.0.reset();
        self.0.score(pcm)
    }
}

struct Ten(ten_vad_rs::TenVad);

impl Detector for Ten {
    fn frame_samples(&self) -> usize {
        TEN_HOP
    }
    fn default_threshold(&self) -> f32 {
        TEN_THRESHOLD
    }
    fn score_clip(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.0.reset();
        let (chunks, rest) = pcm.as_chunks::<TEN_HOP>();
        if !rest.is_empty() {
            bail!("TEN VAD: expected whole {TEN_HOP}-sample frames");
        }
        let mut frame = [0i16; TEN_HOP];
        chunks
            .iter()
            .map(|chunk| {
                for (d, &s) in frame.iter_mut().zip(chunk) {
                    *d = (s * i16::MAX as f32).round().clamp(-32768.0, 32767.0) as i16;
                }
                self.0
                    .process_frame(&frame)
                    .map_err(|e| anyhow::anyhow!("TEN VAD: {e}"))
            })
            .collect()
    }
}

struct Slot {
    name: &'static str,
    detector: Result<Box<dyn Detector>, String>,
}

#[derive(Debug, Clone)]
struct ModelPaths {
    silero: PathBuf,
    ten: Option<PathBuf>,
    sava: Option<PathBuf>,
}

/// A SAVA GGUF already in the Hugging Face cache, if any. Nothing is fetched.
fn find_sava_in_hf_cache() -> Option<PathBuf> {
    let hub = PathBuf::from(std::env::var_os("HOME")?).join(".cache/huggingface/hub");
    let mut repos: Vec<PathBuf> = std::fs::read_dir(hub)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_lowercase().contains("sava"))
        })
        .collect();
    repos.sort();
    let mut found = Vec::new();
    for repo in repos {
        collect_ggufs(&repo.join("snapshots"), &mut found);
    }
    found.sort();
    found.into_iter().next()
}

fn collect_ggufs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for path in entries.flatten().map(|e| e.path()) {
        if path.is_dir() {
            collect_ggufs(&path, out);
        } else if path.extension().is_some_and(|e| e == "gguf") {
            out.push(path);
        }
    }
}

fn load_engine_vad(path: &Path, threshold: f32) -> Result<Box<dyn Detector>, String> {
    SileroVad::new(path, threshold)
        .map(|vad| Box::new(EngineVad { vad, threshold }) as Box<dyn Detector>)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn load_detectors(paths: &ModelPaths) -> Vec<Slot> {
    let ten = match &paths.ten {
        None => Err("not available: no --ten-model given".to_string()),
        Some(path) => match path.to_str() {
            None => Err("not available: --ten-model path is not UTF-8".to_string()),
            Some(p) => ten_vad_rs::TenVad::new(p, SAMPLE_RATE as u32)
                .map(|vad| Box::new(Ten(vad)) as Box<dyn Detector>)
                .map_err(|e| format!("not available: {p}: {e}")),
        },
    };
    let sava = match &paths.sava {
        None => Err("not available: no SAVA model in ~/.cache/huggingface/hub".to_string()),
        Some(path) => load_engine_vad(path, SAVA_THRESHOLD),
    };
    vec![
        Slot {
            name: "silero",
            detector: load_engine_vad(&paths.silero, SILERO_THRESHOLD),
        },
        Slot {
            name: "earshot",
            detector: EarshotVad::new(EARSHOT_THRESHOLD)
                .map(|vad| Box::new(Earshot(vad)) as Box<dyn Detector>)
                .map_err(|e| e.to_string()),
        },
        Slot {
            name: "ten",
            detector: ten,
        },
        Slot {
            name: "sava",
            detector: sava,
        },
    ]
}

// ----------------------------------------------------------------- scoring

#[derive(Debug, Clone, Copy, Serialize)]
struct Smoothing {
    prefill_ms: u64,
    onset_ms: u64,
    hangover_ms: u64,
}

impl Smoothing {
    fn new(streaming: bool) -> Self {
        Self {
            prefill_ms: VAD_PREFILL_MS,
            onset_ms: VAD_ONSET_MS,
            hangover_ms: if streaming {
                VAD_STREAMING_HANGOVER_MS
            } else {
                VAD_OFFLINE_HANGOVER_MS
            },
        }
    }
}

/// Plays back verdicts already made, so the app's `SmoothedVad` can wrap any
/// detector without running its model twice.
struct Replay {
    verdicts: VecDeque<bool>,
    frame_samples: usize,
}

impl VoiceActivityDetector for Replay {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> Result<VadFrame<'a>> {
        Ok(if self.verdicts.pop_front().unwrap_or(false) {
            VadFrame::Speech(frame)
        } else {
            VadFrame::Noise
        })
    }
    fn frame_samples(&self) -> usize {
        self.frame_samples
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct Smoothed {
    /// The smoothing let any audio through.
    kept: bool,
    /// Audio it let through, ms (the clip's zero-padded last frame excluded).
    sent_ms: u64,
}

/// What the app's smoothing would send for these per-frame verdicts over
/// `pcm` (whole frames, zero-padded past `real_len`).
fn smooth(
    verdicts: &[bool],
    pcm: &[f32],
    real_len: usize,
    frame: usize,
    s: Smoothing,
) -> Result<Smoothed> {
    let replay = Replay {
        verdicts: verdicts.iter().copied().collect(),
        frame_samples: frame,
    };
    let mut vad = SmoothedVad::new(
        Box::new(replay),
        frames_for_duration_ms(s.prefill_ms, frame),
        frames_for_duration_ms(s.hangover_ms, frame),
        frames_for_duration_ms(s.onset_ms, frame),
    );
    let mut sent = 0usize;
    for chunk in pcm.chunks_exact(frame) {
        if let VadFrame::Speech(out) = vad.push_frame(chunk)? {
            sent += out.len();
        }
    }
    let sent = sent.min(real_len);
    Ok(Smoothed {
        kept: sent > 0,
        sent_ms: (sent * 1000 / SAMPLE_RATE) as u64,
    })
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct ThresholdPct {
    threshold: f32,
    speech_pct: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct FrameStats {
    frames: usize,
    frame_samples: usize,
    frame_ms: f64,
    default_threshold: f32,
    /// Share of frames scored speech at the default threshold, percent.
    speech_pct: f64,
    speech_pct_by_threshold: Vec<ThresholdPct>,
    /// At the default threshold.
    longest_run_ms: f64,
    /// Start of the first speech frame, at the default threshold.
    first_speech_ms: Option<f64>,
    /// End of the last speech frame, at the default threshold.
    last_speech_ms: Option<f64>,
    max_score: f64,
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// The sweep: 0.1 to 0.9 in steps of 0.1.
fn sweep_thresholds() -> impl Iterator<Item = f32> {
    (1..=9).map(|i| i as f32 / 10.0)
}

fn frame_stats(
    scores: &[f32],
    frame: usize,
    default_threshold: f32,
    is_speech: impl Fn(f32, f32) -> bool,
) -> FrameStats {
    let frame_ms = frame as f64 * 1000.0 / SAMPLE_RATE as f64;
    let pct = |t: f32| {
        if scores.is_empty() {
            return 0.0;
        }
        let n = scores.iter().filter(|&&s| is_speech(s, t)).count();
        round3(100.0 * n as f64 / scores.len() as f64)
    };
    let speech: Vec<bool> = scores
        .iter()
        .map(|&s| is_speech(s, default_threshold))
        .collect();
    let (mut longest, mut run) = (0usize, 0usize);
    for &v in &speech {
        run = if v { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    let first = speech.iter().position(|&v| v);
    let last = speech.iter().rposition(|&v| v);
    FrameStats {
        frames: scores.len(),
        frame_samples: frame,
        frame_ms,
        default_threshold,
        speech_pct: pct(default_threshold),
        speech_pct_by_threshold: sweep_thresholds()
            .map(|t| ThresholdPct {
                threshold: t,
                speech_pct: pct(t),
            })
            .collect(),
        longest_run_ms: round3(longest as f64 * frame_ms),
        first_speech_ms: first.map(|i| round3(i as f64 * frame_ms)),
        last_speech_ms: last.map(|i| round3((i + 1) as f64 * frame_ms)),
        max_score: round3(scores.iter().copied().fold(0.0f32, f32::max) as f64),
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
struct DetectorResult {
    detector: &'static str,
    #[serde(flatten)]
    stats: FrameStats,
    smoothed: Smoothed,
}

fn score_with(
    name: &'static str,
    detector: &mut dyn Detector,
    pcm: &[f32],
    s: Smoothing,
) -> Result<DetectorResult> {
    let frame = detector.frame_samples();
    let mut padded = pcm.to_vec();
    padded.resize(pcm.len().div_ceil(frame) * frame, 0.0);
    let scores = detector
        .score_clip(&padded)
        .with_context(|| format!("{name} scoring failed"))?;
    let threshold = detector.default_threshold();
    let mut stats = frame_stats(&scores, frame, threshold, |sc, t| detector.is_speech(sc, t));
    // The last frame's zero padding is not part of the clip.
    let clip_ms = pcm.len() as f64 * 1000.0 / SAMPLE_RATE as f64;
    stats.last_speech_ms = stats.last_speech_ms.map(|ms| ms.min(round3(clip_ms)));
    let verdicts: Vec<bool> = scores
        .iter()
        .map(|&sc| detector.is_speech(sc, threshold))
        .collect();
    let smoothed = smooth(&verdicts, &padded, pcm.len(), frame, s)?;
    Ok(DetectorResult {
        detector: name,
        stats,
        smoothed,
    })
}

/// The app's gate on Silero, reused across files (`gate_recording` resets it).
struct Gate {
    vad: Option<CaptureVad>,
    policy: VadPolicy,
}

impl Gate {
    fn new(silero_model: &Path, policy: VadPolicy) -> Result<Self> {
        let silero = SileroVad::new(silero_model, SILERO_THRESHOLD)?;
        let frame = silero.frame_samples();
        let smoothed = SmoothedVad::new(
            Box::new(silero),
            frames_for_duration_ms(VAD_PREFILL_MS, frame),
            frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
            frames_for_duration_ms(VAD_ONSET_MS, frame),
        );
        Ok(Self {
            vad: Some(CaptureVad::new(
                Box::new(smoothed),
                frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
                frames_for_duration_ms(VAD_STREAMING_HANGOVER_MS, frame),
            )),
            policy,
        })
    }

    fn run(&mut self, pcm: &[f32]) -> GateReport {
        let vad = self.vad.take().expect("gate detector is always returned");
        let captured = gate_recording(vad, self.policy, pcm);
        self.vad = Some(captured.vad);
        captured.report
    }
}

// ------------------------------------------------------------------ output

#[derive(Debug, Serialize)]
struct FileResult {
    path: String,
    label: Label,
    reference: String,
    /// Before mixing.
    source_ms: u64,
    /// As scored, after padding.
    duration_ms: u64,
    mix: Option<MixReport>,
    detectors: Vec<DetectorResult>,
    gate: GateReport,
}

#[derive(Debug, Serialize)]
struct DetectorInfo {
    name: &'static str,
    available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

#[derive(Debug, Serialize, PartialEq)]
struct SummaryRow {
    detector: String,
    label: Label,
    files: usize,
    /// Mean percent of frames scored speech at the default threshold
    /// (`None` for the gate, which has no single frame score).
    mean_speech_pct: Option<f64>,
    /// Speech labels: share of files the smoothing (or gate) kept.
    #[serde(skip_serializing_if = "Option::is_none")]
    kept_share: Option<f64>,
    /// `empty` and `noise`: share of files that would send anything.
    #[serde(skip_serializing_if = "Option::is_none")]
    sends_share: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Options {
    manifest: String,
    gain_db: Option<f64>,
    mix_noise: Option<String>,
    snr_db: Option<f64>,
    noise_offset_ms: u64,
    pad_ms: u64,
    policy: &'static str,
    smoothing: Smoothing,
    silero_model: String,
    ten_model: Option<String>,
    sava_model: Option<String>,
}

#[derive(Debug, Serialize)]
struct Output {
    tool: &'static str,
    /// The only field that changes between identical runs.
    generated_at: String,
    options: Options,
    detectors: Vec<DetectorInfo>,
    summary: Vec<SummaryRow>,
    files: Vec<FileResult>,
}

fn summarise(files: &[FileResult], detectors: &[&'static str]) -> Vec<SummaryRow> {
    let mut rows = Vec::new();
    let names = detectors.iter().copied().chain(["gate"]);
    for name in names {
        for label in Label::ALL {
            // (speech pct, kept) per file of this label.
            let per_file: Vec<(Option<f64>, bool)> = files
                .iter()
                .filter(|f| f.label == label)
                .filter_map(|f| {
                    if name == "gate" {
                        return Some((
                            None,
                            if label.is_speech() {
                                f.gate.verdict == GateVerdict::Speech
                            } else {
                                f.gate.sent_ms > 0
                            },
                        ));
                    }
                    f.detectors
                        .iter()
                        .find(|d| d.detector == name)
                        .map(|d| (Some(d.stats.speech_pct), d.smoothed.kept))
                })
                .collect();
            if per_file.is_empty() {
                continue;
            }
            let n = per_file.len() as f64;
            let pcts: Vec<f64> = per_file.iter().filter_map(|(p, _)| *p).collect();
            let share = round3(per_file.iter().filter(|(_, k)| *k).count() as f64 / n);
            rows.push(SummaryRow {
                detector: name.to_string(),
                label,
                files: per_file.len(),
                mean_speech_pct: (!pcts.is_empty())
                    .then(|| round3(pcts.iter().sum::<f64>() / pcts.len() as f64)),
                kept_share: label.is_speech().then_some(share),
                sends_share: (!label.is_speech()).then_some(share),
            });
        }
    }
    rows
}

fn print_summary(rows: &[SummaryRow]) {
    println!(
        "{:<8} {:<8} {:>5} {:>16} {:>14}",
        "detector", "label", "files", "mean speech %", "kept / sends"
    );
    for r in rows {
        let pct = r
            .mean_speech_pct
            .map_or("-".to_string(), |p| format!("{p:.1}"));
        let share = match (r.kept_share, r.sends_share) {
            (Some(k), _) => format!("kept {:.0}%", k * 100.0),
            (_, Some(s)) => format!("sends {:.0}%", s * 100.0),
            _ => "-".to_string(),
        };
        println!(
            "{:<8} {:<8} {:>5} {:>16} {:>14}",
            r.detector,
            r.label.name(),
            r.files,
            pct,
            share
        );
    }
}

// --------------------------------------------------------------------- run

struct Args {
    manifest: PathBuf,
    out: PathBuf,
    gain_db: Option<f64>,
    mix_noise: Option<PathBuf>,
    snr_db: Option<f64>,
    noise_offset_ms: u64,
    pad_ms: u64,
    streaming: bool,
    models: ModelPaths,
}

fn usage() -> ! {
    eprintln!(
        "usage: vad_bakeoff --manifest <csv> --out <json> [--gain-db N] [--mix-noise WAV --snr-db N] \
         [--noise-offset-ms N] [--pad-ms N] [--streaming] [--silero-model P] [--ten-model P] [--sava-model P]"
    );
    std::process::exit(2);
}

fn parse_args() -> Result<Args> {
    let mut manifest = None;
    let mut out = None;
    let mut gain_db = None;
    let mut mix_noise = None;
    let mut snr_db = None;
    let mut noise_offset_ms = 0;
    let mut pad_ms = 0;
    let mut streaming = false;
    let mut silero = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/resources/models/silero-vad-v6.2-F32.gguf"
    ));
    let mut ten = None;
    let mut sava = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value())),
            "--out" => out = Some(PathBuf::from(value())),
            "--gain-db" => gain_db = Some(value().parse().context("--gain-db")?),
            "--mix-noise" => mix_noise = Some(PathBuf::from(value())),
            "--snr-db" => snr_db = Some(value().parse().context("--snr-db")?),
            "--noise-offset-ms" => {
                noise_offset_ms = value().parse().context("--noise-offset-ms")?
            }
            "--pad-ms" => pad_ms = value().parse().context("--pad-ms")?,
            "--streaming" => streaming = true,
            "--silero-model" => silero = PathBuf::from(value()),
            "--ten-model" => ten = Some(PathBuf::from(value())),
            "--sava-model" => sava = Some(PathBuf::from(value())),
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown argument {other}");
                usage();
            }
        }
    }
    if mix_noise.is_some() != snr_db.is_some() {
        bail!("--mix-noise and --snr-db go together");
    }
    let (Some(manifest), Some(out)) = (manifest, out) else {
        usage();
    };
    Ok(Args {
        manifest,
        out,
        gain_db,
        mix_noise,
        snr_db,
        noise_offset_ms,
        pad_ms,
        streaming,
        models: ModelPaths {
            silero,
            ten,
            sava: sava.or_else(find_sava_in_hf_cache),
        },
    })
}

fn ms_to_samples(ms: u64) -> usize {
    (ms as usize) * SAMPLE_RATE / 1000
}

fn samples_ms(n: usize) -> u64 {
    (n * 1000 / SAMPLE_RATE) as u64
}

/// Scores every manifest entry; the run's results without the timestamp.
fn run_files(
    entries: &[Entry],
    base: &Path,
    mix: &MixOptions,
    slots: &mut [Slot],
    gate: &mut Gate,
    smoothing: Smoothing,
) -> Result<Vec<FileResult>> {
    let mixing = mix.gain_db.is_some() || mix.noise.is_some() || mix.pad > 0;
    let mut files = Vec::new();
    for entry in entries {
        let path = base.join(&entry.path);
        let source = read_wav(&path)?;
        let (pcm, mix_report) = if entry.label.is_speech() && mixing {
            let (pcm, report) =
                mix_speech(&source, mix).with_context(|| format!("{}", path.display()))?;
            (pcm, Some(report))
        } else {
            (source.clone(), None)
        };
        let mut detectors = Vec::new();
        for slot in slots.iter_mut() {
            if let Ok(detector) = slot.detector.as_mut() {
                detectors.push(score_with(slot.name, detector.as_mut(), &pcm, smoothing)?);
            }
        }
        files.push(FileResult {
            path: entry.path.clone(),
            label: entry.label,
            reference: entry.reference.clone(),
            source_ms: samples_ms(source.len()),
            duration_ms: samples_ms(pcm.len()),
            mix: mix_report,
            detectors,
            gate: gate.run(&pcm),
        });
    }
    Ok(files)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let text = std::fs::read_to_string(&args.manifest)
        .with_context(|| format!("reading {}", args.manifest.display()))?;
    let entries = parse_manifest(&text)?;
    let base = args
        .manifest
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();

    let noise = args.mix_noise.as_deref().map(read_wav).transpose()?;
    let mix = MixOptions {
        gain_db: args.gain_db,
        noise,
        snr_db: args.snr_db,
        noise_offset: ms_to_samples(args.noise_offset_ms),
        pad: ms_to_samples(args.pad_ms),
    };
    let smoothing = Smoothing::new(args.streaming);
    let policy = if args.streaming {
        VadPolicy::Streaming
    } else {
        VadPolicy::Offline
    };

    let mut slots = load_detectors(&args.models);
    let detectors: Vec<DetectorInfo> = slots
        .iter()
        .map(|s| DetectorInfo {
            name: s.name,
            available: s.detector.is_ok(),
            reason: s.detector.as_ref().err().cloned(),
        })
        .collect();
    for d in &detectors {
        eprintln!(
            "{:<8} {}",
            d.name,
            d.reason.as_deref().unwrap_or("available")
        );
    }
    let mut gate = Gate::new(&args.models.silero, policy).context("loading the gate's Silero")?;

    let files = run_files(&entries, &base, &mix, &mut slots, &mut gate, smoothing)?;
    let live: Vec<&'static str> = slots
        .iter()
        .filter(|s| s.detector.is_ok())
        .map(|s| s.name)
        .collect();
    let summary = summarise(&files, &live);
    print_summary(&summary);

    let display = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string());
    let output = Output {
        tool: "vad_bakeoff",
        generated_at: chrono::Utc::now().to_rfc3339(),
        options: Options {
            manifest: args.manifest.display().to_string(),
            gain_db: args.gain_db,
            mix_noise: display(&args.mix_noise),
            snr_db: args.snr_db,
            noise_offset_ms: args.noise_offset_ms,
            pad_ms: args.pad_ms,
            policy: if args.streaming {
                "streaming"
            } else {
                "offline"
            },
            smoothing,
            silero_model: args.models.silero.display().to_string(),
            ten_model: display(&args.models.ten),
            sava_model: display(&args.models.sava),
        },
        detectors,
        summary,
        files,
    };
    let json = serde_json::to_string_pretty(&output)?;
    std::fs::write(&args.out, json + "\n")
        .with_context(|| format!("writing {}", args.out.display()))?;
    eprintln!("wrote {}", args.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic white-ish noise at roughly `rms`.
    fn noise(len: usize, rms: f32, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                ((state as f32 / u32::MAX as f32) * 2.0 - 1.0) * rms * 3f32.sqrt()
            })
            .collect()
    }

    /// A tone burst with silence around it: half a second each.
    fn burst() -> Vec<f32> {
        let mut pcm = vec![0.0; SAMPLE_RATE / 2];
        pcm.extend((0..SAMPLE_RATE / 2).map(|i| (i as f32 * 0.07).sin() * 0.2));
        pcm.extend(vec![0.0; SAMPLE_RATE / 2]);
        pcm
    }

    fn mix_opts(snr_db: f64, pad_ms: u64) -> MixOptions {
        MixOptions {
            gain_db: Some(-6.0),
            noise: Some(noise(SAMPLE_RATE / 3, 0.05, 7)),
            snr_db: Some(snr_db),
            noise_offset: 1234,
            pad: ms_to_samples(pad_ms),
        }
    }

    #[test]
    fn snr_lands_where_asked() {
        let speech = burst();
        for snr in [-5.0, 0.0, 10.0, 20.0] {
            let opts = mix_opts(snr, 250);
            let (mixed, report) = mix_speech(&speech, &opts).unwrap();
            assert_eq!(mixed.len(), speech.len() + 2 * opts.pad);
            assert_eq!(report.clipped_samples, 0);
            // Take the speech back out and measure from scratch.
            let gained: Vec<f32> = speech.iter().map(|&x| x * db_to_gain(-6.0)).collect();
            let under: Vec<f32> = mixed[opts.pad..opts.pad + speech.len()]
                .iter()
                .zip(&gained)
                .map(|(m, s)| m - s)
                .collect();
            let measured = 10.0 * (active_power(&gained).unwrap() / mean_square(&under)).log10();
            assert!((measured - snr).abs() < 0.01, "asked {snr}, got {measured}");
            assert!((report.snr_db.unwrap() - snr).abs() < 0.01);
            // The padding is noise, not silence.
            assert!(mean_square(&mixed[..opts.pad]) > 0.0);
        }
    }

    #[test]
    fn active_power_ignores_silence_around_speech() {
        let tone: Vec<f32> = (0..SAMPLE_RATE / 2)
            .map(|i| (i as f32 * 0.07).sin() * 0.2)
            .collect();
        let alone = active_power(&tone).unwrap();
        let padded = active_power(&burst()).unwrap();
        assert!((10.0 * (padded / alone).log10()).abs() < 0.1);
        assert_eq!(active_power(&[0.0; 1000]), None);
    }

    #[test]
    fn noise_bed_loops_from_the_offset() {
        let noise = [1.0, 2.0, 3.0];
        assert_eq!(noise_bed(&noise, 1, 5), vec![2.0, 3.0, 1.0, 2.0, 3.0]);
        assert_eq!(noise_bed(&[], 0, 2), vec![0.0, 0.0]);
    }

    #[test]
    fn mixing_repeats_exactly() {
        let opts = mix_opts(10.0, 100);
        let (a, _) = mix_speech(&burst(), &opts).unwrap();
        let (b, _) = mix_speech(&burst(), &opts).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn frame_stats_count_runs_and_edges() {
        // 16 ms frames.
        let scores = [0.0, 0.6, 0.7, 0.2, 0.9, 0.9, 0.9, 0.1];
        let stats = frame_stats(&scores, 256, 0.5, |s, t| s >= t);
        assert_eq!(stats.frames, 8);
        assert_eq!(stats.speech_pct, 62.5);
        assert_eq!(stats.longest_run_ms, 48.0);
        assert_eq!(stats.first_speech_ms, Some(16.0));
        assert_eq!(stats.last_speech_ms, Some(112.0));
        assert_eq!(stats.max_score, 0.9);
        let at = |t: f32| {
            stats
                .speech_pct_by_threshold
                .iter()
                .find(|p| p.threshold == t)
                .unwrap()
                .speech_pct
        };
        assert_eq!(stats.speech_pct_by_threshold.len(), 9);
        assert_eq!(at(0.1), 87.5);
        assert_eq!(at(0.9), 37.5);
        // Silero's strict comparison leaves a score equal to the threshold out.
        let strict = frame_stats(&[0.5, 0.6], 512, 0.5, |s, t| s > t);
        assert_eq!(strict.speech_pct, 50.0);
        let none = frame_stats(&[0.0, 0.1], 512, 0.5, |s, t| s > t);
        assert_eq!(none.first_speech_ms, None);
        assert_eq!(none.longest_run_ms, 0.0);
    }

    #[test]
    fn smoothing_needs_an_onset_and_adds_pre_roll_and_hangover() {
        let s = Smoothing::new(false);
        let frame = 256;
        // 2 s of frames: one lone voiced frame (no onset), then 10 voiced.
        let n = 125;
        let mut verdicts = vec![false; n];
        verdicts[10] = true;
        verdicts[60..70].fill(true);
        let pcm = vec![0.01; n * frame];
        let out = smooth(&verdicts, &pcm, pcm.len(), frame, s).unwrap();
        // Onset confirms on the 4th voiced frame (63), sending it with the 29
        // frames before it; then the 6 voiced frames left and a 29-frame
        // hangover, at 16 ms each.
        assert!(out.kept);
        assert_eq!(out.sent_ms, (29 + 1 + 6 + 29) * 16);
        let lone = smooth(&verdicts[..30], &pcm[..30 * frame], 30 * frame, frame, s).unwrap();
        assert!(!lone.kept);
        assert_eq!(lone.sent_ms, 0);
    }

    #[test]
    fn manifest_parses_quotes_and_rejects_bad_labels() {
        let text = "path,label,reference\n\
                    # a comment\n\
                    a.wav,whisper,\"send it, tonight\"\n\
                    b.wav,empty,\n\
                    c.wav,noise\n";
        let entries = parse_manifest(text).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].reference, "send it, tonight");
        assert_eq!(entries[1].label, Label::Empty);
        assert_eq!(entries[2].reference, "");
        assert!(parse_manifest("path,label,reference\na.wav,shout,\n").is_err());
        assert!(parse_manifest("file,label\n").is_err());
        assert_eq!(
            split_csv_line(r#"x,"say ""hi""",y"#),
            ["x", "say \"hi\"", "y"]
        );
    }

    #[test]
    fn earshot_results_and_summary_repeat_exactly() {
        let mut pcm = noise(SAMPLE_RATE, 0.01, 3);
        pcm.extend(burst());
        let s = Smoothing::new(false);
        let run = || {
            let mut d = Earshot(EarshotVad::new(EARSHOT_THRESHOLD).unwrap());
            let result = score_with("earshot", &mut d, &pcm, s).unwrap();
            serde_json::to_string(&result).unwrap()
        };
        let first = run();
        assert_eq!(first, run());

        let file = |label| FileResult {
            path: "x.wav".into(),
            label,
            reference: String::new(),
            source_ms: 0,
            duration_ms: 0,
            mix: None,
            detectors: vec![DetectorResult {
                detector: "earshot",
                stats: frame_stats(&[0.9, 0.1], 256, 0.5, |s, t| s >= t),
                smoothed: Smoothed {
                    kept: label == Label::Whisper,
                    sent_ms: 0,
                },
            }],
            gate: GateReport::default(),
        };
        let files = [
            file(Label::Whisper),
            file(Label::Whisper),
            file(Label::Noise),
        ];
        let rows = summarise(&files, &["earshot"]);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].mean_speech_pct, Some(50.0));
        assert_eq!(rows[0].kept_share, Some(1.0));
        assert_eq!(rows[1].sends_share, Some(0.0));
        assert_eq!(rows[2].detector, "gate");
        assert_eq!(rows[2].mean_speech_pct, None);
    }
}
