//! Loads a GGUF the way the app's engine worker does and transcribes WAV files
//! with a term list, to check a model before placing it in the models folder.
//!
//!     cargo run --example try_model -- MODEL.gguf [--terms "Jev Qwen"] [--lang en] A.wav [B.wav ...]
//!
//! WAVs must be 16 kHz mono 16-bit. Terms go to `RunOptions.vocabulary`, as the
//! app sends custom words and screen terms; no prompt (prose is off by default).

use std::time::Instant;

use transcribe_cpp::{Feature, Model, ModelOptions, RunOptions};

fn load_wav(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "{path} must be mono");
    assert_eq!(spec.sample_rate, 16_000, "{path} must be 16 kHz");
    assert_eq!(spec.bits_per_sample, 16, "{path} must be 16-bit");
    reader
        .samples::<i16>()
        .map(|s| s.expect("wav sample") as f32 / 32768.0)
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .expect("usage: try_model MODEL.gguf [--terms T] [--lang L] WAV...");
    let mut terms: Vec<String> = Vec::new();
    let mut language: Option<String> = None;
    let mut wavs: Vec<String> = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--terms" => {
                terms = args
                    .next()
                    .expect("--terms needs a value")
                    .split_whitespace()
                    .map(str::to_string)
                    .collect()
            }
            "--lang" => language = args.next(),
            _ => wavs.push(arg),
        }
    }

    let t = Instant::now();
    let model = Model::load_with(&model_path, &ModelOptions::default())?;
    let caps = model.capabilities()?;
    println!(
        "loaded in {:.1}s: arch={} variant={} backend={} vocabulary={} context_prompt={} languages={}",
        t.elapsed().as_secs_f64(),
        model.arch(),
        model.variant(),
        model.backend(),
        model.supports(Feature::Vocabulary),
        model.supports(Feature::ContextPrompt),
        caps.languages.len()
    );
    let mut session = model.session()?;
    for wav in &wavs {
        let pcm = load_wav(wav);
        let t = Instant::now();
        let result = session.run(
            &pcm,
            &RunOptions {
                language: language.clone(),
                vocabulary: terms.clone(),
                ..Default::default()
            },
        )?;
        println!(
            "{} ({:.1}s audio, {:.1}s run) [{}]: {}",
            wav.rsplit('/').next().unwrap_or(wav),
            pcm.len() as f64 / 16_000.0,
            t.elapsed().as_secs_f64(),
            result.language.as_deref().unwrap_or("?"),
            result.text.trim()
        );
    }
    Ok(())
}
