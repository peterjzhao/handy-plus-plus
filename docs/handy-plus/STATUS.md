# Handy++ status

Handy++ is a personal fork of [Handy](https://github.com/cjpais/Handy) (MIT): a local dictation app
for heavy daily use that reads the words on screen, learns from corrections and runs a fine-tuned
speech model that writes the cleaned-up text to paste. It is developed and tested on macOS only.

## Decisions and why

- **Fork Handy rather than start fresh.** Hotkey, audio, paste and model handling already work.
- **Screen context through the Accessibility API only.** One snapshot at hotkey press, on a
  background thread, capped at 150 ms; no background reading, screenshots or OCR. Password
  managers, secure fields and private browser windows are refused.
- **Screen text reaches the model as extracted terms**, through the engine's existing prompt and
  vocabulary options (no engine patch). Sending surrounding prose is behind a setting, off until
  measured.
- **One model for everything.** The output is always the rewrite, with no mode switch: Qwen3-ASR
  1.7B fine-tuned so that audio plus on-screen terms give the text to paste. The stock model stays
  available as the verbatim fallback. Style and rules: [EXPERIMENTS.md](EXPERIMENTS.md) and
  [rewrite-samples.md](rewrite-samples.md).
- **Training targets come from a teacher model**, because no public corpus has this style. Public
  speech corpora are used for audio; the owner's own dictations are kept private and so far serve
  only as the test set.
- **Code is not copied from GPL projects.** Parts of the screen-context code are adapted from Hex
  (MIT); see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
- **Distribution:** the app is published here; the speech model is a separate file, downloaded on
  first launch.

## Landed

- Separate app identity (`com.handyplusplus.app`), so it runs beside an installed Handy without
  sharing settings or data; upstream's updater is off.
- Screen context: collector, term picker and prompt builder (`src-tauri/src/context/`).
- A speech gate that keeps whispered speech: a frame counts if Silero keeps it or its energy is
  well above the recording's noise floor; quiet recordings are lifted before decoding; every press
  is saved with the gate's numbers.
- The second before the press is kept for an always-on microphone.
- Corrections in History, and `handy --export-testset` to export reviewed dictations as a test set.
- Learning from corrections: names the user fixes right after a paste are learned, and a fix made
  twice is written in automatically.
- The paste is fitted to the text around the cursor (spacing).
- `eval/`: a scorer with strict checks, a rubric judge and a stock-model runner.
- `training/`: corpus mix, term lists with decoys, noise and quiet-level augmentation, teacher
  tooling, and trainers for both arms. The first proof run (E5) produced both models, and the
  fine-tuned 1.7B model loads in the app.

## Open

- A real score for the fine-tuned model on corrected dictations (the answer key is still being
  built).
- A full-size training run with more whispered speech (E6).
- Whispered speech on a real voice through the hotkey; choosing the speech detector by
  measurement.
- Apps that expose nothing to Accessibility (some terminals and editors) give a window title only.
- Spoken take-backs, mixed English and Mandarin, code-case identifiers and other items ranked in
  [FEATURES.md](FEATURES.md).
