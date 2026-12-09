---
license: cc-by-nc-sa-4.0
base_model: Qwen/Qwen3-ASR-1.7B
base_model_relation: finetune
pipeline_tag: automatic-speech-recognition
language:
  - en
  - zh
library_name: gguf
tags:
  - automatic-speech-recognition
  - dictation
  - qwen3-asr
  - gguf
  - q8_0
  - transcribe-cpp
datasets:
  - edinburghcstr/ami
  - distil-whisper/earnings22
  - CAiRE/ASCEND
  - mythicinfinity/libritts_r
---

# Handy++ Speech (Qwen3-ASR 1.7B dictation fine-tune, Q8_0 GGUF)

A speech-to-text model for desktop dictation. It takes a short recording (up to about 28 seconds)
and an optional list of words seen on screen, and writes the text a person would want pasted:
capitalised and punctuated, with fillers, false starts and self-corrections removed, numbers
written as digits, and names spelled as on screen. It does not write a word-for-word transcript.

It is the model used by [Handy++](https://github.com/peterjzhao/handy-plus-plus), a local dictation
app (a fork of Handy), and runs with the
`transcribe-cpp` engine. It is not an official Qwen model.

## Model

- Base: [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache 2.0).
- Change: the text decoder was fine-tuned; the audio encoder was left as it was.
- File: one GGUF file, Q8_0 quantisation.
- Input: 16 kHz mono audio, 3 to 28 seconds. Optional on-screen terms go in the system message,
  joined by single spaces, at most 40, best first, in the format `transcribe-cpp` builds.
- Output: the cleaned-up text, or an empty string when no one is speaking.

## Training

- One epoch over about 50 hours of audio (25,914 training clips), decoder only, batch 2 with
  gradient accumulation 8 (1,620 steps), on one cloud GPU.
- Script: the official Qwen3-ASR fine-tuning script (Apache 2.0), with one fix so that each row
  trains only on its answer tokens.
- Targets:
  - Conversational speech (AMI, Earnings-22, ASCEND): the corpora's own word-for-word
    transcripts were rewritten into clean dictation text by Claude (Anthropic) under a fixed set
    of rules, then checked automatically (no dropped numbers or listed terms, no translation, not
    longer than what was said). Rewrites that failed the checks were left out.
  - Already clean speech (LibriTTS-R, EARS, and the Earnings-22 sentences with no fillers): the
    corpus transcript itself.
  - Noise and silence clips: an empty target.
- Each clip got a term list shaped like the app's: some words that were said (sometimes left
  out), sound-alike decoys that were not said, and unrelated screen words.
- Augmentation: background noise from MUSAN and quieter levels, to cover low and whispered speech.
- No private or user recordings were used in training.

## Data

| Corpus                           | Use                                                              | Source                                                                                                                                                                                                                             | Licence                                                                                         | Credit                                                                                                                                               |
| -------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| AMI Meeting Corpus, headset mics | conversational English, rewritten targets                        | [edinburghcstr/ami](https://huggingface.co/datasets/edinburghcstr/ami), config `ihm`, split `train`; corpus licence at [groups.inf.ed.ac.uk/ami](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml)                             | CC BY 4.0                                                                                       | The AMI Meeting Corpus, University of Edinburgh and the AMI Consortium                                                                               |
| Earnings-22                      | earnings calls, accents and numbers; rewritten and clean targets | [distil-whisper/earnings22](https://huggingface.co/datasets/distil-whisper/earnings22), config `chunked`, split `test`; original at [revdotcom/speech-datasets](https://github.com/revdotcom/speech-datasets/tree/main/earnings22) | CC BY-SA 4.0 (stated by the original; the Hugging Face copy states none)                        | Del Rio et al., "Earnings-22: A Practical Benchmark for Accents in the Wild", 2022 (arXiv:2203.15591)                                                |
| ASCEND                           | Mandarin and English code-switching; rewritten targets           | [CAiRE/ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND), config `main`, splits `train` and `validation`                                                                                                                       | CC BY-SA 4.0                                                                                    | Lovenia et al., "ASCEND: A Spontaneous Chinese-English Dataset for Code-switching in Multi-turn Conversation", 2022                                  |
| LibriTTS-R                       | read English, transcript as target                               | [mythicinfinity/libritts_r](https://huggingface.co/datasets/mythicinfinity/libritts_r), config `clean`, split `train.clean.100`; original at [OpenSLR 141](https://www.openslr.org/141/)                                           | CC BY 4.0                                                                                       | Koizumi et al., "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus", 2023 (arXiv:2305.18802); derived from LibriTTS and LibriVox recordings |
| EARS, whispered read passages    | whispered English, transcript as target                          | [facebookresearch/ears_dataset](https://github.com/facebookresearch/ears_dataset) release files                                                                                                                                    | CC BY-NC 4.0 (non-commercial)                                                                   | Richter et al., "EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement and Dereverberation", Interspeech 2024                 |
| MUSAN, `noise/`                  | noise clips with empty targets, and background noise             | [OpenSLR 17](https://www.openslr.org/17/)                                                                                                                                                                                          | CC BY 4.0 (corpus); individual noise files come from public-domain and Creative Commons sources | Snyder, Chen and Povey, "MUSAN: A Music, Speech, and Noise Corpus", 2015 (arXiv:1510.08484)                                                          |

The audio was cut into 3 to 28 second clips, resampled to 16 kHz mono, and in some cases mixed
with noise or lowered in level. Generated room tone and silence were also used. No corpus audio
or text is distributed with this model.

About 89% of the hours are English and about 10% Mandarin or mixed Mandarin and English.

## Intended use

- Local dictation into other apps, where the user reads the text before or after it is pasted.
- Short single-speaker recordings from a desktop microphone.

Not intended for: verbatim transcripts, captions or subtitles, meeting minutes with several
speakers, legal or medical records, or any use where every word said must appear as said.

## Known limits

- No accuracy score has been published yet. This is a first proof run on about 50 hours of
  audio, not a full-size training run.
- It rewrites by design: it can drop words it judges to be fillers or corrections, and it can get
  that judgement wrong. Check the text before relying on it.
- Words in the term list can be written even when a similar-sounding word was said.
- Mostly English. Mandarin and mixed speech make up a small share; other languages were not
  trained and may come out worse than the base model.
- Whispered speech: about 1.5 of 50 hours, all read passages with 12 texts repeated. Spontaneous
  whispering was not in the training data.
- The conversational data is dominated by business meetings and earnings calls.
- Earnings-22 was trained on, so scores on Earnings-22 do not measure this model.
- Trained only for clips up to about 28 seconds.
- Tested only on macOS, in Handy++.

## Licence

This is not legal advice.

- The base model is Apache 2.0. Its licence and notices apply to the parts that come from it.
- Some training data is non-commercial (EARS, CC BY-NC 4.0) and some is share-alike
  (Earnings-22 and ASCEND, CC BY-SA 4.0). Whether model weights count as an adaptation of their
  training data is not settled. To be cautious, these weights are offered under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): free to use and share
  with credit, not for commercial purposes, and any shared adaptation under the same terms.
- Attribution for every corpus is in the table above.
- The training targets were written with Claude, an Anthropic model. Anthropic's terms and usage
  policy restrict using Claude's outputs to train other models. Anyone who builds on this model
  should read those terms.
- Provided as is, with no warranty.
