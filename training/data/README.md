# Training data for the rewrite model (Stage 2)

These scripts build the training set: audio, on-screen terms, and the rewrite the owner would want
pasted. The goal, the rules and the two arms are in `docs/handy-plus/EXPERIMENTS.md`, "One model
for everything". The proposed mix and its licences are at the top of `prepare_corpora.py`. The
teacher, and the time and units each step costs, are in `TEACHER_MODEL.md`.

No script here touches the owner's recordings, and none of them should ever be given them.

## Order on the VM

Copy the repo's `training/` and `eval/` together: the scripts import `eval/strict.py` and
`eval/textnorm.py`.

```bash
R=/content/data/mix
python3 training/data/prepare_corpora.py --root $R        # clips, manifest.jsonl, teacher_in.jsonl, data_stats.json
# start the teacher server (TEACHER_MODEL.md), then:
python3 training/data/teacher.py --check-heldout --model teacher       # counts only; read them before going on
python3 training/data/teacher.py --in $R/teacher_in.jsonl --out $R/rewrites.jsonl --model teacher --concurrency 32 --resume
python3 training/data/make_terms.py --manifest $R/manifest.jsonl --rewrites $R/rewrites.jsonl --out $R/terms.jsonl
python3 training/data/augment.py --root $R                # wav_aug/, aug.jsonl
python3 training/data/build_jsonl.py build --root $R --arms U          # train_U.jsonl, dev_U.jsonl
# arm R only: stop the teacher server first (GPU memory), then
python3 training/data/build_jsonl.py recognise --root $R --model /content/models/Qwen3-ASR-1.7B
python3 training/data/build_jsonl.py build --root $R --arms U R
```

Then train arm U with `train_U.jsonl` through `smoke_sft.py` / `qwen3_asr_sft.py`, with
`SMOKE_FIX_LABELS=1` on every run (see `training/README.md`).

## Claude agents as the teacher (claude_teacher/)

Rewrites can also be written by Claude agents on this Mac: `claude_teacher/split.py` makes chunk
and shard files, each agent follows `claude_teacher/INSTRUCTIONS.md` (generated from
`teacher_prompt.md` by `make_instructions.py`), `merge.py` checks and collects the rewrites and
sets up retries, and `heldout.py` scores agents on the held-out pairs. The proof-run rewrites
(23,545 lines in `training/out/rewrites/`) were written with the earlier instructions, which had
20 worked examples, and carry `prompt_sha` `38c16a9d7f29`.

## Tests (this Mac, standard library; numpy is used if present)

```bash
python3 -m unittest discover -s training/data/tests      # from the repo root
```

## Things a VM worker needs to know

- **Order matters.** The teacher writes the rewrites before the term lists are made. The true
  terms are taken from the rewrite, so each listed term is spelled exactly as the target spells
  it. Corpus transcripts reach the teacher with an empty term list.
- **What gets dropped.** Rewrites that fail the strict checks after one retry are written with
  `"error"` and left out of training: format, language, a missing number, a term, or a rewrite
  longer than what was said. Expect a few percent. `build_stats.json` counts them.
- **Clean items never go to the teacher.** About 14% of hours (Earnings-22 clean sentences,
  LibriTTS-R, EARS) have the transcript itself as the target. No-speech clips have an empty target.
  In arm U that is `language None<asr_text>`.
- **The language tag is our choice.** Arm U uses Chinese when Chinese characters are at least
  half of what was said, else English. Qwen3-ASR's own choice for mixed speech is not documented.
- **Dev is split by session.** AMI meetings, Earnings-22 calls, ASCEND sessions, LibriTTS-R and
  EARS speakers, and MUSAN files each go wholly to train or to dev. `--dev-share` must be the same
  for `prepare_corpora.py` and `augment.py`.
- **Earnings-22 is a common ASR test set.** Do not report scores on it after training on it.
- **EARS and CS-Dialogue are non-commercial.** EARS (CC BY-NC 4.0) is in the mix by default, for
  whispered speech; `--ears-hours 0` drops it. CS-Dialogue (CC BY-NC-SA) is not used. The rest is
  CC BY or CC BY-SA.
- **Disk.** Downloads come to about 60 GB, read in streams where possible. The clips come to
  about 6 GB, and the augmented copies about 2 GB. Colab wipes `/content` between sessions, so
  copy `$R` to Drive or run every step in one session.
- **Parts can be built one at a time.** `prepare_corpora.py --only ami --ami-hours 1` rebuilds
  only that part and keeps the others' rows. A partial `manifest.jsonl` is written after each
  part.
- **Corpus layouts were read from dataset cards and viewers on 2026-12-08, not by loading them.**
  Check these on the VM:
  - the AMI fields `meeting_id`, `speaker_id`, `begin_time`, `end_time`, `audio_id`, `text`;
  - the Earnings-22 fields `file_id`, `segment_id`, `start_ts`, `end_ts`, `transcription`;
  - the ASCEND fields `session_id`, `original_speaker_id`, `id`, `transcription`;
  - the LibriTTS-R fields `text_original`, `speaker_id`, `id`;
  - the EARS member names (`*_whisper.wav`) and the keys of its `transcripts.json`.

  Run each part with a small `--*-hours` first and read `data_stats.json`.
- **Not measured: the clip length distribution, and with it the request counts and training
  time.** `data_stats.json` and `build_stats.json` give the histogram. Batch 2 is the setting
  measured in E2b with clips up to 28 s.
- **The arm R rewriter is not chosen.** `train_R.jsonl` is chat-format
  (system = `R_SYSTEM` + terms, user = recognised text, assistant = rewrite). A full fine-tune of
  a 1B model with AdamW needs about 16 GB plus activations on the L4; a 0.6B model or LoRA is
  safer.
