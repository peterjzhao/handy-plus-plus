# Whispered speech for the full-size run (E6)

The proof mix (E5) is biased against whispered speech: it
has 1.5 of 50 hours whispered: EARS read passages, 12 texts, all with unchanged targets. E6 makes
whispering about 10% of the hours, with rewrite targets, and scores whispering separately. This
note covers the data side (worker Whisper, 2026-12-08, no spend, nothing run on Colab).

## Pieces

- `whisperize.py`: normal speech to pseudo-whisper, after Lin, Patel and Scharenborg (ASRU 2023,
  arXiv 2311.05179), who followed Cotescu et al. (IEEE SPL 2020). Glottal tilt removed, pitch
  replaced by noise, formants widened and raised, low end cut, level lowered; strengths drawn per
  clip. numpy only. The module docstring has the steps and why.
- `eval/voicing.py`: tags a WAV as whispered when under 20% of its speech frames have a pitch.
  `python3 eval/voicing.py --testset TESTSET --out tags.jsonl` tags every dictation by id.
- Tests: `python3 -m unittest discover -s training/data/tests` (63, 11 new) and
  `python3 -m unittest discover -s eval/tests` (46, 11 new), generated signals only.

## What the research says (and what was followed)

- Lin et al. 2023: 3 h of converted TIMIT (9 h with speed perturbation) cut a Conformer's word
  errors on real whispering (wTIMIT) by 18% relative, and helped normal speech too. Adding 100 h
  of converted LibriSpeech helped the matched accent and hurt the other one: more converted speech
  is not always better. Their ablation: removing the glottal source (pitch) mattered most;
  widening formants less. Their recipe: GFM-IAIF glottal cancellation, WORLD resynthesis with
  F0 = 0 and aperiodicity 1, envelope smoothed by a 400 Hz triangular window. `whisperize.py`
  does the same without WORLD (IAIF's first-order tilt step, LPC envelope, noise excitation,
  200 to 500 Hz smoothing, plus a small F1 raise and a low cut).
- Chang et al. 2020 (arXiv 2005.01972): pre-training on pseudo-whisper from a learned converter,
  then a small amount of real whispering, worked; frequency-weighted SpecAugment helped.
- So real whispering stays the anchor and converted speech fills the rewrite-target gap, capped
  (below).

## Measured on this Mac

- Speed: 0.09 s per minute of audio (median of 5, one process, Apple Silicon, load average about
  5); the same minute cut into 8 s clips, 0.10 s. 30 h is about 3 minutes of compute here; a
  Colab CPU core is maybe 3 to 4 times slower and WAV reading and writing adds to it, so expect
  10 to 20 minutes for 30 h with `--workers 2`. Not measured on Colab. The tagger: 0.10 s per
  minute.
- Tagger: six macOS voices reading a sentence: voiced share 0.87 to 0.95; at -42 dBFS under room
  tone and 60 Hz hum at -65 to -52 dBFS, 0.83 to 0.97. The same clips converted: 0.00 to 0.01. The
  macOS "Whisper" voice: 0.00. Threshold 0.2.
- Sanity check with the stock models through the app binary (`--transcribe-file --json --gate`;
  one process at a time; clips made with `say -o` and `afconvert`, never played). Words of the
  sentence recovered in order, of 124 over 6 clips:

  | Condition | 1.7B original | 1.7B converted | 0.6B original | 0.6B converted |
  | --- | --- | --- | --- | --- |
  | Clean | 123 | 124 | 124 | 124 |
  | -42 dBFS, room tone -60, hum -66 | 124 | 124 | 124 | 124 |
  | -48 dBFS, broadband noise 8 dB under the speech | 108 | 88 | 109 | 89 |
  | same, strongest setting of every range | | 66 | | 66 |

  Converted speech is not garbage: clean and moderately quiet it loses nothing (synthetic voices
  speaking predictable sentences), and under noise it loses about 1 word in 6 against 1 in 8 for
  the original. The errors are mostly a dropped start of the sentence. **The app's speech gate
  rejected 2 of the 6 converted clips in the noisy condition and none of the originals**: a
  whispered dictation can be cut before any model sees it. E6 should count gate rejections on
  whispered clips separately (scores run with `--gate`).

## Real whispered speech: every public corpus found

Hours are whispered speech only unless said. "Free" means fetched by URL with no account or
click-through.

| Corpus | Language | Whispered | Speech | Licence | Access | Usable for the owner's private model |
| --- | --- | --- | --- | --- | --- | --- |
| EARS (Richter et al. 2024) | en | 3.2 h, 107 speakers (1.5 h in 3 to 28 s clips) | read, 12 passages shared by all | CC BY-NC 4.0 | free: GitHub release zips (already in `prepare_corpora.py`) | yes |
| Expresso (Meta 2023) | en | 1.3 h read, 1.4 h improvised dialogue; 4 speakers | read has transcripts; improvised has none | CC BY-NC 4.0 | free: HF `ylacombe/expresso` (not gated, checked by API) and the textlesslib repo; a community copy with machine transcripts of the improvised part is gated | yes, read part; improvised only with machine transcripts |
| wSPIRE (IISc, Singhal et al. 2021) | en (Indian) | about 9 h of 18 h total (survey figure), 88 speakers, 5 devices recording the same utterances | read, MOCHA-TIMIT sentences | none stated | free: direct link on spire.ee.iisc.ac.in/src/wspire.php | probably: no licence is stated, so it is all rights reserved by default; private use only, at the owner's judgement |
| CHAINS (UCD, Cummins et al. 2006) | en (Irish, some UK and US) | 2.5 h, 36 speakers | read sentences and fables | BY-ND per a 2026 survey; not confirmed (the site did not answer) | free per the survey: 7-Zip archives on chains.ucd.ie | probably: no-derivatives terms allow private training, the model cannot be shared |
| CSTR NAM TIMIT Plus (Edinburgh) | en | 0.7 h, 1 speaker | read | not confirmed | CSTR downloads page | marginal (one speaker) |
| wTIMIT (NUS, 2005) | en (US and Singapore) | about 14 h of 29 h, 48 speakers | read, 450 TIMIT sentences | not stated | no public download found; by request to the authors | needs a request the owner would have to make |
| AISHELL6-Whisper (2025) | zh | 30 h, 167 speakers | read | CC BY-NC-SA 4.0 | HF `SMIIP-lab/AISHELL6-Whisper`, gated: application with an institutional email | needs a sign-up he likely cannot complete |
| MSP-AVW (UT Dallas) | en | audio-visual whisper | read and spontaneous | academic licence agreement | sign-up | needs a sign-up |
| UTVE I and II, CIAIR, iWhisper-Mandarin, Whi-spe, AV-Whisper, AVWD, Whisper40, WhispNJU | en, ja, zh, sr | under 1 to 45 h | mostly read | none public | not released, or on request | no |

Sources: Lin et al. (arxiv.org/abs/2311.05179); WhispSynth survey, Tan et al. 2026, Table 1
(arxiv.org/html/2603.14853v1); spire.ee.iisc.ac.in/src/wspire.php; speechbot.github.io/expresso
and huggingface.co/datasets/ylacombe/expresso; zutm.github.io/AISHELL6-Whisper and its HF card.

No public corpus has spontaneous whispering with verbatim transcripts. That is the gap
conversion fills.

## Proposed whispered share (whispering about 10% of hours)

For a mix of about 300 h (30 h whispered):

| Source | Hours | Target | Why |
| --- | --- | --- | --- |
| EARS whispered, train speakers | about 1.4 | transcript | free, 97 speakers |
| Expresso read whisper | about 1.3 | transcript | free, clean, 4 voices |
| wSPIRE whispered, one device channel, train speakers and sentences | about 1.5 to 2 | transcript | the most speakers; one channel only, so the same utterance is not counted five times |
| CHAINS whispered, train speakers | about 2 | transcript | if the site answers and the terms are as the survey says |
| Real total | about 6 | | everything usable without a sign-up |
| Converted AMI, Earnings-22 and ASCEND rewrite clips | about 24 | rewrite | rewrite targets in whispering; ASCEND gives whispered Mandarin and mixed speech |

Converted is about 4 times the real hours. Lin et al. saw too much converted speech hurt one
accent group, so E6 should check it before spending: train once with converted capped at 12 h and
once at 24 h (or score a checkpoint at each point) and compare on the held-out real whispering
below. If converted speech does not help real whispering, drop it to the cap that does.

Held out of training, as the whispered test set (speakers and, where texts repeat, sentences):

- EARS p098 to p107 (10 speakers, about 8 minutes in 3 to 28 s clips). Their texts are the 12
  passages every other speaker reads, so this set measures voices, not unseen words.
- wSPIRE: 8 speakers (4 female, 4 male) and MOCHA-TIMIT sentences 401 to 450, which no training
  speaker's clips may contain either. Unseen voices and unseen sentences: the cleanest test.
- CHAINS: 6 speakers.
- Expresso: none held out (4 speakers only).
- The owner's own whispered dictations, tagged by `eval/voicing.py`: the set that decides.

Converted clips are not test data: they come from training sessions and are not real whispering.

## Exact edits for the lead (after Run's lane merges)

1. `training/data/README.md`, "Order on the VM", after `prepare_corpora.py`:

   ```bash
   python3 training/data/whisperize.py --root $R --whisper-share 0.10 --apply   # wav_whisper/, whisper.jsonl; manifest rows marked
   ```

   and before `augment.py`, so converted clips also get noise and quiet levels. `augment.py` and
   `build_jsonl.py` read `audio` from the manifest, so they need no change.

2. `prepare_corpora.py`, the `whispered` flag on every row:

   ```python
   # Writer.add: new keyword argument
   def add(self, corpus, session, speaker, group, audio, kind, verbatim=None, language=None, whispered=False):
       ...
       row = {..., "parts": [str(u["id"]) for u in group], "whispered": bool(whispered)}

   # build_ears: the w.add call
   w.add("ears", "p%03d" % spk, "p%03d" % spk, [utt], audio, "clean", language="en", whispered=True)

   # validate_row: after the `need` loop
   if not isinstance(r.get("whispered", False), bool):
       raise ValueError("%s: whispered must be true or false" % r["id"])

   # summarise: add the field (rows from an older manifest may lack it)
   for field in ("corpus", "kind", "split", "language", "whispered"):
       groups = {}
       for r in rows:
           groups.setdefault(r.get(field, False) if field == "whispered" else r[field], []).append(r["duration"])
   ```

   `build_jsonl.py`, to carry the flag into every sample line and the stats:

   ```python
   # in build(), arm U line
   line = {"id": m["id"], "audio": audio, "text": u_text(m["verbatim"], target), "prompt": t["prompt"],
           "whispered": bool(m.get("whispered", False))}
   # arm R: r_line(...) then line["whispered"] = bool(m.get("whispered", False))
   # stats
   "whispered": share(lambda x: bool(x[0].get("whispered"))),
   ```

   Check first that `validate_u` and the training script accept an extra key (the official
   `qwen3_asr_sft.py` reads named fields; an unknown key should be ignored, not verified).

3. `prepare_corpora.py`, the held-out whispered test set, written in the eval test-set format so
   `eval/run_stock.py` and `eval/score.py` read it as they read the owner's export:

   ```python
   EARS_WHISPER_TEST = {"p%03d" % i for i in range(98, 108)}

   def write_whisper_test(root, rid, corpus, speaker, text, audio):
       d = os.path.join(root, "whisper_test")
       os.makedirs(os.path.join(d, "wav"), exist_ok=True)
       write_wav(os.path.join(d, "wav", rid + ".wav"), audio)
       with open(os.path.join(d, "manifest.jsonl"), "a", encoding="utf-8") as f:
           f.write(json.dumps({"id": rid, "corpus": corpus, "speaker": speaker, "corrected_text": text,
                               "reviewed": True, "terms": [], "wav": "wav/%s.wav" % rid,
                               "whispered": True}) + "\n")

   # build_ears, before the budget check:
   if "p%03d" % spk in EARS_WHISPER_TEST:
       write_whisper_test(w.root, "ears_p%03d_%s" % (spk, stem), "ears", "p%03d" % spk, text, audio)
       continue
   ```

   Clear `whisper_test/` at the start of a full run (it is appended to). Its target is the
   transcript, so it scores hearing, not rewriting: report word errors and strict pass on it,
   and the judged rate only on the owner's whispered dictations.

4. New parts (not written; each needs its layout checked on the VM first): `build_expresso` from
   HF `ylacombe/expresso` rows whose style is whisper (field names not checked), `build_wspire`
   (one device folder, `.lab` timing files, sentence text from MOCHA-TIMIT's list; test speakers
   and sentences 401 to 450 to `whisper_test`), `build_chains` (whispered archive; fable and
   sentence texts). All `kind = "clean"`, `whispered=True`, licences added to `LICENCES`.

5. Scoring: tag the owner's export once with `eval/voicing.py --testset`, then score whispered and
   voiced dictations as two runs of `score.py` over two test-set folders (or add a `--subset`
   option that reads the tags; not written).

## What is not verified

- Whether converted speech helps on real whispering for Qwen3-ASR. Lin et al. showed it for a
  small Conformer on wTIMIT; this recipe is a numpy approximation of theirs (no GFM-IAIF, no
  WORLD), and was only checked on synthetic voices. E6's first question.
- The tagger on real whispering, including the owner's: the threshold was set on synthetic voices,
  converted speech and generated signals. Breathy or half-voiced speech, and pitched room noise
  louder than the speech (a fan with a tone, music), could fool it. Spot-check 10 tagged
  dictations by hand before trusting the split.
- Speed on a Colab CPU (estimated from this Mac).
- wSPIRE's whispered hours and licence, CHAINS's licence and download (the site timed out),
  CSTR NAM TIMIT Plus's licence, Expresso's HF field names and whether the HF copy holds the
  improvised part, wTIMIT's distribution.
- That the training script ignores an extra `whispered` key in its JSONL lines.
