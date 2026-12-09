# Handy++ experiments

A short public record of the experiments behind Handy++: what each one asked, how it was scored and
what came out. The style targets are in [rewrite-samples.md](rewrite-samples.md).

## Whispered speech

**Goal:** tell whispered speech from background noise, so whispers reach the model whole and empty
presses paste nothing.

**Metric:** on real recordings of a fixed script made in a real room: whispered sentences that
reach the model whole; presses with no speech that paste nothing; word error rate on the whispered
sentences (character error rate for Chinese).

**Bar (proposed):** 8 of 8 whispers whole, 4 of 4 empty presses give nothing, and fewer word errors
than build `1902a766` with Qwen3-ASR 0.6B. A sentence counts only after two independent
transcriptions by larger models agree on which sentence it is.

Script, one press per line, whispered: "Hey Jev, can you review my pull request before lunch?";
"Move the meeting to Thursday at three thirty."; "The Supabase migration failed on the staging
branch again."; "Add a retry with exponential backoff to the fetch call."; "I think we should ship
the smaller model first and measure it."; "今天晚上我们一起吃饭吧。"; "帮我把这个 bug 修一下，然后 push 到
main。"; "Remind me to call the dentist tomorrow morning."; then 4 presses of about three seconds
without speaking.

What the literature says (not re-checked here): Silero VAD scores most whispered audio as
non-speech, and dropping audio on its verdict multiplies the word error rate on whispers (arXiv
2611.16919); denoisers in front of strong speech models mostly make things worse (arXiv
2603.04710). Direction taken: on a held key, never drop a recording on a detector's verdict alone;
reject non-speech after recognition, not before it.

E1 (planned): which detector (Silero v6, Earshot, TEN VAD, the current Silero-or-energy gate)
keeps at least 90% of whispered windows and at most 5% of noise windows.

## One model for everything

**Goal:** one model that turns speech plus the words on screen into the text to paste, with no
separate cleanup step. It is Qwen3-ASR 1.7B, fine-tuned so that the audio and the on-screen terms
in its system message give a tightened restatement of what was meant, not a cleaned transcript.

Example of the chosen style (invented):

- Heard: "I set up the collab CLI earlier, which means you can like run the eval on an L4 I think,
  for, you know, maybe 2 hours or so."
- Light (rejected): "I set up the Colab CLI earlier, which means you can run the eval on an L4, I
  think, for maybe 2 hours or so."
- Heavier (chosen): "I set up the Colab CLI, so you can run the eval on an L4 for about 2 hours."

**Rewrite rules.** The 32 pairs in [rewrite-samples.md](rewrite-samples.md) are the style
reference for the teacher and the judge.

1. Say what the speaker meant in the fewest words that keep every fact. Drop fillers, false
   starts, repetition, and hedges that carry no information ("I believe", "or something", "kind
   of").
2. Apply spoken corrections and keep only the final version.
3. Keep every name, number, identifier, file name, command and technical term, spelled as on
   screen when it is on screen. Dictated code and commands stay literal.
4. Never drop a request, a question, a condition or a reason. Never add a fact, a greeting or
   politeness that was not said.
5. A question stays a question and an instruction stays an instruction, in the speaker's order.
6. Keep the speaker's voice: first person, plain and direct, contractions allowed, no formal
   register.
7. Keep uncertainty when it is the point of the sentence ("I'm not sure this works"); turn a vague
   quantity into "about N".
8. Numbers as digits. Plain sentences, no lists or headings.
9. Mandarin stays Mandarin and mixed stays mixed. Never translate.
10. No speech gives no text.

**Metric**, on the owner's own corrected dictations (exported with `handy --export-testset`, kept
private, never trained on; the first 200 reviewed are test only):

1. Judged paste-ready rate: a judge model gets what was said, the screen terms and the rules, and
   says whether the output keeps every fact, name, number, request and question, adds nothing and
   follows the rules. Two judge runs, with how much they differ.
2. Strict, no judge: every number and every rare term that was said is in the output; dictations
   with a dropped or invented fact, per 100.
3. Terms: the share of spoken rare on-screen terms spelled right; on-screen terms inserted that
   were not said, per 100 dictations.
4. Empty presses that paste anything.
5. Seconds from key release to paste.

**Bar (proposed):** paste-ready rate within 5 points of a two-step reference (stock 1.7B, then the
teacher's rewrite), with no more dropped or invented facts than it; better than stock 0.6B and 1.7B
on terms; nothing pasted on empty presses; under 1.5 s for a 15 s dictation.

**Decisions.** Output is always the rewrite, with no mode switch; the stock model stays installed
as the verbatim fallback. No public corpus has this style, so training targets are written by a
teacher model from verbatim transcripts under the rules. A training sample's system message is
exactly what the engine sends at run time. Each sample's term list mixes true terms, sound-alike
decoys and unrelated words, and sometimes leaves the true term out, so the model listens first.
Two arms are trained from the same data: **U**, Qwen3-ASR 1.7B fine-tuned end to end on audio and
terms; **R**, the stock recogniser followed by a small text rewriter (Qwen3.5 0.8B). Prior work
(AgenticASR, arXiv 2607.28175) found the recogniser-plus-rewriter route stronger than a direct
fine-tune trained for a different style.

**Next (E6, planned):** a full-size run with about 10% whispered speech, including spontaneous clips
converted to whispering with rewrite targets, the audio encoder trained in arm U, and whispered
clips scored separately.

## Results

| Question                                                   | Compared                                                                                                                                                         | Data                                                                                                       | Score                                                                                                                                                                                                                                                                                                                                                                                                                                      | Verdict                                                                                           | Commit                 |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- | ---------------------- |
| E2: training speed on an H100                              | Official script on Qwen3-ASR 1.7B, decoder only against everything trainable                                                                                     | 3 h of LibriSpeech dev-clean, 40-word prompts                                                              | Not measured: no H100 or A100 was available, only an L4 (23 GB). On the L4: the official script has a label-mask bug under left padding (shorter rows also train on prompt and audio placeholders; first-step loss 9.3 with it, 2.3 fixed); peak memory 19.5 GB at batch 4 decoder only, 21.0 GB at batch 2 everything; a checkpoint loads and transcribes; GGUF conversion runs (3.9 GB BF16); a detached job survives the client exiting | The pipeline works end to end; the label fix is required for every run                            | `9be9b704`, `0adb8c4c` |
| E2b: training speed on the L4                              | Qwen3-ASR 1.7B, label fix, bf16, batch 2: decoder only against everything trainable                                                                              | 3 h of LibriSpeech dev-clean (mean clip 7.4 s)                                                             | Decoder only: 36.4 audio hours per GPU-hour, 17.6 GB. Everything trainable: 28.6 per GPU-hour, 19.8 GB. Batch 4 ran out of memory on long clips. One epoch over 50 h: 1.4 to 1.7 L4-hours                                                                                                                                                                                                                                                  | The L4 is enough for the proof run and the full run                                               | `8e3e2295`, `f848f0e5` |
| E3: is stock 1.7B fast enough?                             | Qwen3-ASR 1.7B Q8_0 against 0.6B Q8_0 through the app's binary, 40 terms                                                                                         | 9 private dictations, 3 synthetic clips (5, 15, 27 s)                                                      | 15 s clip: 676 ms warm (10 runs, 672 to 693) against 356 ms; load 117 ms; GPU memory about 2.7 to 3.1 GB against 1.5 GB. Synthetic clips: 4 word errors of 139 against 13; listed terms right 14 of 16 against 11 of 16                                                                                                                                                                                                                    | Fast enough (bar 1.5 s); 1.7B stays the base for arm U                                            | none                   |
| E4: does offering a word make the model write it?          | Stock 0.6B Q8_0: each clip with its own terms, then with one word placed first                                                                                   | 18 private dictations (136 trials) and synthetic clips in 2 to 3 voices; 1,284 decodes; two identical runs | Not said: 0 of 212 written, 1 of 40 for near sounds. Said and wrong without help: 67 of 84 written (80%), 88% allowing one letter; Jev failed 4 of 6. Everyday word overwritten by a learned sound-alike: 3 of 58 exact, 7 of 58 with spelling variants                                                                                                                                                                                    | Safe as the test that an edit is not a rewording (under the 5% bar); misses about 1 real fix in 5 | none                   |
| E4b: does 1.7B take an offered word more often than 0.6B?  | Stock 1.7B Q8_0 against 0.6B Q8_0, E4's clips and scoring                                                                                                        | 434 decodes on 1.7B, plus Jev first against last on 7 clips per model                                      | Said and wrong without help: 86% against 82%. Jev: 3 pass, 3 fail, 1 already right, against 2, 4, 1. Everyday word overwritten: 2 of 60 against 3 of 58. With 15 unrelated terms, 0.6B wrote one into a whispered clip and 1.7B returned empty text                                                                                                                                                                                        | 1.7B is slightly better and does not fix Jev; the lasting answer is the fine-tune                 | none                   |
| E5: the proof run: do both arms train and load in the app? | Arm U: Qwen3-ASR 1.7B on teacher text (decoder only, batch 2 x grad_acc 8, one epoch). Arm R: Qwen3.5-0.8B rewriter over the stock recogniser's text (one epoch) | 25,914 training rows per arm (teacher rewrites, 0 rejected), 1,090 arm R dev rows                          | Arm U: 1,620 steps, train loss 10.46 to 2.18, peak 19.7 GB. Arm R: batch 16 ran out of memory; retried at batch 4 x grad_acc 8: 810 steps, train loss 0.77 to 0.14, dev loss 0.740 to 0.396, peak 15.4 GB. Both converted to GGUF (arm U 4.1 GB, arm R 1.5 GB BF16)                                                                                                                                                                        | Models produced and arm U loads in the app; the real score waits on the corrected dictations      | `75b2a57b`             |
