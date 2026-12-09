# eval

Scores dictation systems against the owner's corrected dictations (`handy --export-testset`). Python 3.9,
standard library only. The goal, rules and bar are in
[docs/handy-plus/EXPERIMENTS.md](../docs/handy-plus/EXPERIMENTS.md), "One model for everything".

## Run

```bash
# stock baseline: one run of the app's headless mode per dictation
python3 eval/run_stock.py TESTSET --binary PATH/TO/handy --model MODEL_ID --out stock.jsonl [--gate] [--no-terms] [--resume]

# strict checks only
python3 eval/score.py TESTSET --system stock=stock.jsonl --system armU=u.jsonl --out results/

# with the judge on an OpenAI-compatible endpoint
HANDY_JUDGE_BASE_URL=http://HOST:8000/v1 HANDY_JUDGE_MODEL=NAME [HANDY_JUDGE_API_KEY=...] \
  python3 eval/score.py TESTSET --system ... --out results/ --judge openai --judge-dir TESTSET-judge/

# with the judge answered by other agents: run, answer, run again (twice: rubrics, then answers)
python3 eval/score.py TESTSET --system ... --out results/ --judge file --judge-dir TESTSET-judge/

# tests
python3 -m unittest discover -s eval/tests
```

Keep one `--judge-dir` per test set: it holds the rubrics every system is graded on and the reply
cache that makes a rerun ask nothing new and print the same numbers. Exit codes: 0 done, 2 bad input,
3 judge requests waiting.

`run_stock.py` calls `handy --transcribe-file TESTSET/<wav> --model ID --json [--vocabulary-file F]
[--gate]`. F is the dictation's `terms`, one per line, whitespace collapsed (what `parse_vocabulary`
reads); a dictation with no terms gets no file. A failed run is written with `"error"` and empty
output; `--resume` reruns only those. `--gate` runs the app's speech gate first (exit 3 means no
speech, written as empty output); without it, empty presses reach the model, which is not what the
app does.

## Files

- `TESTSET/manifest.jsonl`: the export. Used: `id`, `corrected_text` (what was said; `""` means
  nothing was said), `reviewed`, `terms`, `wav`. Unreviewed rows and rows with null
  `corrected_text` are skipped.
- `TESTSET/labels.jsonl` (optional, by hand): `{"id", "clean": true}` for dictations already clean.
  If present it decides for every item. Otherwise the saved rubric decides (when judging), else a
  heuristic (no fillers, no correction marker, no repeated word, no hedges); the console says which.
  The heuristic disagrees with the labels on 2 of the 31 fixture dictations.
- Outputs file, one per system: `{"id", "output"}` per line; extra fields are kept out of scoring;
  `"error"` marks a failed run. A dictation with no line is scored as empty output.
- `OUT/items.jsonl`: one line per system and dictation: what was said, the output, every strict
  check, the rubric and each question's votes, with the judge's reason for each "no".
- `OUT/summary.json`: every number below, the intervals and the pairwise comparisons.
- `JUDGE_DIR/rubrics.jsonl`: one rubric per dictation. `replies.jsonl`: reply cache by request key.
  `exchange/requests.jsonl`: `{"key", "id", "body": {model, messages, temperature, seed,
  max_tokens}}`; answer each in `exchange/responses.jsonl` as `{"key", "content": "<reply text>"}`.

## Numbers

Rates are over all dictations unless said. Intervals are 95% percentile bootstrap over dictations
(2000 resamples, seed 12345, so they repeat exactly).

- **Judged paste-ready**: every rubric question passes. Nothing-said dictations pass only with empty
  output; a said dictation with empty output fails every question without a call.
- **Dropped or invented facts per 100**: dictations where a `content` question (a fact, name,
  number, request, question, condition or reason he said) or the `added` question fails.
- **Judged and strict**: paste-ready and strict pass together.
- **Run spread**: paste-ready of each judge run, max minus min, standard deviation; item agreement
  (share of dictations where all runs give the same verdict), Cohen's kappa for runs 1 and 2, and
  question agreement. Invalid judge replies are counted.
- **Term accuracy**: of the listed terms he said (outside a spoken correction), the share the output
  spells exactly as listed. Pooled over terms; interval by resampling dictations.
- **False insertions per 100**: listed terms he did not say that appear in the output, per 100
  dictations (empty presses included).
- **Empty-press failures**: nothing-said dictations with any non-blank output.
- **Strict pass**: output not empty when he spoke, no number missing, every said term spelled as
  listed, no false insertion, language kept, and, for clean dictations, the output equals what he
  said ignoring case, spaces and punctuation; empty output for an empty press.
- **Flags** (reported, not in strict pass): output identical to what he said when it needed a
  rewrite; unambiguous fillers left (um, uh, "like,", ", you know,", 嗯, 呃, 那个，); words taken back
  by a spoken correction still in the output; output longer than what he said; length ratio.
- **Paired comparison** for every two systems on the same dictations: the difference in judged
  paste-ready, dropped-or-invented rate and strict pass, a paired bootstrap interval, how many
  dictations only one system got right, and McNemar's exact p.

## The judge

Two steps, after AgenticASR (arXiv 2607.28175). Step one writes about 7 yes/no questions per
dictation from what he said, the screen terms, the ten rules and nine approved pairs, once, at
temperature 0, and saves them; every system answers the same questions. A rubric must have a
`content` question; the code adds the standard `added` and `language` questions (and `unchanged`
when the rubric calls the dictation clean) when missing; an invalid rubric is retried twice, then the
dictation is left out of the judged rates for every system and counted as unjudged. A rubric is rewritten only if what was said changes. Step two
asks one call per output for all its questions, `--votes` times per run (default 3) for `--runs`
runs (default 2), temperature 0.7, a fixed seed per run and vote. A question passes on a strict
majority of all votes; a tie fails. A vote whose reply cannot be read counts "no" on every question
it did not answer clearly. The prompts are `RUBRIC_SYSTEM` and `ANSWER_SYSTEM` in `judge.py`; change
their version strings when you change them. Identical outputs from two systems share replies.

## Choices made on the stricter reading (overrule freely)

- Missing output lines, failed runs and invalid judge replies all count against the system.
- Tie votes fail. Paste-ready needs every question, style included.
- A listed term counts as said when it appears in what was said ignoring case, spaces, hyphens,
  underscores and dots ("handy plus" for `handy-plus`, "dash dash oneline" for `--oneline`), and then
  must appear in the output exactly as listed: same case (a lower-case term may be capitalised at a
  sentence start), not inside a longer word. Insertions use the loose match, so "Silero" inside
  "Silero's" counts.
- Identifiers with digits (H100, Q4, Qwen3-ASR) count as numbers and must be kept; "H 100" is accepted.
- The pass-through check compares without case, spaces and punctuation, as the brief says.

## Spoken corrections

A correction marker after a clause boundary takes back the clause before it: ", actually", ", no
wait", ", no,", ", sorry", ", I mean", ", scratch that", ", or rather", ", make that", and
，不对 ，哦不对 ，我是说 ，说错了. In "let's do Thursday at three, actually Friday works better for me,
Friday at three thirty" the span "let's do Thursday at three" is taken back, so "three" is not
required; "three thirty" is. A taken-back number or term that the output still has, and that is not
also said outside the span, is flagged, not failed: the marker can misfire ("I had 5, actually
fixed them all" would take back 5). A marker without a boundary ("I actually think") is ignored.

## Numbers in detail

Digits, spelled English (to billions, "a hundred", "a dozen", "thirty-five", "one point five", "two
and a half"), Mandarin numerals (二十五, 两, 二零二六, 一万, 三点半, 下午四点), times ("three thirty", "3:30",
"half past" is not handled, "nine oh five", "3 pm" also matches 15:00), years ("twenty twenty six")
and percentages are reduced to values, so "like ten" and "about 10" match. Two adjacent number words
that could be a time or a year ("three thirty") are satisfied by 3:30, by 330, or by 3 and 30 both
present. Values are compared whatever the form: "fifty million dollars" matches "$50 million",
"50M" and "50,000,000"; "two point three billion" matches "$2.3B"; 五千万 matches "5000万"; "one dollar
twelve cents" matches "$1.12"; "eighty five cents" matches "$0.85"; "Q three" matches "Q3" and "Q 3";
a two-digit year after "fiscal", "fiscal year" or "FY" matches 25 or 2025. Not required: ordinals
(first, second, 第一) except after a month name; the spelled word "one" unless it is part of a longer
number or sits right before a unit ("one second", "one percent", "one dollar", "one pm"), since it is
usually a pronoun or determiner ("the clipboard one", "one more question"); a digit 1 always is;
Mandarin 一 unless before a unit (一分钟, 一天), since 一起, 一下 and 一个 are not quantities; 十分 (very),
千万, 万一.

## Language in detail

The output fails if it brings in a script that was not said, or has none of a script whose content
words were said. Fillers of the other language are not content (English um, uh, so, like, you know,
okay, well, I mean, right, yeah in a Mandarin line; 那个, 就是, 然后, 这个, 嗯, 啊, 呃, 哦, 对 in an English
line), and neither are numbers or the unit words that may become symbols (percent, dollars, cents,
百分之): digits are language-neutral. A sentence or more translated also fails on the share of each
script.

## What the strict checks cannot see

- Meaning. A fact kept with a different meaning, a request turned into a statement, a reversed
  condition, a reordered question: only the judge sees these.
- Facts that are not numbers or listed terms: names not on screen, places, file names said in words.
- Vague quantities (a couple, a few), fractions beyond "and a half", unit conversions (90 minutes vs
  1.5 hours), "half past", "quarter to".
- Self-corrections without a marker from the list, or with one inside a single clause ("Tuesday no
  Wednesday" with no comma); and corrections of a word rather than a clause.
- Partial translation inside a mixed sentence (one English word turned into Mandarin); the script
  check only catches a sentence or more.
- Common words in the term list: a listed "test" in the output when he said "tests" counts as an
  insertion.
- Whether the output is shorter for the right reasons; length is a flag only.

## The judge's blind spots

- It is a language model: it can miss a dropped clause or accept a paraphrase that shifts meaning.
  The run spread and agreement numbers say how much the verdict moves; read the failures in
  `items.jsonl` before trusting a small difference.
- Rubric quality bounds everything: a fact the rubric forgot is never checked. Rubrics are saved so
  a person can read and fix them; edit `rubrics.jsonl` and rerun.
- It sees what he said as corrected text, not audio, so it cannot judge mishearings that his
  correction did not fix.
