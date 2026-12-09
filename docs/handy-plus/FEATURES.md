# Feature map: Wispr Flow and other dictation apps against Handy++

What Wispr Flow and other dictation apps do as of 2026-12-09, whether Handy++ has it, and how it could be built here.
"Have it" is judged only from the project's notes, AGENTS.md and the settings struct in `src-tauri/src/settings.rs`; "unknown" means those files do not say.

How it could be built, in three kinds:

- **Model**: teach the fine-tuned speech model through its training examples (and the term list or a style tag in its prompt).
- **App**: ordinary app code (Rust or the frontend), no new model.
- **LLM**: needs a separate, bigger text model (the existing post-processing provider slot, local or cloud).

Marked **(unconfirmed)**: found only in Wispr's marketing or in a single source, with no help article or second source.

## Wispr Flow

| Feature | What it does and how it is triggered | Have it? | How we could build it |
| --- | --- | --- | --- |
| **Text formatting** | | | |
| Auto punctuation and capitals | Punctuation and capitals from pauses and tone, always on. | Yes (the model writes cleaned text) | Model |
| Spoken punctuation | Say "comma", "question mark", "colon", "em dash" and so on; a spoken mark beats the automatic one, and talking about a mark ("remove the comma") stays as words. | Unknown | Model: examples with spoken marks, and with marks being talked about |
| New line and new paragraph | Say "new line", "next line", "line break", "skip a line", "new paragraph". Works even with cleanup off. With cleanup on it also breaks paragraphs at topic changes. | Unknown | Model for the words; App could also turn a literal marker into a newline |
| Lists | Say "one ... two ..." or "first ... second ..."; Flow drops the counting words and lays out a list apart from the text around it. Rich lists on Mac, Windows and iPhone; "- " and "1." lines on Android. No spoken "bullet" command is documented. | Unknown (not in the notes) | Model: dictation-style examples with spoken sequences; App: choose rich or plain list by target app |
| Quote marks around words being mentioned | Noticed by the owner in use. Not in any Wispr help article found. **(unconfirmed)** | No; planned for E6 as always on | Model |
| Numbers, emails, emoji | No help article covers number style, spoken email addresses or emoji by voice. | Unknown (E5 rewrites use digits for counts) | Model for numbers and addresses; App for an emoji-name table |
| Filler removal | Drops "um", "uh" and pauses, always on. | Yes (model, plus `filler_word_removal_enabled`) | Model |
| Auto Cleanup levels | None, Light, Medium, High under Style; higher levels reword for brevity. One global level. Help articles disagree on the default (Light or Medium). Replaced Smart Formatting in April 2026. In July 2026 Wispr said too-aggressive cleanup had been its main accuracy problem. | Partly: one level now; a second "polished" level planned for E6 as a style tag | Model (style tag in prompt) |
| Undo AI edit | In History, "Undo AI edit" swaps the pasted text for the raw transcript, and back. Desktop. | Partly: `raw_text` and `final_text` are kept per dictation; no undo control is listed | App |
| **Spoken corrections and commands** | | | |
| Backtrack (take-backs) | "actually", "scratch that", "never mind", or just restating; Flow removes the whole abandoned attempt ("coffee at 2 actually 3" gives "coffee at 3") and keeps "I actually enjoyed it". | Partly: same-breath corrections only; full take-backs planned for E6. Only reaches within one 15 s chunk now. | Model |
| Command Mode | Hold Fn+Ctrl (Mac) and speak an instruction: with text selected it rewrites it (shorten, make bullets, translate); with nothing selected it drafts at the cursor; it can also open a web search in Perplexity. Off by default (Settings, Experimental), paid plans only, Mac and Windows. | No (nothing in settings for selection editing) | LLM, plus App to read the selection through Accessibility and replace it |
| "Hey Flow" prefix | With Command Mode on, a normal dictation that starts "Hey Flow" or "ask perplexity" runs as a command. | No | App to detect the prefix, LLM to run it |
| Transforms | Select text, press a shortcut (Opt+1 Polish, Opt+2 Prompt Engineer, up to 8 custom prompts with writing samples); the rewrite replaces the selection. Can also run automatically after every dictation. Beta, desktop. | Partly: post-processing prompts run on dictated text through a provider (`post_process_*`), on a separate hotkey; nothing for selected text | App plus LLM |
| Cancel and retry | Esc or X cancels; an Undo notice retries the last one; failed or cancelled dictations can be retried from History; History, Recover after quitting mid-dictation. | Partly: cancel exists (`--cancel`, bindings); every press is kept, History retry exists | App |
| **Tone and style** | | | |
| Styles per app category | Flow sorts the target app into Personal, Work, Email or Other and applies Formal, Casual, Very Casual (no capitals) or Excited. Casual drops the final full stop in chat apps. English only. Defaults to Formal everywhere on desktop. | No (no per-app setting) | Model learns the styles from a style tag; App picks the tag from the frontmost app |
| **Vocabulary** | | | |
| Personal dictionary | Add words by hand; also "Correct a misspelling" pairs that act as replacements. Bulk import from CSV or JSON (Experimental). | Yes (`custom_words`) | Already App plus Model prompt |
| Auto-learned words | Edits made right after a dictation add the corrected word to the dictionary ("auto-learn words"); a deleted word is never re-learned. Learned words are vocabulary only, not replacements. | Yes, and stricter (`learn_from_corrections`; checks the recording; replacement after the same fix twice) | Done |
| Snippets | Say a cue phrase and Flow pastes the saved text (a link, a FAQ answer); rich text kept on desktop since July 2026. | No | App |
| Shared team dictionary and snippets | Org or department-wide words and snippets. | No (single user; not needed) | App |
| **Context it reads** | | | |
| Context Awareness | At dictation, reads limited text from the app: on-screen text, conversation participants, recipient names, variable and file names in coding apps. Skips password, numeric and URL fields, banking apps. On by default, Mac and Windows. App name and website domain are always sent, even with it off. | Yes (`context_enabled`: one Accessibility snapshot at the press, terms into the prompt; `context_prose` off) | Done (App plus Model) |
| Screenshots | A separate opt-in, off by default: sends a screenshot during dictation to read names. | No (Accessibility only, by decision) | App (screenshot plus local OCR) for apps that expose nothing, such as Warp and Zed |
| Variable recognition in IDEs | Reads visible variable, function and class names in Cursor, Windsurf and VS Code. Needs VS Code's screen-reader mode switched on by the user. | Partly: screen terms are collected from any app; whether identifiers are written in code case is unknown | Model: examples where on-screen identifiers are spoken as words and written as `snake_case` or `camelCase` |
| File tagging | In Cursor and Windsurf chat panels, saying a filename (or "at" plus its name) attaches that file; in terminals it pastes `@filename`. | No | App (find the project folder, match spoken names to files) plus term list |
| **Languages** | | | |
| 100+ languages, auto-detect of 23 | Picks one language per dictation, not per word, so no switching mid-dictation; Hinglish is the only mixed option. Simplified Chinese unless Traditional is picked. Since Sept 2026 it offers to add a language it hears you speak. | Partly: `spoken_languages`, `language_detection`, `chinese_script`; mixed English and Mandarin is in the training mix (ASCEND) | Model |
| **Noise, whispering, speed** | | | |
| Whisper mode | Whispered speech is picked up. Only on the features page. **(unconfirmed)** | Partly: whisper-safe speech gate; not verified on a real whisper; E6 adds whispered training hours | Model plus App gate |
| Speech model | In-house model Canto (Sept 2026), Canto-2 (Nov 2026): hardest dictionary terms recognised rose from 41% to 69% by Wispr's own figure. Cloud only. | Own fine-tuned Qwen3-ASR, local | Model |
| Warn on silent mic | Warns at once when the microphone hears nothing (Oct 2026). | Unknown | App |
| Mic ranking and clamshell switching | Ranked mic list with fallback when unplugged; with the lid closed uses the top external mic. | Partly (`clamshell_microphone`, `selected_microphone`) | App |
| Length limit | 20 minutes per dictation on desktop, 5 on phones. | Unknown limit; saved WAV capped at 10 min | App |
| **Where it works** | | | |
| Any text field, Mac and Windows | Pastes into the focused field. | Yes (macOS is what is used) | Done |
| Coding terminals | Long dictations into Claude Code or Codex stay visible and editable; formatting is not applied there. | Unknown | App (per-app paste rule) |
| Hands-free and push-to-talk | Hold Fn, or Fn+Space or a double tap for hands-free; a mouse button can start dictation or send Enter. | Yes for hold and toggle (`shortcut_activation`); mouse buttons unknown | App |
| iPhone keyboard, Android bubble | Phone apps, with text replacements and sounds on iPhone. | No | Out of scope |
| **Privacy** | | | |
| Cloud processing | All dictation audio is processed in Wispr's cloud; no offline mode documented. | Better: all local | Done |
| Data controls | "Improve the model for everyone" (formerly Privacy Mode), Cloud Sync, local history kept normally, deleted after 24 h, or never. SOC 2 Type II, ISO 27001, HIPAA with a BAA. | Local only; recordings never auto-deleted by choice (training data) | App, if ever wanted |
| **History, notes, extras** | | | |
| History with audio playback | Last 14 days of audio playable on desktop. | Yes, and kept with raw text, final text and context | Done |
| Scratchpad | Rich-text notes window (Option+S), syncs with iPhone. | No | App (low value) |
| Notetaker | Records meetings without a bot (Zoom, Meet, Teams, Slack), summaries, Ask Wispr questions across meetings, MCP access for Claude and ChatGPT. Most 2026 releases are about this. | No | App plus LLM; separate product |
| Insights | Words per minute, totals, top apps, streak, a "Your Voice" profile. | No | App |
| Team features | Shared dictionary and snippets, admin portal, usage dashboards, leaderboard, audit logs. | No (not needed) | Skip |
| **Pricing** | Free: limited words a week (number no longer published since about Nov 2026; earlier reported as 2,000 a week on desktop). Pro about $12 a month yearly or $15 monthly; Growth $18; Enterprise custom. Command Mode needs a paid plan. | Free | |

## Features from other apps

| Feature | Where | What it does and how it is triggered | Have it? | How we could build it |
| --- | --- | --- | --- | --- |
| Mixed-language speech in one dictation | Typeless (claims it), Willow (claims switching mid-dictation) **(unconfirmed)** | Detects and writes English and another language in the same sentence. Wispr's own help says it does not. | Partly (in training data; not scored) | Model; score mixed clips separately |
| Selection and clipboard as context | Superwhisper Super mode | Uses the app's input-field text, the selected text, and anything copied in the 3 s before or during dictation. | Partly (field and screen text; clipboard and selection unknown) | App to collect, Model to use as terms |
| Code case from screen identifiers | Aqua Deep Context | One screenshot at the start; a spoken "canonical title" comes out as `canonical_title` because it is on screen. Off by default. | Partly (terms yes, case rewriting unknown) | Model |
| Spoken formatters for code | Talon | "snake hello world" gives `hello_world`; "camel", quoted string and other formatters; can be chained. | No | App (a small grammar run on the text before paste) or Model |
| Spelling mode and phonetic alphabet | Talon, macOS Voice Control | Spell a word letter by letter ("air bat cap", "Alfa Bravo") for passwords, URLs, odd names. | No | App |
| Swift code mode | macOS Voice Control | Speak Swift code as read aloud and get it formatted. | No | Model or LLM; low value |
| Correction list of alternatives | Dragon ("correct that", "choose 2"), Apple Dictation (blue underline on unsure words), Windows Voice Access | Shows the recogniser's other guesses for a word and lets you pick one by number or click. | No | App, if the engine exposes alternative outputs; or re-decode the span with the word offered (as the learn check already does) |
| Voice editing commands after the fact | Dragon, Voice Access, Voice Control | "select X", "delete that", "replace cat with dog", "capitalize X", "bold that", "undo that". | No | App for a fixed set; LLM for free-form |
| Read-only selection questions | Typeless | Select text you can't edit and ask for a summary, explanation or translation by voice. | No | LLM |
| Translate while speaking | Typeless, Superwhisper Pro (to English) | Speak one language, get another. | Partly (`translate_to_english`) | Model or LLM for other directions (English to Chinese) |
| "Send it" | Aqua Realtime Mode | Ending a dictation with "send it" removes the words, pastes and presses Enter (or Cmd+Enter). | Partly (`auto_submit` presses a key after every paste; no spoken trigger) | App (strip a trailing phrase, then the existing submit) |
| Words shown while speaking | Aqua Realtime, FluidVoice, Superwhisper | Live text in the overlay as you talk. | Partly (`overlay_style` Live; chunks decoded while talking) | App |
| Per-app prompts or modes | Superwhisper, VoiceInk Power Mode, MacWhisper Pro, FluidVoice | A mode or prompt is picked by the frontmost app (a coding prompt in the IDE, casual in WhatsApp). | No (one selected prompt) | App picks a style tag; Model or LLM applies it |
| Style learned from your writing | Willow, Typeless **(unconfirmed)** | Claims to learn tone and phrasing over time. | Partly (observed edits are saved as training pairs) | Model, via later training on his corrections |
| Typing while dictating | Apple Dictation (Apple silicon) | Keyboard and voice both work during one dictation. | Unknown | App |
| On-device cleanup model | Apple Dictation macOS 27, Windows fluid dictation, FluidVoice, VoiceInk local enhancement | A small local language model fixes punctuation, grammar and fillers with no cloud. | Yes (the speech model itself writes clean text) | Done |
| Voice notes to a Markdown journal | VoiceInk | Quick notes saved with a timestamp to a Markdown file. | No | App |
| Draw on screen while dictating | Aqua Pen (Nov 2026) | Draw on the screen while talking; a screenshot with the drawing is pasted. | No | App; low value |
| MCP, CLI and API for history | Aqua, Monologue, Wispr Notetaker | AI tools can read past dictations or meetings. | Partly (CLI `--transcribe-file`, `--export-testset`) | App |
| Text prediction from the screen | Cotypist | Inline grey suggestions as you type, accepted with Tab; learns your words; fully local; skips code editors by default. Not dictation. | No | LLM (small local model) plus App; separate project |
| Meeting transcription with speaker names | MacWhisper, Superwhisper, Aqua, Monologue | Records calls, labels speakers, recognises a named voice later (MacWhisper). | No | App plus diarization model; separate product |

## Top ten for the owner

Ranked by how much a heavy daily dictator who codes, writes messages and mixes English and Mandarin would notice it.

1. **Spoken take-backs** ("never mind", "scratch that", restating). He asked for it, he says it constantly, and it saves a manual delete every time. Model (E6).
2. **English and Mandarin in one sentence.** Wispr's own help says it picks one language per dictation, so this is where Handy++ can clearly beat it. Model; score mixed clips on their own.
3. **Code identifiers written in code case** (`canonical_title`, `ContextResponse`, backticks) when the name is on screen. Every coding dictation into Claude Code or a chat about code hits this. Model, using the screen terms already collected.
4. **Lists, paragraphs and quote marks from plain speech** ("first ... second ...", words being mentioned in quotes). He noticed both in Wispr; messages and prompts read wrong without them. Model (quotes already planned for E6).
5. **Style by app** (casual and no final full stop in chat, full sentences in email and docs, raw in terminals). The same dictation should look different in WeChat and in an email. App picks a style tag, Model applies it.
6. **Edit selected text by voice** (Command Mode, Transforms). The one big Wispr feature Handy++ lacks entirely; useful for "make this shorter" or "turn this into bullets". App plus LLM through the existing post-processing slot.
7. **File tagging in coding tools** (say a filename, get `@path/to/file`). Saves typing paths into Claude Code many times a day. App.
8. **Snippets** (say a cue, paste saved text). Cheap to build, used every day for links, sign-offs and prompts. App.
9. **"Send it" by voice.** Chat and agent prompts end with Enter; saying it beats reaching for the key, and `auto_submit` already presses keys. App.
10. **Undo cleanup for one dictation** (paste the raw transcript instead). A safety valve whenever the model rewords; `raw_text` is already stored. App.

Just below the ten: screenshot plus OCR for apps that expose no text (Warp, Zed); a list of alternatives for a misheard word; a silent-microphone warning.

## Sources (all read 2026-12-09)

- Wispr Flow features page, https://wisprflow.ai/features (undated).
- Wispr Flow "What's new", https://wisprflow.ai/whats-new (entries 2026-03-31 to 2026-12-08).
- Wispr help, Smart Formatting and Backtrack, https://docs.wisprflow.ai/articles/5373093536 (updated about 2026-12-09).
- Wispr help, Command Mode, https://docs.wisprflow.ai/articles/4816967992 (updated about 2026-11-22).
- Wispr help, Context Awareness, https://docs.wisprflow.ai/articles/4678293671 (updated about 2026-12-09).
- Wispr help, IDEs, https://docs.wisprflow.ai/articles/6434410694 (updated about 2026-11-21).
- Wispr help, Styles, https://docs.wisprflow.ai/articles/2368263928 (updated about 2026-11-18).
- Wispr help, Transforms, https://docs.wisprflow.ai/articles/8068950331 (updated about 2026-11-25).
- Wispr help, multiple languages, https://docs.wisprflow.ai/articles/3191899797 (updated about 2026-12-04).
- Wispr help, security overview, https://docs.wisprflow.ai/articles/3467817258 (updated about 2026-12-05).
- Wispr help, hands-free, https://docs.wisprflow.ai/articles/6391241694 (updated about 2026-12-09).
- Wispr help, dictionary, https://docs.wisprflow.ai/articles/4052411709 (undated); Auto Cleanup, https://wispr-knowledge-base.help.usepylon.com/articles/4136931124 (undated).
- Wispr pricing, https://wisprflow.ai/pricing, and pricingsaas.com news on the free-plan change (about 2026-11).
- Superwhisper, https://superwhisper.com and https://superwhisper.com/docs/modes/super (2026, undated).
- Aqua Voice, https://aquavoice.com and https://aquavoice.com/llms.txt (entries 2026-07 to 2026-11).
- Willow Voice, https://willowvoice.com (page dated 2026-12-09).
- Typeless, https://www.typeless.com (2026, undated).
- VoiceInk, https://tryvoiceink.com (2026, undated; website only).
- FluidVoice, review and docs summaries found by search (2026; website and reviews only, no code).
- Cotypist, https://cotypist.app (2026; linked review 2026-06-18).
- Monologue, https://www.monologue.to (undated).
- MacWhisper, 9to5mac.com 2026-09-23 and MacWhisper help on dictation (undated).
- Apple, Use Dictation on Mac (macOS 27 guide) and Voice Control commands (macOS 27 guide), support.apple.com.
- Microsoft, Voice Access edit text and Fluid dictation, support.microsoft.com (2025, undated pages).
- Dragon Professional "correct that", support.microsoft.com and nuance.com help (undated).
- Talon community formatters and dictation mode, wolfmanstout.github.io and tararoys.github.io (undated).
