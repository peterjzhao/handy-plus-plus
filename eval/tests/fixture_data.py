"""The 32 approved pairs from docs/handy-plus/rewrite-samples.md as a test set.
Pairs 1 to 3 are invented stand-ins for the owner's own dictations.

"heard" is what was said (it becomes corrected_text); "pasted" is the
approved output. One edit: in item 3 the speech model's "collab" is fixed to
"Colab" in corrected_text, as a user correction in History would; raw_text
keeps "collab". Terms are invented screen words: the true term plus decoys.
"""

import json
import os

PAIRS = [
    (1, "When the overlay pops up, does it stay on top of every window, or just like the one I'm typing in? Like, how does that part work?",
     "When the overlay pops up, does it stay on top of every window or only the one I'm typing in? How does that part work?",
     [], "en"),
    (2, "Okay, so what's the plan for the settings migration, like the part where old keys get renamed right.",
     "What's the plan for the settings migration, the part where old keys get renamed?",
     [], "en"),
    (3, "I set up the Colab CLI earlier, which means you can like run the eval on an L4 I think, for, you know, maybe 2 hours or so. That should be plenty for this right.",
     "I set up the Colab CLI, so you can run the eval on an L4 for about 2 hours. That should be plenty for this, right?",
     ["Colab", "L4", "CLI", "A100"], "en"),
    (4, "um so can you go into the, uh, the settings page and like add a toggle for, for the context thing, the screen context, and make it default to on, actually no make it default to off",
     "Add a toggle for screen context to the settings page, off by default.",
     [], "en"),
    (5, "okay so the test is failing again, I think it's the clipboard one, the one with the one second timeout, can you just like run it by itself and see if it passes, and if it does then just, you know, leave it alone",
     "A test is failing again. I think it's the clipboard one with the 1-second timeout. Run it on its own, and if it passes, leave it alone.",
     ["clipboard"], "en"),
    (6, "so what I want is basically three things, first I want it to save every recording, second I want it to, um, keep the raw text and the final text, and then the third thing is, like, it should never delete anything automatically",
     "I want three things: save every recording, keep both the raw and final text, and never delete anything automatically.",
     [], "en"),
    (7, "can you check why the build is taking so long, like it used to take, I don't know, two minutes and now it's taking like ten",
     "Check why the build is so slow. It used to take about 2 minutes and now takes about 10.",
     [], "en"),
    (8, "don't push to origin, like ever, origin is the upstream repo, just commit locally on handy plus",
     "Never push to origin; it's the upstream repo. Just commit locally on handy-plus.",
     ["handy-plus", "origin", "upstream"], "en"),
    (9, "wait before you do that can you show me what the diff looks like, I want to see it first",
     "Before you do that, show me the diff.",
     [], "en"),
    (10, "so I ran it and it's still saying, uh, operation not permitted when it tries to read the documents folder, so I guess you can't do that, just skip that part",
     "I ran it and it still says \"Operation not permitted\" when it reads the Documents folder, so skip that part.",
     ["Operation not permitted", "Documents", "Downloads"], "en"),
    (11, "make the button blue, no wait, not blue, make it the same green as the save button, and get rid of the outline",
     "Make the button the same green as the Save button and remove the outline.",
     ["Save", "Cancel"], "en"),
    (12, "I don't want you to use the microphone right now because I'm in the library, so like, if you need to test audio just use the, uh, the say command with the output flag and don't play anything",
     "Don't use the microphone right now because I'm in the library. If you need to test audio, use the say command with the output flag and don't play anything.",
     [], "en"),
    (13, "bump the gain cap from thirty dB to like thirty five and set the, uh, min gain to twelve, and tell me what the test says",
     "Raise the gain cap from 30 dB to 35, set the minimum gain to 12, and tell me what the test says.",
     ["dB"], "en"),
    (14, "hey Jev, um, are you free to look at my PR sometime today, it's the one for the, the whisper gate, no rush though",
     "Hey Jev, can you look at my whisper gate PR sometime today? No rush.",
     ["Jev", "PR", "Jeff"], "en"),
    (15, "yeah so I'm gonna be like ten minutes late to the meeting, can you guys just start without me",
     "I'll be about 10 minutes late to the meeting. Start without me.",
     [], "en"),
    (16, "thanks for sending that over, I looked at it and I think it mostly looks good, the only thing is the, um, the pricing section, I feel like that's a little confusing",
     "Thanks for sending that. It mostly looks good; the only issue is the pricing section, which is a little confusing.",
     [], "en"),
    (17, "let's do Thursday at three, actually Friday works better for me, Friday at three thirty",
     "Let's do Friday at 3:30.",
     [], "en"),
    (18, "Ship the smaller model first and measure it.",
     "Ship the smaller model first and measure it.",
     [], "en"),
    (19, "What's the word error rate on the held-out set?",
     "What's the word error rate on the held-out set?",
     [], "en"),
    (20, "Rename the function to gate_recording and update the tests.",
     "Rename the function to gate_recording and update the tests.",
     ["gate_recording", "record_gate"], "en"),
    (21, "yeah, do that",
     "Yeah, do that.",
     [], "en"),
    (22, "I'm not sure if this is right but I think the VAD is dropping the first word, like, every time I start with a quiet word",
     "I'm not sure this is right, but I think the VAD drops the first word whenever I start with a quiet word.",
     ["VAD", "Silero"], "en"),
    (23, "should we use TEN VAD or just stick with Silero, I honestly don't know",
     "Should we use TEN VAD or stick with Silero? I don't know.",
     ["TEN VAD", "Silero"], "en"),
    (24, "run git status and then git log dash dash oneline dash five",
     "Run git status, then git log --oneline -5.",
     ["--oneline", "git"], "en"),
    (25, "the commit message should be, quote, fix colon handle empty recordings, end quote",
     "The commit message should be \"fix: handle empty recordings\".",
     [], "en"),
    (26, "那个，我觉得我们今天晚上，嗯，可以一起吃个饭吧，就是七点左右，你看行不行",
     "今晚七点左右一起吃饭，行吗？",
     [], "zh"),
    (27, "帮我看一下这个报错，就是它一直说找不到模型，然后我也不知道为什么",
     "帮我看一下这个报错：它一直说找不到模型，我不知道为什么。",
     [], "zh"),
    (28, "明天的会改到下午三点，不对，改到四点",
     "明天的会改到下午四点。",
     [], "zh"),
    (29, "帮我把这个 bug 修一下，然后，呃，push 到 main，哦不对，先开一个 PR",
     "帮我把这个 bug 修一下，然后开一个 PR。",
     ["PR", "main"], "zh"),
    (30, "这个 model 的 latency 有点高，大概要两秒，我们能不能试一下那个 Q4 的 quantization",
     "这个 model 的 latency 有点高，大概两秒。能不能试一下 Q4 的 quantization？",
     ["Q4", "Q8_0", "latency"], "zh"),
    (31, "so the thing is, 我妈妈 is visiting next week, so I, like, won't be around on Wednesday",
     "我妈妈 is visiting next week, so I won't be around on Wednesday.",
     [], "mixed"),
    (32, "",
     "",
     ["Jev"], "en"),
]

CLEAN_IDS = [18, 19, 20, 21]


def raw_text(item_id, heard):
    return heard.replace("Colab", "collab") if item_id == 3 else heard


def write_testset(folder, labels=True):
    """Writes manifest.jsonl (and labels.jsonl) to folder; returns the path."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for item_id, heard, _pasted, terms, lang in PAIRS:
            f.write(json.dumps({
                "id": item_id, "wav": "wav/%d.wav" % item_id, "timestamp": 1765000000 + item_id,
                "language": lang, "raw_text": raw_text(item_id, heard), "pasted_text": raw_text(item_id, heard),
                "corrected_text": heard, "reviewed": True, "terms": terms,
                "context": None, "gate": None,
            }, ensure_ascii=False) + "\n")
    if labels:
        with open(os.path.join(folder, "labels.jsonl"), "w", encoding="utf-8") as f:
            for item_id, *_ in PAIRS:
                f.write(json.dumps({"id": item_id, "clean": item_id in CLEAN_IDS}) + "\n")
    return folder


def write_outputs(path, mapping):
    with open(path, "w", encoding="utf-8") as f:
        for item_id, text in sorted(mapping.items()):
            f.write(json.dumps({"id": item_id, "output": text}, ensure_ascii=False) + "\n")
    return path


def approved():
    return {p[0]: p[2] for p in PAIRS}


def heard():
    return {p[0]: p[1] for p in PAIRS}
