# Rewrite samples

These pin the style the model is trained to write. "Heard" is the dictation word for word. "Pasted" is
what the model should produce. All of the pairs are invented examples, written to cover the rules in
[EXPERIMENTS.md](EXPERIMENTS.md); the owner approved them as the target style.

## Questions to a coding agent

Pairs 1 to 3 are invented examples. They take the place of three real dictations that are kept
private, and like those they are left out of the teacher prompt and the held-out set.

1. Heard: When the overlay pops up, does it stay on top of every window, or just like the one I'm
   typing in? Like, how does that part work?
   Pasted: When the overlay pops up, does it stay on top of every window or only the one I'm typing
   in? How does that part work?

2. Heard: Okay, so what's the plan for the settings migration, like the part where old keys get
   renamed right.
   Pasted: What's the plan for the settings migration, the part where old keys get renamed?

3. Heard: I set up the collab CLI earlier, which means you can like run the eval on an L4 I think,
   for, you know, maybe 2 hours or so. That should be plenty for this right.
   Pasted: I set up the Colab CLI, so you can run the eval on an L4 for about 2 hours. That should be
   plenty for this, right?

## Instructions to a coding agent

4. Heard: um so can you go into the, uh, the settings page and like add a toggle for, for the context
   thing, the screen context, and make it default to on, actually no make it default to off
   Pasted: Add a toggle for screen context to the settings page, off by default.

5. Heard: okay so the test is failing again, I think it's the clipboard one, the one with the one
   second timeout, can you just like run it by itself and see if it passes, and if it does then
   just, you know, leave it alone
   Pasted: A test is failing again. I think it's the clipboard one with the 1-second timeout. Run it
   on its own, and if it passes, leave it alone.

6. Heard: so what I want is basically three things, first I want it to save every recording, second
   I want it to, um, keep the raw text and the final text, and then the third thing is, like, it
   should never delete anything automatically
   Pasted: I want three things: save every recording, keep both the raw and final text, and never
   delete anything automatically.

7. Heard: can you check why the build is taking so long, like it used to take, I don't know, two
   minutes and now it's taking like ten
   Pasted: Check why the build is so slow. It used to take about 2 minutes and now takes about 10.

8. Heard: don't push to origin, like ever, origin is the upstream repo, just commit locally on handy
   plus
   Pasted: Never push to origin; it's the upstream repo. Just commit locally on handy-plus.

9. Heard: wait before you do that can you show me what the diff looks like, I want to see it first
   Pasted: Before you do that, show me the diff.

10. Heard: so I ran it and it's still saying, uh, operation not permitted when it tries to read the
    documents folder, so I guess you can't do that, just skip that part
    Pasted: I ran it and it still says "Operation not permitted" when it reads the Documents folder,
    so skip that part.

11. Heard: make the button blue, no wait, not blue, make it the same green as the save button, and
    get rid of the outline
    Pasted: Make the button the same green as the Save button and remove the outline.

12. Heard: I don't want you to use the microphone right now because I'm in the library, so like, if
    you need to test audio just use the, uh, the say command with the output flag and don't play
    anything
    Pasted: Don't use the microphone right now because I'm in the library. If you need to test
    audio, use the say command with the output flag and don't play anything.

13. Heard: bump the gain cap from thirty dB to like thirty five and set the, uh, min gain to twelve,
    and tell me what the test says
    Pasted: Raise the gain cap from 30 dB to 35, set the minimum gain to 12, and tell me what the
    test says.

## Messages to people

14. Heard: hey Jev, um, are you free to look at my PR sometime today, it's the one for the, the
    whisper gate, no rush though
    Pasted: Hey Jev, can you look at my whisper gate PR sometime today? No rush.

15. Heard: yeah so I'm gonna be like ten minutes late to the meeting, can you guys just start without
    me
    Pasted: I'll be about 10 minutes late to the meeting. Start without me.

16. Heard: thanks for sending that over, I looked at it and I think it mostly looks good, the only
    thing is the, um, the pricing section, I feel like that's a little confusing
    Pasted: Thanks for sending that. It mostly looks good; the only issue is the pricing section,
    which is a little confusing.

17. Heard: let's do Thursday at three, actually Friday works better for me, Friday at three thirty
    Pasted: Let's do Friday at 3:30.

## Already clean: must come out unchanged

18. Heard: Ship the smaller model first and measure it.
    Pasted: Ship the smaller model first and measure it.

19. Heard: What's the word error rate on the held-out set?
    Pasted: What's the word error rate on the held-out set?

20. Heard: Rename the function to gate_recording and update the tests.
    Pasted: Rename the function to gate_recording and update the tests.

21. Heard: yeah, do that
    Pasted: Yeah, do that.

## Uncertainty that is the point: kept

22. Heard: I'm not sure if this is right but I think the VAD is dropping the first word, like, every
    time I start with a quiet word
    Pasted: I'm not sure this is right, but I think the VAD drops the first word whenever I start
    with a quiet word.

23. Heard: should we use TEN VAD or just stick with Silero, I honestly don't know
    Pasted: Should we use TEN VAD or stick with Silero? I don't know.

## Literal text: commands and quotes

24. Heard: run git status and then git log dash dash oneline dash five
    Pasted: Run git status, then git log --oneline -5.

25. Heard: the commit message should be, quote, fix colon handle empty recordings, end quote
    Pasted: The commit message should be "fix: handle empty recordings".

## Mandarin and mixed

26. Heard: 那个，我觉得我们今天晚上，嗯，可以一起吃个饭吧，就是七点左右，你看行不行
    Pasted: 今晚七点左右一起吃饭，行吗？

27. Heard: 帮我看一下这个报错，就是它一直说找不到模型，然后我也不知道为什么
    Pasted: 帮我看一下这个报错：它一直说找不到模型，我不知道为什么。

28. Heard: 明天的会改到下午三点，不对，改到四点
    Pasted: 明天的会改到下午四点。

29. Heard: 帮我把这个 bug 修一下，然后，呃，push 到 main，哦不对，先开一个 PR
    Pasted: 帮我把这个 bug 修一下，然后开一个 PR。

30. Heard: 这个 model 的 latency 有点高，大概要两秒，我们能不能试一下那个 Q4 的 quantization
    Pasted: 这个 model 的 latency 有点高，大概两秒。能不能试一下 Q4 的 quantization？

31. Heard: so the thing is, 我妈妈 is visiting next week, so I, like, won't be around on Wednesday
    Pasted: 我妈妈 is visiting next week, so I won't be around on Wednesday.

## Nothing said

32. Heard: (a held key with only room noise)
    Pasted: (nothing)
