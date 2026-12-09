# Teacher model on one L4, and what the data steps cost

Worker Data, 2026-12-08. Web research only: nothing here was run, downloaded or timed by us.
**Measured** means someone else measured it and the source is linked. **Estimate** means our
arithmetic, with the inputs shown.

## Recommendation

- **Teacher: Qwen3-30B-A3B-Instruct-2507, 4-bit AWQ (`cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit`),
  served by vLLM.** It is a mixture of experts with about 3.3B parameters active per token, so it
  decodes fast on the L4's low memory bandwidth. It is strong in English and Mandarin, has no
  thinking mode to turn off, uses ordinary attention (vLLM's prefix cache works, so the 20-example
  system prompt is computed once), and the weights are 18.09 GB, which leaves room for the KV
  cache.
- **Fallback: Qwen3.8-27B as `unsloth/Qwen3.8-27B-GGUF` `Qwen3.8-27B-UD-Q4_K_M.gguf` (16.56 GB),
  served by llama.cpp.** It is the newer and stronger dense model. Use it if the held-out check
  shows the primary dropping facts or translating. It is slower: every token reads all 27B
  weights. Thinking is on by default; `teacher.py` already sends `enable_thinking: false`.

Why not others (sizes from the Hugging Face API, 2026-12-08):

| Candidate | Why not on one L4 |
| --- | --- |
| Qwen4-35B-A3B | The Q4_K_M build is about 35 GB, too big |
| Qwen3.6-35B-A3B | The AWQ build is about 25 GB, too big |
| Qwen3.8-27B under vLLM (`RedHatAI/Qwen3.8-27B-INT4`, 19.45 GB, needs vLLM 0.17 or newer) | About 2 GB left for KV and DeltaNet state; prefix caching for hybrid models is less mature |
| Gemma 4 26B-A4B AWQ (`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`, 17.19 GB) | Fits and is fast, but its card does not single out Chinese; it emits an empty thought block that would need stripping |

## Serving

Put vLLM in its own virtual environment. The training environment pins `qwen-asr==0.0.6` and its
`transformers`, and vLLM brings its own torch.

```bash
uv venv /content/venv-vllm && . /content/venv-vllm/bin/activate
uv pip install vllm                         # wheel and its torch: about 3 to 4 GB to download (estimate)
setsid nohup vllm serve cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit --served-model-name teacher \
  --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --kv-cache-dtype fp8 >/content/logs/vllm.log 2>&1 </dev/null &
# when "Application startup complete" appears in the log:
python3 training/data/teacher.py --check-heldout --model teacher      # base URL defaults to 127.0.0.1:8000/v1
python3 training/data/teacher.py --in /content/data/mix/teacher_in.jsonl \
  --out /content/data/mix/rewrites.jsonl --model teacher --concurrency 32 --resume
```

- Download on the VM: about 18.1 GB of weights. vLLM and its torch are about 3 to 4 GB more
  (estimate).
- If AWQ Marlin MoE kernels fail on sm_89 with the installed vLLM, drop `--kv-cache-dtype fp8`
  first, then use the fallback.
- For the fallback, run `llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf -ngl 99 -c 16384 -np 8
  --jinja`, then `teacher.py --base-url http://127.0.0.1:8080/v1`. This needs a CUDA build of
  llama.cpp, about 10 minutes of compiling (estimate).

## Throughput

**Measured on an L4: nothing.** We found no published L4 numbers for either model.

What others measured on other cards:

- **Qwen3-30B-A3B on one H20 (96 GB, about 4.0 TB/s)**, from the Qwen speed benchmark
  (https://qwen.readthedocs.io/en/latest/getting_started/speed_benchmark.html):
  - Single stream under SGLang: 137 tok/s in BF16, 156 in FP8, and 31 in GPTQ-INT4 (a slow
    kernel).
  - These figures count prompt and output tokens together.
- **Qwen3.6-27B, Q4_K_M, on an RTX 3090 (936 GB/s):** 41 tok/s single stream, under llama.cpp
  (https://buttondown.com/insiderllm/archive/gemma-4-just-made-my-3090-three-times-faster/).
- **One vLLM figure on an L4:** a 7B model at 17 tok/s per user, at 1 request per second
  (https://www.runpod.io/articles/guides/best-gpu-for-llm-inference).

**Estimate for the L4 (300 GB/s, about 121 dense bf16 TFLOPS).**

Primary model:

- Single stream: each token reads about 3.3B × 0.5 bytes = 1.7 GB of weights. 300 / 1.7 gives
  about 175 tok/s at most, or 70 to 100 in practice.
- With 32 requests at once, most of the 128 experts are touched every step. That is about 15 GB
  read per step, so 300 / 15 = 20 steps/s, × 32 = about 640 tok/s at most.
- We plan on **200 tok/s** of aggregate output, the low end of the 200 to 400 we would guess.
- Prefill: 6.6 GFLOP per token at about 40 TFLOPS effective gives about 6,000 tok/s.

Fallback:

- About 14 GB read per token gives at most about 20 tok/s single stream. The 3090's 41 tok/s,
  scaled by bandwidth, gives about 13 tok/s.
- With 8 slots, about **60 to 100 tok/s** of aggregate output.

Measure before the big run: the held-out check prints the wall time per item. Read the
`Avg generation throughput` lines in vLLM's log during the first 1,000 items of the real run.

## Cost

L4 at **2.73 units per hour**: the rate this account was charged in E2 and E2b. Two third-party
pages give 1.71 and 1.94, so 2.73 is the conservative figure. Each step below adds VM setup if it
runs in a fresh session.

**Sizes behind the estimates (estimates):**

- Rewrite items: 42 h of the 50 h (AMI 25.5, Earnings-22 11.5, ASCEND 5). Clean and no-speech
  items never reach the teacher.
- Clip lengths: if the mean is 6 s, that is 25,200 requests. Mean 6 s is the shorter guess; it
  gives more requests.
- Words heard: 42 h × 3,600 s × 2.5 words/s = 378,000. That rate suits fast conversational
  speech; AMI is slower, so this leans high.
- Output tokens:
  - 378,000 words × 0.65 (the rewrite is shorter) × 1.35 tokens per word = 332,000.
  - Plus about 12 tokens of tags and end-of-turn per item: 25,200 × 12 = 302,000.
  - Plus 10% for the one retry `teacher.py` makes on an invalid reply.
  - Total: (332,000 + 302,000) × 1.1 = **697,000**.
- Prompt tokens:
  - The system prompt is about 1,700 tokens: 1,021 words and 107 Chinese characters, not run
    through a tokenizer.
  - With the prefix cache it is computed about once. The per-item part is about 70 tokens, so
    25,200 × 70 = 1.76M.
  - Without the cache: 25,200 × 1,770 = 44.6M.
- Setup per fresh session: vLLM install about 5 min, weights download about 5 min (18 GB at
  about 60 MB/s), load and CUDA graph capture about 5 min. Total about **0.25 h**.

| Step | Arithmetic | L4-hours | Units (× 2.73) |
| --- | --- | --- | --- |
| Held-out check (11 calls; item 32 makes none) | 0.25 h setup + under 1 min of calls | 0.27 | 0.74 |
| Rewrite 50 h of transcripts, primary | decode 697,000 / 200 tok/s = 3,485 s = 0.97 h; prefill 1.76M / 6,000 = 293 s = 0.08 h; setup shared with the check | 1.05 | 2.87 |
| (same, if the prefix cache is off) | + 44.6M / 6,000 tok/s = 7,433 s = 2.06 h | 3.11 | 8.49 |
| (same, on the fallback at 60 tok/s) | 697,000 / 60 = 11,617 s = 3.23 h; + prefill 1.76M at about 1,000 tok/s = 0.49 h; + 0.25 h setup | 3.97 | 10.84 |
| Arm U, one epoch, encoder frozen (E2b: 36.4 audio-h per GPU-h) | 50 / 36.4 = 1.37 h; × 1.2 for longer clips and padding than E2b's read speech = 1.65 h; + 0.25 h setup, load, 3 checkpoint saves | 1.90 | 5.19 |
| Arm U, one epoch, all trainable (E2b: 28.6) | 50 / 28.6 = 1.75 h; × 1.2 = 2.10 h; + 0.25 h | 2.35 | 6.42 |
| Arm R, part 1: stock recogniser over 50 h (estimate; E2b does not measure inference) | 1.7B bf16 at batch 32: about 60 decode steps × 25 ms + 0.5 s encoder = 2 s per 32 clips of 6 s, a real-time factor of 0.01 = 0.5 h; × 3 for transformers' generate overhead = 1.5 h; + 0.1 h load | 1.60 | 4.37 |
| Arm R, part 2: rewriter of about 1B, full fine-tune, one epoch (estimate; E2b does not apply to a text model) | 30,000 samples × 165 tokens = 4.95M tokens; 6 × 1e9 × 4.95M = 2.97e16 FLOP at 15 TFLOPS effective = 1,980 s = 0.55 h; + 0.2 h setup | 0.75 | 2.05 |
| Arm R, both parts | | 2.35 | 6.42 |

Not asked for, but needed:

- **Building the mix with `prepare_corpora.py`** (estimate). It downloads about 60 GB: AMI
  parquet about 12 GB, Earnings-22 chunked up to 24 GB, LibriTTS-R and ASCEND about 3 GB, MUSAN
  11 GB, EARS ranges about 6 GB. Then it decodes, resamples and writes 50 h in a single process.
  - On a GPU session: about 1 to 1.5 h, which is **2.7 to 4.1 units**.
  - On a CPU runtime: far cheaper, but the VM is wiped between sessions. Copy
    `/content/data/mix` (about 6 GB of WAV, plus about 2 GB of augmented copies) to Drive, or
    run every step in one session.
- **`augment.py`:** about 0.2 h.

**Total, one pass with the primary teacher and arm U encoder frozen** (estimate): check 0.74 +
rewrite 2.87 + arm U 5.19 + arm R 6.42 + building the mix on the L4 4.1 = **about 19.3 units**.

**Worst case**, with all the slow options:

- the prefix cache off
- arm U all trainable
- the fallback teacher, in place of the primary's 2.87

That gives 0.74 + 10.84 + 6.42 + 6.42 + 4.1 = **about 28.5 units**, against 597 units left.
