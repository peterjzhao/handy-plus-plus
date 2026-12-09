# Third-party notices

## Hex

Source: https://github.com/anomalyco/hex (`src/accessibility.rs`)

Adapted in:

- `src-tauri/src/context/collector_macos.rs` (Accessibility bindings, bounded
  attribute readers, text around the caret, window title, document names,
  web-area URL, `AXManualAccessibility` switch, secure-field skipping and the
  bounded visible-text walk)
- `src-tauri/src/context/collector.rs` (UTF-16 window slicing, caret range
  arithmetic, bounded text appending)

Licence:

```
MIT License

Copyright (c) 2026 Christopher Langton

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen3-ASR

Source: https://github.com/QwenLM/Qwen3-ASR (fine-tuning script, at commit `7c6daf7`)

Used in:

- `training/qwen3_asr_sft.py` (copied; a provenance comment added under the licence header)

Licence: Apache License 2.0, Copyright 2026 The Alibaba Qwen team. The file keeps its own licence
header; the full text is at https://www.apache.org/licenses/LICENSE-2.0.
