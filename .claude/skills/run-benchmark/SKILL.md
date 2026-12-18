---
name: run-benchmark
description: Benchmark ASR models in modern-asr (WER, CER, RTFx) on registered datasets and write a dated, reproducible report. Use when asked to compare, evaluate or benchmark speech recognition models.
---

# Run a benchmark

1. `uv run masr models` / `uv run masr datasets` to pick keys. Ad-hoc models: `<backend>:<model_id>`.
2. Pick a free GPU (`nvidia-smi`), set `CUDA_VISIBLE_DEVICES`, and run in the background for anything
   over a few minutes:
   `uv run masr bench -m <model> -d <dataset> --limit <n>` → `runs/<model>__<dataset>.jsonl`.
3. Compare models on the **same** dataset slice, normalizer and `--limit`; note batch size (1 here)
   and hardware, since RTFx depends on both.
4. Report in a markdown table: model, dataset, n, WER, CER, RTFx, GPU, date+time+timezone at the top.
   Mention normalization (EN: light normalizer, not Whisper's full EnglishTextNormalizer; VI: NFC + tone
   placement) and that small slices (< 1k utterances) have wide confidence intervals.
5. Look at the worst utterances in the JSONL before concluding anything; many "errors" are
   reference/normalization issues (numbers, names, tone placement).
6. Never commit `runs/` or audio.
