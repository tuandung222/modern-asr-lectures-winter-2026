# 11 · Evaluation done right 🧪

**Code:** [`metrics/wer.py`](../../src/modern_asr/metrics/wer.py),
[`text/normalize.py`](../../src/modern_asr/text/normalize.py), [`bench/runner.py`](../../src/modern_asr/bench/runner.py)

## Concepts
- **WER** = (S + D + I) / N_ref, computed at **corpus level** (sum errors, then divide). Can exceed 100%.
  **CER** for languages without clear word boundaries or to see sub-word errors.
- **Normalization decides the number.** Compare models only under the same normalizer.
  - EN: the Open ASR Leaderboard uses Whisper's `EnglishTextNormalizer` (numbers, spellings, fillers).
  - VI: NFC Unicode + one tone-placement convention (`hòa` vs `hoà`, `thủy` vs `thuỷ`); see
    `normalize_vi`. Skipping this can add several WER points for no acoustic reason.
  - Numbers/dates: written ("15/3") vs spoken ("mười lăm tháng ba") forms. Either normalize both
    sides with TN/ITN or report both "raw" and "normalized" WER.
- **Speed**: RTFx = audio seconds / compute seconds (batch matters, report it). For streaming,
  report latency percentiles (p50/p90), not just RTF.
- **Statistics**: bootstrap over utterances for confidence intervals; with < ~1k utterances a 0.3
  WER-point gap is often noise.
- **Leaderboards**: Open ASR Leaderboard (English short-form + multilingual + long-form tracks,
  WER + RTFx). Its top spot changed several times in 2026; always check the date.

## Lab
```bash
masr datasets
masr bench -m whisper-tiny -d librispeech-test-clean --limit 200
masr bench -m whisper-large-v3-turbo -d fleurs-vi --limit 300
```
Results land in `runs/<model>__<dataset>.jsonl`: one line per utterance (ref, hyp, WER, timing)
plus a summary line. Diff two runs to find *which* utterances regressed.

## Exercises
1. Compute FLEURS-vi WER with and without `normalize_vi`. How big is the gap?
2. Add a 95% bootstrap CI to the summary.
3. Write `masr compare runs/a.jsonl runs/b.jsonl` that lists the 20 most-changed utterances.
