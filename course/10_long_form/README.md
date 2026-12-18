# 10 · Long-form audio, timestamps, alignment, diarization

## Concepts
- **Segmentation**: VAD → merge into ≤ 30 s segments (Whisper) or feed whole files to models with
  limited-context attention (FastConformer local attention, Granite/Qwen3-ASR long-form modes).
- **Chunk + stitch**: overlapping windows, then merge by timestamps or text overlap (LCS).
- **Timestamps**: CTC spikes, TDT durations, Whisper timestamp tokens (segment-level), cross-attention
  DTW (word-level, approximate), dedicated aligners (Qwen3-ForcedAligner, MMS / CTC forced alignment).
- **Forced alignment**: given audio + known text, find word times with Viterbi over a CTC model.
  Essential for subtitles, dataset cleaning (chapter 12) and long-form training data.
- **Diarization** (who spoke when): pyannote pipelines, NVIDIA Sortformer (end-to-end, streaming),
  and speaker-attributed ASR models (Granite Speech 4.1 Plus, VibeVoice-ASR).

## Lab (guided)
1. Take a 30-60 min Vietnamese podcast. Transcribe with `faster_whisper` + `vad_filter`, and with
   Parakeet/Qwen3-ASR long-form. Compare WER on a 5 min hand-checked slice and wall time.
2. Forced-align the reference text with a CTC model (`torchaudio`/`ctc-forced-aligner`) and cut it
   into utterances: you just built a training set.

## Exercises
1. Measure how chunk overlap (0, 1, 2, 5 s) changes stitching errors at boundaries.
2. Compute word timestamp error vs a forced-alignment reference for three systems.
