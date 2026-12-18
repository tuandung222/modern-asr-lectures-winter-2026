# 01 · Audio & acoustic features 🧪

**Code:** [`src/modern_asr/audio/features.py`](../../src/modern_asr/audio/features.py),
[`audio/io.py`](../../src/modern_asr/audio/io.py) · **Tests:** `tests/test_features.py`

## Concepts
- **Sampling.** 16 kHz mono is the lingua franca (speech energy is mostly < 8 kHz = Nyquist).
  Resample with an anti-aliased polyphase filter, never by dropping samples.
- **STFT.** 25 ms window (`n_fft=400`), 10 ms hop (`hop=160`) → 100 frames/s. Hann window,
  reflect padding (`center=True`). `stft_naive` builds it from `unfold` + `rfft`; it equals `torch.stft`.
- **Mel filterbank.** Triangles equally spaced on the mel scale (Slaney: linear < 1 kHz, log above).
  80 bins for most models, 128 for Whisper large-v3.
- **Log compression.** `log(mel + eps)` (Kaldi-style) or Whisper's
  `log10 → clamp(max-8) → (x+4)/4`. Then mean/variance normalization (per utterance or global).
- **SpecAugment.** Mask random frequency bands and time spans during training: the single
  cheapest regularizer in ASR.
- **Why not raw waveform?** wav2vec 2.0 / w2v-BERT learn their own front-end (chapter 07); mels
  remain the default for supervised models because they're cheap and robust.

## Lab
```python
import torch
from modern_asr.audio import load_audio, log_mel

x = torch.from_numpy(load_audio("speech.wav"))
feats = log_mel(x, style="whisper")  # (80, frames), identical to WhisperFeatureExtractor
```
`pytest tests/test_features.py -m slow` proves the equality numerically.

## Exercises
1. Plot the 80 mel triangles; why are high-frequency ones wider?
2. Change `hop` to 20 ms. What happens to the CTC model of chapter 02 (hint: `T ≥ U` constraint)?
3. Implement time warping (the third SpecAugment policy) and measure its effect on the toy model.

## Read
Park et al. 2019, *SpecAugment* · Radford et al. 2022, *Whisper* (feature section).
