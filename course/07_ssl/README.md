# 07 · Self-supervised speech representations

## Concepts
- **Idea**: pre-train an encoder on unlabeled audio, fine-tune with CTC on a little labeled data.
  The reason a few hours of transcribed speech can work for low-resource languages.
- **wav2vec 2.0** (Baevski 2020): CNN on raw waveform → masked Transformer → contrastive loss against
  quantized targets. **HuBERT**: predict offline cluster ids (k-means on MFCC, then on features).
  **WavLM**: HuBERT + denoising + gated relative position, better for speaker/overlap tasks.
- **BEST-RQ** (Chiu 2022): targets from a *random* projection + random codebook. Simple, scales; used
  inside w2v-BERT 2.0 (Seamless) and many 2025-26 foundation encoders.
- **Multilingual**: XLS-R, MMS (1,100+ languages), w2v-BERT 2.0 (4.5M hours), Omnilingual ASR (Meta,
  1,600+ languages, 2025). Vietnamese benefits a lot from multilingual pre-training.
- **VietASR** (2025): 70k h unlabeled VI pre-training + 50 h labeled fine-tuning, reported to beat
  Whisper large-v3 on their real-world sets (self-reported).
- 2026 reality: SSL encoders mostly appear *inside* bigger systems (as speech-LLM encoders, as
  initialization for transducers). Fine-tuning them with CTC is still the cheapest strong VI baseline.

## Lab (guided, `[hf]` extra, 1 GPU)
1. Load `facebook/w2v-bert-2.0` (or `facebook/wav2vec2-xls-r-300m`) with a fresh CTC head whose
   vocabulary is Vietnamese characters (build it from `normalize_vi` output, keep diacritics!).
2. Fine-tune on a small VI set (FLEURS vi train, or VIVOS); freeze the feature encoder first.
3. Evaluate with `masr bench` after exporting the model; compare with PhoWhisper.

## Exercises
1. Character vs syllable vocabulary for Vietnamese CTC: size, WER, OOV behaviour.
2. How many labeled hours until fine-tuned w2v-BERT matches Whisper turbo on your domain?
