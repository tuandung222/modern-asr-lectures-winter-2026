# 03 · Encoders: Transformer → Conformer → FastConformer / Zipformer 🧪

**Code:** [`models/conformer.py`](../../src/modern_asr/models/conformer.py)

## Concepts
- **Subsampling.** Attention is O(T²); 10 ms frames are too many. Conv subsampling to 40 ms
  (4x, classic Conformer), 80 ms (8x, FastConformer / Parakeet / Canary), or multi-rate (Zipformer).
  The output frame rate bounds CTC (T ≥ U) and drives speed.
- **Conformer** (Gulati 2020): macaron FFN → self-attention (global context) → depthwise conv
  (local patterns) → FFN. Still the backbone of most production encoders in 2026.
- **FastConformer** (Rekesh 2023): 8x depthwise-separable subsampling, smaller kernels,
  limited-context attention for long audio: ~2.8x faster than Conformer at similar WER.
- **Zipformer** (Yao 2023, k2/icefall): U-Net-like stack at several frame rates, BiasNorm,
  SwooshR/L activations, ScaledAdam. Top accuracy/compute on CPU-class devices; behind sherpa-onnx.
- **Whisper encoder**: plain Transformer on fixed 30 s windows (that's why it pads everything).
- **Positional information**: relative positional encoding (Transformer-XL style) or RoPE in
  modern encoders; our toy uses absolute sinusoids for readability.
- **Streaming variants**: chunked attention masks + causal convolutions (see `chunk_attention_mask`
  and `ConformerCTC(chunk_size=...)`), trained so the model never peeks into future chunks.

## Lab
```bash
masr toy-train --steps 400 --chunk 4   # streaming-style encoder: compare error rate with full context
pytest tests/test_models.py -k causal   # proves outputs don't depend on future audio
```

## Exercises
1. Replace `nn.MultiheadAttention` with relative-position attention; does the toy model care?
2. Count FLOPs of subsampling 4x vs 8x for a 20 min recording.
3. Read the Zipformer paper's ablations: which component matters most?
