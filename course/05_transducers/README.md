# 05 · Transducers: RNN-T, pruned RNN-T, TDT 🧪

**Code:** [`losses/rnnt.py`](../../src/modern_asr/losses/rnnt.py) · **Tests:** `tests/test_rnnt.py`

## Concepts
- **RNN-T** (Graves 2012) = encoder (acoustics) + **predictor** (label history, a small LM) +
  **joint** network combining them into `p(k | t, u)`. Removes CTC's independence assumption while
  staying monotonic and streamable: the default for on-device and streaming ASR.
- **The lattice**: T × (U+1) grid; blank moves right in time, a label moves up in u. Loss = sum over
  all monotonic paths (α recursion, implemented in `rnnt_loss_single` and checked against brute force).
- **The memory wall**: joint output is (B, T, U+1, V). Fixes: fused loss kernels (warp-transducer,
  NeMo), function merging, **pruned RNN-T** (k2: a cheap "simple" joint picks a narrow band of u
  per t, then the full joint runs only there), stateless predictors (last 2 tokens only).
- **TDT** (Token-and-Duration Transducer, Xu et al. 2023): the joint also predicts *how many frames
  to skip*. Inference skips blanks in bulk → the reason Parakeet-TDT reaches RTFx in the thousands.
- **HAT / ILME**: factorize out the internal LM so an external LM can be fused cleanly (chapter 06).
- Greedy decoding: for each t, emit labels until blank (cap max symbols per frame).

## Lab
```bash
pytest tests/test_rnnt.py -v       # DP == brute-force enumeration; == torchaudio if installed
masr bench -m parakeet-tdt-0.6b-v3 -d librispeech-test-clean --limit 200   # needs [nemo] + GPU
```

## Exercises
1. Vectorize `rnnt_loss_single` along anti-diagonals (t + u = const) and time it.
2. Write greedy RNN-T decoding for a random joint; add a `max_symbols_per_frame` cap.
3. Explain from the lattice why TDT can't emit two labels on the same frame without duration 0.

## Read
Graves 2012 · Kuang et al. 2022 (pruned RNN-T) · Xu et al. 2023 (TDT) · Variani et al. 2020 (HAT).
