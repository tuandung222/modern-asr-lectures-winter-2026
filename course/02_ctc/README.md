# 02 · Connectionist Temporal Classification 🧪

**Code:** [`losses/ctc.py`](../../src/modern_asr/losses/ctc.py),
[`decoding/ctc.py`](../../src/modern_asr/decoding/ctc.py), [`labs/toy_ctc.py`](../../src/modern_asr/labs/toy_ctc.py)

## Concepts
- The problem: T acoustic frames, U output tokens, U ≤ T, **no frame-level alignment**.
- CTC adds a **blank** token and defines `p(y|x) = Σ over alignments a that collapse to y of Π p_t(a_t)`.
  Collapse = merge repeats, then drop blanks (`aa_a → aa`, `aaa → a`).
- The sum is computed by the **forward (α) recursion** on the extended sequence `_ y1 _ y2 … _`
  (length 2U+1). Skips between labels are allowed unless the two labels are equal: that's why
  "ll" in "hello" needs a blank between the l's.
- **Conditional independence**: outputs at each frame are independent given the encoder →
  fast, parallel, non-autoregressive, but no built-in language model (chapter 06 adds one).
- CTC outputs are **peaky**: mostly blank, with sharp label spikes. Useful for alignment
  (chapter 10) and for very fast greedy decoding.
- 2026 status: CTC heads are everywhere: Parakeet-CTC, hybrid TDT-CTC, auxiliary losses for
  AED and speech-LLM encoders, and CTC forced alignment.

## Lab: alignment-free learning on a laptop
```bash
masr toy-train --steps 400            # tiny Conformer-CTC on synthetic tone "speech", CPU
masr toy-train --steps 400 --own-ctc  # same, with our from-scratch loss (slower, same curve)
```
The model never sees where each symbol is, only the sequence. Watch the symbol error rate go to ~0.

`tests/test_ctc.py` checks our loss **and gradients** against `torch.nn.functional.ctc_loss`.

## Exercises
1. Print the frame-wise argmax of a trained toy model: where are the spikes relative to the tones?
2. Make `T < U` for one utterance. What does PyTorch return? What does ours return? Why?
3. Implement the β (backward) recursion and verify `α_t · β_t` sums to `p(y|x)` for every t.

## Read
Graves et al. 2006 · Hannun 2017, *Sequence Modeling with CTC* (distill.pub) — the best visual intro.
