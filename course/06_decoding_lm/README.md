# 06 · Decoding, language models & contextual biasing 🧪

**Code:** [`decoding/ctc.py`](../../src/modern_asr/decoding/ctc.py) · **Tests:** `tests/test_ctc.py`

## Concepts
- **Greedy vs beam**: greedy picks the best frame-wise path; prefix beam search sums over all paths
  of a prefix. `test_beam_beats_greedy_on_classic_example` shows greedy outputting "" while the
  most probable transcript is "a" (p = 0.64).
- **Shallow fusion**: `score = log p_am + λ log p_lm + β·|y|`. λ is the LM weight, β the length
  bonus that counters the LM's preference for short outputs. Tune both on a dev set.
- **n-gram LMs** (KenLM) remain cheap and effective for CTC, especially in-domain (VI: legal, medical,
  call-center). Word-level LMs need a lexicon or a word-boundary-aware scorer.
- **Contextual biasing / hotwords**: boost a list of phrases (names, product codes) during search:
  sherpa-onnx hotwords, NeMo GPU phrase boosting, Whisper prompts, speech-LLM text prompts (ch. 08).
- **Rescoring**: generate an n-best list, re-rank with a large LM (or an LLM) as a second pass.
- **Internal LM estimation** (ILME): subtract the AED/transducer's implicit LM before fusing an
  external one; matters for domain shift.

## Lab
```python
from modern_asr.decoding.ctc import prefix_beam_search

nbest = prefix_beam_search(log_probs, beam_size=16, lm=my_lm, lm_weight=0.4, length_bonus=1.0)
```
`lm` is any `(prefix_ids, next_id) -> log p` callable: plug in a character n-gram you train on the
toy alphabet, or a KenLM model for real text.

## Exercises
1. Train a character bigram on toy transcripts with a deliberate bias; show it fixes acoustic errors
   when the model is undertrained (`--steps 80`) and hurts when the bias is wrong.
2. Implement hotword boosting as a trie bonus inside `prefix_beam_search`.
3. Grid-search λ, β on a dev set and plot WER.
