# 12 · Fine-tuning for Vietnamese

## Data (check licenses; most are research-only)
Common Voice vi, FLEURS vi, VIVOS, VLSP challenge sets, PhoASR / "Vietnamese ASR: A Revisit"
(Qualcomm, EACL 2026 Findings, a cleaned 500 h unified set), in-domain data you own.
See [docs/vietnamese.md](../../docs/vietnamese.md).

## Recipe that avoids the classic traps
1. **Normalize text once, consistently**: NFC, tone placement, casing/punctuation policy, numbers in
   spoken form for training (and ITN at inference if users want "15/3").
2. **Clean with a model**: transcribe the training set with a strong model, drop utterances whose
   WER vs the label is very high (wrong transcripts), forced-align long files (chapter 10).
3. **Pick the model family by the product**:
   - Whisper / PhoWhisper: full fine-tune or LoRA on the decoder; keep timestamps if needed.
   - Parakeet / FastConformer (NeMo): new SentencePiece tokenizer for VI (syllable-aware), fine-tune
     encoder + TDT/CTC heads; fastest at inference.
   - Qwen3-ASR / speech-LLMs: LoRA on the LLM (and optionally the adapter); best with context prompts.
   - Zipformer (icefall): train from scratch if you have > 1k hours; best on CPU/edge.
4. **Hold out by speaker and domain**, not random utterances.
5. **Watch for forgetting**: keep a slice of the original data or English in the mix.

## Lab (guided, 1 GPU, LoRA)
Fine-tune `whisper-large-v3-turbo` with LoRA (PEFT) on FLEURS-vi train for ~2k steps, then
`masr bench -m hf:<your-checkpoint> -d fleurs-vi`. Compare with PhoWhisper and Qwen3-ASR.

## Exercises
1. Train with and without tone-placement normalization of the labels; evaluate both ways.
2. How much in-domain data (30 min, 2 h, 10 h) closes the gap on your domain?
