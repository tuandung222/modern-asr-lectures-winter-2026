# Lecture 12 · Fine-tuning for Vietnamese

> **Level** advanced · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 04, 11 (08 helps) · **Runtime** GPU (T4 is enough) · _Last updated: 2026-12-18 23:20 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/12_finetuning_vi.ipynb)

## Learning objectives
- **Choose** Vietnamese training data with its license, domain and speaker make-up in mind.
- **Define** one text-normalization policy and apply it identically to labels, references and hypotheses.
- **Clean** a training set with cheap heuristics and with a model, and explain what each catches.
- **Pick** a model family and an adaptation method (LoRA vs full fine-tune) for a given product.
- **Implement** a LoRA fine-tune of Whisper with a plain PyTorch loop, including Whisper's decoder prompt.
- **Evaluate** gains per speaker and domain, and measure forgetting on the original languages.

## 1. Motivation
Lecture 11 showed how to measure Vietnamese ASR fairly. The numbers are sobering for small
multilingual models: this repo measured `whisper-tiny` at about 72% WER on 20 FLEURS-vi utterances
(CPU), against 8.4% on 20 LibriSpeech test-clean utterances
([`configs/models.yaml`](../../src/modern_asr/configs/models.yaml),
[docs/LECTURE_STYLE.md](../../docs/LECTURE_STYLE.md)). Larger models and Vietnamese fine-tunes
(PhoWhisper, trained on 844 h of Vietnamese per its paper) do much better, but none of them has seen *your*
domain: call-centre audio, medical vocabulary, a Central accent, code-switched product names.

Fine-tuning is how you close that last gap. It is also where most Vietnamese projects lose weeks,
not to the optimizer but to data: inconsistent tone placement in labels, transcripts that do not
match the audio, test sets that share speakers with the training set, and models that get better on
Vietnamese while silently forgetting English. This lecture is a recipe that avoids those traps.

```mermaid
flowchart LR
  A[Collect data<br/>+ check licenses] --> B[Normalize text<br/>one policy]
  B --> C[Clean<br/>heuristics + model]
  C --> D[Split by speaker<br/>and domain]
  D --> E[Choose family<br/>+ LoRA/full]
  E --> F[Train]
  F --> G[Evaluate per slice<br/>+ forgetting]
  G -->|errors point to data| C
```

## 2. Data sources and licenses
Every dataset below has a license that decides what you may ship. Read the dataset card before
training, and record the license next to every checkpoint you produce.

| Set | What it is | License / access (verify on the card) |
|---|---|---|
| FLEURS `vi_vn` | read Wikipedia sentences, on the order of 10 h, train/validation/test split by sentence | CC-BY-4.0 |
| Common Voice vi | crowd-sourced read speech, many speakers, short clips | CC0 |
| VIVOS | ~15 h read speech | non-commercial / research use |
| VLSP ASR challenge sets | competition data | research agreements with VLSP |
| PhoASR / "Vietnamese ASR: A Revisit" (Qualcomm, EACL 2026 Findings) | cleaned, unified ~500 h set | see the release |
| Your own domain audio | the only data that matches your users | your consent and retention policy |

Practical consequences:
- **Read speech ≠ your product.** FLEURS, Common Voice and VIVOS are read aloud. Spontaneous speech
  (hesitations, restarts, overlapping talk) behaves differently; a few hours of in-domain audio
  usually beats tens of hours of read speech for the target domain.
- **Mixing licenses** gives a model whose most restrictive input decides how you can use it.
- **Personal data.** Recordings of real users are personal data. Get consent, keep a deletion path,
  and never put raw audio or transcripts into logs (lecture 14).

See [docs/vietnamese.md](../../docs/vietnamese.md) for the evaluation-side view of the same sets.

## 3. Text normalization policy
A model learns exactly the text form you train it on. Decide the policy **once**, write it down, and
apply it to training labels, evaluation references and model outputs.

| Decision | Options | Recommendation |
|---|---|---|
| Unicode form | NFC / NFD | NFC always (precomposed "ệ") |
| Tone placement | old "hòa, thủy" / new "hoà, thuỷ" | pick one; `normalize_vi` maps to old style by default |
| Case, punctuation | keep / drop | drop for a pure ASR model; keep only if the product shows them and the data has them consistently |
| Numbers, dates, currency | spoken "mười lăm tháng ba" / written "15/3" | spoken form in labels, then inverse text normalization (ITN) at inference if users want digits |
| Code-switching | "điện thoại iphone" / phonetic spelling | keep the English word in Latin script, lowercase |

Mixing the two tone-placement styles in labels teaches the model that "hoà" and "hòa" are both
right, and it will pick one at random; your WER then depends on which style the *references* use.
Lecture 11 showed this can move WER by several points for no acoustic reason.

### Code walkthrough: `normalize_vi`
```python
# src/modern_asr/text/normalize.py
def _basic(text: str, form: Literal["NFC", "NFKC"]) -> str:
    text = unicodedata.normalize(form, text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = _NON_WORD.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # quotes, not in-word apostrophes (don't, it's)
    return _WS.sub(" ", text).strip()


def normalize_vi(text: str, tone_style: Literal["old", "new"] = "old") -> str:
    # NFC (not NFKC) keeps Vietnamese letters intact; then unify tone placement.
    return normalize_vi_tone_placement(_basic(text, "NFC"), tone_style)
```
- `_basic` composes to NFC, lowercases and replaces punctuation with spaces. `\w` matches Vietnamese
  letters with diacritics, so no tone mark is ever stripped.
- `normalize_vi_tone_placement` rewrites only *open* syllables ending in `oa`, `oe`, `uy` (the
  regex requires a word boundary after the pair and excludes `qu`, because in "quý" the `u` belongs
  to the consonant). "hoàn" is untouched: in closed syllables both conventions agree.
- In the lab we call `normalize_vi` on the **training labels**, so the model is trained on the same
  form the scorer compares.

## 4. Cleaning the data with heuristics and a model
Public and in-house corpora contain transcripts that do not match their audio: wrong file pairing,
truncated recordings, text from a script the speaker did not follow. A model trained on them learns
to hallucinate. Two layers of defense:

**Cheap heuristics** (no model, seconds to run):
- Duration limits: drop clips longer than the model's window (30 s for Whisper) unless you segment
  them, and drop near-empty clips.
- Speaking rate: characters (or syllables) per second far from the corpus median signals a mismatch.
  Use a robust z-score $z = 0.6745\,(x - \tilde{x}) / \mathrm{MAD}$ with the median $\tilde{x}$ and the
  median absolute deviation, so outliers cannot inflate the spread and hide themselves.
- Character set: labels with digits, Latin-only words or symbols that your policy forbids.

**Model-based filtering** (the strong version):
1. Transcribe every training clip with the best model you can afford (for Vietnamese, e.g.
   PhoWhisper-large or a speech-LLM; see [docs/landscape-2026.md](../../docs/landscape-2026.md)).
2. Compute per-utterance WER/CER between that hypothesis and the label, after `normalize_vi`.
3. Drop (or send for review) clips above a threshold. Inspect a sample of the dropped ones before
   trusting the threshold: a strong model can also be *wrong* on rare names or dialects, and
   dropping those removes exactly the data you need.
4. For long recordings, forced-align the transcript and cut at aligned boundaries (lecture 10).

The lab implements the heuristic filter on FLEURS-vi; the model-based filter is exercise 3.

## 5. Choosing a model family
Pick by what the product needs at inference time, not by the leaderboard alone.

| Family | Examples | How to adapt for Vietnamese | Pick it when |
|---|---|---|---|
| AED (Whisper-style) | Whisper large-v3 / turbo, PhoWhisper | full fine-tune or LoRA; keep the multilingual tokenizer | you need punctuation-capable output, timestamps, many languages, a mature ecosystem |
| Transducer / CTC | Parakeet / FastConformer (NeMo), Zipformer (icefall) | new SentencePiece tokenizer for VI (syllable-aware), fine-tune encoder + TDT/CTC heads; train Zipformer from scratch with > 1k hours | latency, streaming and throughput matter most; CPU/edge deployment |
| Speech-LLM | Qwen3-ASR (VI listed on its card) | LoRA on the LLM, optionally on the audio adapter | best accuracy, context prompts (names, domain terms), long-form |

Lecture 04 covers Whisper, 05 transducers, 08 speech-LLMs; lecture 13 covers what each costs to run.

## 6. LoRA vs full fine-tuning
LoRA (Hu et al., 2021) freezes a pretrained weight $W_0 \in \mathbb{R}^{d \times k}$ and learns a
low-rank update:

$$ h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k). $$

$B$ starts at zero so training starts exactly at the pretrained model. Only $A, B$ get gradients
and optimizer state. On GPT-3 175B the paper reports 10,000× fewer trainable parameters and 3× less
GPU memory than full fine-tuning, with comparable quality on its benchmarks.

| | LoRA | Full fine-tune |
|---|---|---|
| Trainable params | ~0.5-5% of the model (depends on $r$ and target modules) | 100% |
| Optimizer memory | tiny | 2 Adam moments per parameter |
| Artifact | a few MB adapter; many adapters share one base | a full checkpoint per variant |
| Forgetting | lower by construction (base is frozen), not zero | higher; needs data mixing |
| Capacity | limited by $r$; may underfit large domain shifts | highest |
| Inference cost | zero after `merge_and_unload()` | zero |

Rules of thumb (no substitute for measuring): LoRA first; go to full fine-tuning when you have
hundreds of hours and LoRA plateaus, or when the tokenizer/vocabulary must change. QLoRA (Dettmers
et al., 2023) adds 4-bit storage of the frozen base, useful for multi-billion-parameter speech-LLMs on
a single GPU.

**Where to put adapters in Whisper.** The HF implementation names the attention projections
`q_proj`, `k_proj`, `v_proj`, `out_proj` and the MLP `fc1`, `fc2`, in both the encoder and the
decoder. The classic starting point is `q_proj` + `v_proj` everywhere (as in the LoRA paper);
adding the MLP layers increases capacity. Adapting only the decoder keeps acoustic features fixed
and is mostly a "language model" adaptation; adapting the encoder too helps with new accents and
channels.

## 7. Tokenizer considerations
Whisper's multilingual tokenizer is byte-level BPE trained mostly on non-Vietnamese text. Two
consequences:
- **Many tokens per syllable.** A Vietnamese syllable with diacritics often costs several byte-level
  tokens, so Vietnamese sequences are long (the lab prints the average label length). That makes
  decoding slower and the 448-token decoder limit easier to reach on long segments.
- **The decoder prompt is part of the label.** Whisper's decoder sees
  `<|startoftranscript|> <|vi|> <|transcribe|> <|notimestamps|>` before the text and must emit
  `<|endoftext|>` after it. Fine-tuning without the language token, or with the wrong one, trains a
  different task than the one you will run.

Teacher forcing for a sequence $y_0 \dots y_T$ (prompt + text + end) uses inputs $y_{0:T-1}$ and
targets $y_{1:T}$; the loss is

$$ \mathcal{L} = -\frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \log p_\theta(y_t \mid y_{<t}, \mathbf{X}), $$

where the mask $\mathcal{M}$ excludes padding and (in our lab) the forced prompt tokens. The lab
also prepends a space to the text, matching how Whisper's byte-level BPE saw the first word after
the prompt in pre-training.

Transducer/CTC models (NeMo, icefall) have no such legacy: you train a **new SentencePiece model on
Vietnamese text**. A syllable-aware vocabulary (most frequent syllables as whole tokens, rare ones
split) gives short sequences and fast decoding; changing the tokenizer means re-initializing the
output layer, so plan for more data and steps.

## 8. Evaluation by speaker and domain, and forgetting
**Split by speaker and by domain, never by random utterance.** If the same speaker appears in train
and test, WER measures how well the model memorized that voice. FLEURS splits by *sentence*; for
your own data, group by speaker (or by recording session) before splitting, and keep at least one
held-out domain to measure generalization.

**Report per slice.** One corpus WER hides the story. Keep per-utterance outputs (the `runs/*.jsonl`
files from `masr bench`) and aggregate by speaker, region (Northern / Central / Southern), domain and
duration. A fine-tune that helps Northern read speech and hurts Southern spontaneous speech is common.

**Watch for forgetting.** Fine-tuning on Vietnamese only can degrade English, code-switched words and
timestamp prediction. Measure on a fixed English slice (the lab uses LibriSpeech test-clean) before
and after. Remedies: mix a fraction of the original-language data into each batch, lower the learning
rate or rank, freeze more of the model, or keep separate adapters per language.

## 9. Code walkthrough: a training split from the evaluation registry
The registry ships only evaluation sets. The lab derives a training spec by changing one field:

```python
# notebooks/py/12_finetuning_vi.py
vi_test_spec = datasets()["fleurs-vi"]
vi_train_spec = dataclasses.replace(vi_test_spec, key="fleurs-vi-train", split="train")
train_raw = list(iter_dataset(vi_train_spec, limit=N_TRAIN))
```

`iter_dataset` streams the parquet branch and decodes audio itself:

```python
# src/modern_asr/bench/runner.py
ds = datasets.load_dataset(
    spec.path,
    spec.config,
    data_dir=spec.data_dir,
    split=spec.split,
    streaming=True,
    revision=spec.revision,
)
ds = ds.cast_column(spec.audio, datasets.Audio(decode=False))
for i, row in enumerate(ds):
    ...
    yield Utterance(id=str(row.get("id", i)), audio=load_audio(src), text=row[spec.text])
```
- `streaming=True` + `limit` means only the rows we need are fetched; nothing is written to disk
  except the Hub cache.
- `decode=False` hands us raw bytes, which `load_audio` turns into 16 kHz mono float32 (lecture 01).
- `spec.text` is `transcription` for FLEURS: lowercase, no punctuation, old tone style, as the
  registry comment notes.

## 10. Lab
The notebook [`notebooks/12_finetuning_vi.ipynb`](../../notebooks/12_finetuning_vi.ipynb)
(source: [`notebooks/py/12_finetuning_vi.py`](../../notebooks/py/12_finetuning_vi.py)):

1. **Data.** Streams 400 FLEURS-vi *train* utterances, 50 FLEURS-vi *test* utterances and 20
   LibriSpeech test-clean utterances (GPU); on CPU it uses 16 / 8 / 4.
2. **Clean.** Drops clips over 29.5 s and speaking-rate outliers (robust z-score > 3.5).
3. **Labels.** `normalize_vi` → `" " + text` → token ids with the Whisper prompt and end token;
   targets masked with `-100` on prompt and padding.
4. **Baseline.** Greedy decoding with `language="vi"` (and `"en"`), WER/CER via `modern_asr.metrics`.
5. **LoRA.** `LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])`
   on `openai/whisper-base` (GPU) or `openai/whisper-tiny` (CPU), wrapped by `get_peft_model`.
6. **Train.** Plain PyTorch: AdamW (lr 1e-3), linear warm-up/decay, fp16 autocast with gradient
   scaling on GPU, 3 epochs at batch 16 (≈ 75 steps). CPU runs 4 steps only.
7. **Evaluate.** VI WER/CER and EN WER before vs after.
8. **Save and reload.** `save_pretrained` writes the adapter; `PeftModel.from_pretrained` +
   `merge_and_unload()` rebuild a plain Whisper and check it reproduces the outputs.

Expected: the adapter is a few MB; the training loss falls within the first few dozen steps; total
runtime on a T4 is about 10-15 minutes, dominated by streaming the data. How much Vietnamese WER
drops (and English WER rises) **varies by run and has not been measured in this repo**; 50 test
utterances give wide error bars.

After saving a merged checkpoint (`merged.save_pretrained(dir)` + `processor.save_pretrained(dir)`):

```bash
masr bench -m hf:/path/to/whisper-base-vi -d fleurs-vi --limit 300
masr bench -m phowhisper-large -d fleurs-vi --limit 300          # strong VI baseline
masr bench -m hf:/path/to/whisper-base-vi -d librispeech-test-clean --limit 200   # forgetting
```

For a production-size run, the same loop scales to `openai/whisper-large-v3-turbo` with LoRA on one
GPU for a few thousand steps over the full FLEURS-vi train split plus your in-domain data; compare
the result with PhoWhisper and Qwen3-ASR on your own held-out speakers.

## 11. Common pitfalls
- **Different normalizers for labels and scoring.** Symptom: WER falls only after you also
  normalize hypotheses. Fix: one function (`normalize_vi`) everywhere.
- **Mixed tone-placement styles in labels.** Symptom: hypotheses alternate "hoà"/"hòa" for the same
  word. Detect by counting both forms in the training text.
- **Missing or wrong language token.** Symptom: the model drifts to another language or translates.
  Check the first label tokens with `tok.convert_ids_to_tokens(...)`.
- **Loss on padding.** Forgetting `-100` on padded targets teaches the model to emit endless
  `<|endoftext|>`; loss looks fine, decoding stops early.
- **Clips longer than 30 s.** Features are truncated, labels are not: the model learns to invent the
  missing text. Filter or segment.
- **Speaker overlap between train and test.** Symptom: excellent test WER, poor production WER.
  Split by speaker.
- **Judging by training loss.** Loss can fall while WER stalls (e.g. the model learns punctuation you
  later strip). Evaluate WER on held-out data at checkpoints.
- **fp16 overflow.** NaN loss on T4 without gradient scaling; keep `GradScaler` or use bf16 on
  Ampere/Hopper GPUs.
- **Forgetting unnoticed.** Always keep an English (or code-switched) slice in the evaluation.

## 12. Exercises
1. ★ Train twice: labels normalized with `tone_style="old"` and with `"new"`. Evaluate both with
   each style. What changes, and why does the scorer's style matter more than the training style?
   <details><summary>Hint</summary>`normalize_vi(text, tone_style="new")`. If the reference and the
   hypothesis are normalized the same way at scoring time, only the model's consistency matters; mixed
   styles in training are what hurts.</details>
2. ★★ Add `k_proj`, `out_proj`, `fc1`, `fc2` to `target_modules`, then try LoRA on the decoder only
   (hint: module names contain `model.decoder`). Compare trainable parameters, VI WER and EN WER.
   <details><summary>Hint</summary>`target_modules` also accepts a regex string, e.g.
   `r".*decoder.*\.(q_proj|v_proj)"`.</details>
3. ★★ Implement model-based cleaning: transcribe the training subset with a stronger model
   (`load_backend("phowhisper-large")` or `whisper-large-v3-turbo`), drop clips with CER > 0.5, and
   retrain. Inspect five dropped clips by ear first.
   <details><summary>Hint</summary>Use `cer(ref, hyp, normalize_vi)` per utterance; keep the list of
   dropped ids so the experiment is reproducible.</details>
4. ★★ Fight forgetting: mix English *training* utterances (build a `DatasetSpec` for any English
   train split you can stream from the Hub; never the LibriSpeech *test* sets you evaluate on) into
   20% of each batch, with the `<|en|>` token in their prompt. Plot VI WER and EN WER for 0%, 10%, 20%.
   <details><summary>Hint</summary>`encode_label` needs a `language` argument that picks the
   language token; everything else in the loop stays the same.</details>
5. ★★★ How much in-domain data closes the gap? Record 30 min, 2 h and 10 h of your domain (with
   consent), split by speaker, and plot WER vs hours for LoRA on `whisper-large-v3-turbo`.
   <details><summary>Hint</summary>Keep the test speakers fixed across the three runs, and report
   n utterances and confidence intervals (lecture 11).</details>

## 13. Check your understanding
1. Why must the evaluation set be split by speaker rather than by random utterance?
2. What does `normalize_vi` do to "Hoà Bình." and to "hoàn thành"?
3. Why is $B$ initialized to zero in LoRA?
4. Which tokens of a Whisper training sequence should carry loss, and which should not?
5. Name two signs that a training transcript does not match its audio, and how to detect each.
6. When would you prefer a full fine-tune over LoRA?

<details><summary>Answers</summary>

1. Otherwise the model can memorize speaker-specific acoustics and the test WER overstates
   performance on new users; the same holds for domains.
2. "Hoà Bình." → "hòa bình" (lowercase, punctuation removed, open-syllable "oà" moved to old style
   "òa"). "hoàn thành" is unchanged: "hoàn" is a closed syllable, where both styles agree.
3. So that $\Delta W = BA = 0$ at the start: training begins exactly at the pretrained model and the
   adapter only moves it as far as the data asks.
4. The text tokens and `<|endoftext|>` carry loss; padding never does, and the forced prompt tokens
   (`<|vi|>`, `<|transcribe|>`, `<|notimestamps|>`) need not since they are always given at inference.
5. An implausible speaking rate (chars/s far from the median) and a high WER/CER against a strong
   model's transcription; also durations beyond the model window.
6. With hundreds of hours or more, when LoRA plateaus, when the domain shift is large (new channel,
   new acoustic conditions), or when the tokenizer or output layer must change.
</details>

## 14. Further reading
- ⭐ Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2021).
  *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- ⭐ Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2022). *Robust Speech
  Recognition via Large-Scale Weak Supervision*. ICML 2023. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- Le, T.-T., Nguyen, L. T., Nguyen, D. Q. (2024). *PhoWhisper: Automatic Speech Recognition for
  Vietnamese*. ICLR 2024 Tiny Papers. [arXiv:2406.02555](https://arxiv.org/abs/2406.02555)
- Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C.,
  Bapna, A. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*.
  IEEE SLT 2022. [arXiv:2205.12446](https://arxiv.org/abs/2205.12446)
- Ardila, R., et al. (2020). *Common Voice: A Massively-Multilingual Speech Corpus*. LREC 2020.
  [arXiv:1912.06670](https://arxiv.org/abs/1912.06670)
- Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of
  Quantized LLMs*. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS.
  [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)
- Hugging Face PEFT documentation (LoRA, `get_peft_model`, `PeftModel.from_pretrained`,
  `merge_and_unload`): https://huggingface.co/docs/peft

## Vietnamese corner
- **Tone placement is a data bug, not a model bug.** Check your corpus: count "hoà" vs "hòa",
  "thuỷ" vs "thủy", "khoẻ" vs "khỏe". If both appear, normalize labels before training.
- **Dialects.** Northern, Central and Southern Vietnamese differ in tones and consonant mergers
  (tr/ch, s/x, r/d/gi in some regions). Read-speech corpora skew towards some regions; collect
  metadata so you can report WER per region and spend data budget where the model is weakest.
- **Syllables vs words.** Vietnamese WER is computed on space-separated syllables; lexical words
  ("điện thoại") span several. A single wrong tone is one syllable error, so CER is a useful companion.
- **Numbers and code-switching.** Decide spoken vs written numbers before labelling, and keep English
  product names in Latin script. Both decisions must match between training labels and references.
- **Models.** PhoWhisper (VinAI) is the natural Whisper-family starting point for Vietnamese;
  Qwen3-ASR lists Vietnamese on its model card; Zipformer transducers suit CPU/edge. Benchmark each
  on your own held-out speakers with `masr bench`.

← [Lecture 11](../11_evaluation/README.md) · [Course index](../README.md) · [Lecture 13](../13_quantization/README.md) →
