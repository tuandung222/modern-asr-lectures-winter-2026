# Lecture 11 · Evaluation done right

> **Level** intermediate · **Time** ~2.5 h (reading + lab) ·
> **Prerequisites** Lecture 00, 04 · **Runtime** CPU · _Last updated: 2026-12-18 23:16 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/11_evaluation.ipynb)

**Code:** [`metrics/wer.py`](../../src/modern_asr/metrics/wer.py) ·
[`text/normalize.py`](../../src/modern_asr/text/normalize.py) ·
[`bench/runner.py`](../../src/modern_asr/bench/runner.py) ·
**Tests:** `tests/test_wer.py`, `tests/test_normalize.py`

## Learning objectives
- **Compute** WER and CER by hand with a Levenshtein alignment, and split the errors into
  substitutions, deletions and insertions.
- **Explain** why corpus WER is not the mean of per-utterance WERs, and which one papers report.
- **Normalize** English and Vietnamese text for scoring (case, punctuation, Unicode NFC, tone placement,
  numbers) and measure how much each step moves the number.
- **Measure** speed correctly: RTFx with its batch size and hardware, latency as percentiles.
- **Quantify** uncertainty with bootstrap confidence intervals and compare two systems with a paired bootstrap.
- **Audit** a leaderboard number: test set, normalizer, slice, date, contamination.

## 1. Motivation

Every claim in this course ("Parakeet is faster", "PhoWhisper is better on Vietnamese", "int8 costs
0.2 WER") is a measurement. ASR measurements are easy to get subtly wrong: two teams can run the same
model on the same audio and report numbers several points apart because they normalized text
differently, averaged differently, scored a different slice, or timed a different thing. Before
fine-tuning (Lecture 12) or quantizing (Lecture 13), we need an evaluation we trust and can defend:
the right formula, the right normalization, the right statistics, and per-utterance outputs anyone can
re-score.

## 2. WER and CER

Align the reference (N words) with the hypothesis using the minimum number of edits. With $S$
substitutions, $D$ deletions and $I$ insertions:

$$
\text{WER} = \frac{S + D + I}{N}, \qquad \text{CER} = \text{same on characters}.
$$

- WER can exceed 100% (insertions are unbounded: reference "a", hypothesis "x y z" gives 300%).
- $S + D + I$ is the Levenshtein distance and is unique; the split into $S/D/I$ is not: several
  alignments can tie, and the split depends on tie-breaking. Report totals; use the split only to read errors.
- **CER** is the natural metric for languages written without word boundaries and a useful companion
  elsewhere: it shows "almost right" words (a missing diacritic is one character, but one whole word).
- Alternatives such as MER and WIL (Morris et al., 2004) are bounded in [0, 1]; WER remains the
  standard for reporting.

The dynamic program: $d_{i,0} = i$, $d_{0,j} = j$,

$$
d_{i,j} = \min\big(d_{i-1,j-1} + [r_i \ne h_j],\; d_{i-1,j} + 1,\; d_{i,j-1} + 1\big),
$$

where the three terms are match/substitution, deletion (a reference word with no hypothesis word) and
insertion. $d_{n,m}$ is the edit distance; walking back from $(n, m)$ along the choices recovers the alignment.

#### Code walkthrough: `align()`

```python
# src/modern_asr/metrics/wer.py
for i in range(1, n + 1):
    ri, row, prev = ref[i - 1], d[i], d[i - 1]
    for j in range(1, m + 1):
        sub = prev[j - 1] + (ri != hyp[j - 1])
        row[j] = min(sub, prev[j] + 1, row[j - 1] + 1)

hits = subs = dels = ins = 0
i, j = n, m
while i > 0 or j > 0:
    if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
        if ref[i - 1] == hyp[j - 1]:
            hits += 1
        else:
            subs += 1
        i, j = i - 1, j - 1
    elif i > 0 and d[i][j] == d[i - 1][j] + 1:
        dels += 1
        i -= 1
    else:
        ins += 1
        j -= 1
return ErrorCounts(hits, subs, dels, ins)
```

- Plain Python lists, $O(nm)$ time and memory: fine for utterances; for hour-long transcripts align in
  segments (or use a banded DP).
- The backtrace prefers the diagonal, then deletion, then insertion: that is the tie-breaking rule
  that decides the $S/D/I$ split. `tests/test_wer.py` checks totals against `jiwer`.
- `ErrorCounts.rate` returns `errors / ref_len`, and for an empty reference returns 1.0 if there are
  insertions, else 0.0.

### 2.1 Corpus WER vs mean of utterance WERs

Over utterances $i$ with $e_i$ errors and $n_i$ reference words,

$$
\text{WER}_\text{corpus} = \frac{\sum_i e_i}{\sum_i n_i} = \sum_i \frac{n_i}{\sum_k n_k}\,\text{WER}_i ,
$$

a *length-weighted* mean. The plain mean $\frac{1}{U}\sum_i \text{WER}_i$ gives a two-word utterance the
same weight as a forty-word one, so short utterances (where one error is 50%) dominate it. Papers and
leaderboards report corpus WER; `wer(refs, hyps)` computes it by summing `ErrorCounts`:

```python
# src/modern_asr/metrics/wer.py
def word_counts(refs, hyps, normalizer: Normalizer | None = None) -> ErrorCounts:
    total = ErrorCounts()
    for r, h in _pairs(refs, hyps):
        if normalizer:
            r, h = normalizer(r), normalizer(h)
        total += align(r.split(), h.split())
    return total
```

## 3. Normalization decides the number

The reference says "Mr. Smith paid $25." and the model writes "mister smith paid twenty five dollars".
Is that five errors or zero? Only the normalizer decides. Rules: **the same normalizer for every system
you compare**, applied to both references and hypotheses, and stated in the report.

### 3.1 English
`normalize_en` lowercases, applies NFKC, unifies apostrophes and removes punctuation while keeping
in-word apostrophes ("don't"). It does *not* touch numbers, titles or spellings. Whisper's
`EnglishTextNormalizer` (Radford et al., 2022; used by the Open ASR Leaderboard, Srivastav et al., 2025)
also standardizes numbers and currencies, expands common abbreviations, maps British to American
spellings and removes filler words. In `transformers` it is available as the Whisper tokenizer's
`normalize()` method. Numbers produced with different normalizers are not comparable.

### 3.2 Vietnamese: Unicode form and tone placement
- **Unicode composition.** "ệ" can be one code point (NFC, U+1EC7) or "e" + combining circumflex +
  combining dot below (NFD). The strings look identical and compare unequal, so every accented word
  becomes a substitution. Normalize both sides to **NFC** (`normalize_vi` uses NFC; `normalize_en` uses
  NFKC, which also folds compatibility characters such as full-width letters).
- **Tone-mark placement.** In open syllables with *oa, oe, uy*, two conventions coexist: old style "hòa,
  khỏe, thủy" and new style "hoà, khoẻ, thuỷ". Both are correct Vietnamese; references and models
  disagree, so map both sides to one style. FLEURS Vietnamese transcriptions use the old style.
- **Numbers, dates, currency.** "15/3" vs "mười lăm tháng ba", "2,5 triệu" vs "hai phẩy năm triệu". Either
  apply TN/ITN (text normalization / inverse text normalization) to both sides, or report raw and
  normalized WER. `normalize_vi` does neither; it splits "15/3" into "15 3".
- **Never strip diacritics** to "simplify" scoring: tone marks distinguish words ("ma, má, mà, mả, mã, mạ").

#### Code walkthrough: `normalize_vi`

```python
# src/modern_asr/text/normalize.py
# new style (tone on 2nd vowel) -> old style (tone on 1st vowel), only in open syllables (word end)
_NEW_TO_OLD: dict[str, str] = {}
for i in range(5):
    _NEW_TO_OLD["o" + _TONED_A[i]] = _TONED_O[i] + "a"  # oà -> òa
    _NEW_TO_OLD["o" + _TONED_E[i]] = _TONED_O[i] + "e"  # oè -> òe
    _NEW_TO_OLD["u" + _TONED_Y[i]] = _TONED_U[i] + "y"  # uỳ -> ùy
_OLD_TO_NEW = {v: k for k, v in _NEW_TO_OLD.items()}


def _tone_regex(table: dict[str, str]) -> re.Pattern[str]:
    # (?<!q): "quý" keeps its tone on y in both styles ("qu" is a consonant cluster)
    return re.compile(r"(?<!q)(" + "|".join(table) + r")(?=\s|$)")


...


def normalize_vi(text: str, tone_style: Literal["old", "new"] = "old") -> str:
    # NFC (not NFKC) keeps Vietnamese letters intact; then unify tone placement.
    return normalize_vi_tone_placement(_basic(text, "NFC"), tone_style)
```

- 5 tones × 3 vowel pairs = 15 rewrite rules, applied only at the **end of a word** (`(?=\s|$)`):
  in closed syllables ("hoàng", "thuyết") the tone position is not ambiguous.
- The negative look-behind `(?<!q)` protects "quý", "quỳ": after *q*, *u* is part of the consonant.
- `_basic` applies NFC, lowercases, unifies apostrophes and turns punctuation into spaces, so
  `normalize_vi` = NFC + case + punctuation + tone placement.
- `tests/test_normalize.py` covers "Hoà bình" → "hòa bình", "quý" unchanged, NFD input, and the round trip
  to the new style.

## 4. Speed: RTFx and latency

$$
\text{RTFx} = \frac{\text{total audio seconds}}{\text{total compute seconds}} = \frac{1}{\text{RTF}} .
$$

RTFx depends on hardware, batch size, precision, decoding settings and the audio length distribution:
report all of them with the number. Batch size matters most: offline throughput benchmarks usually
batch many utterances, while `masr bench` decodes one utterance at a time (batch 1, closer to an online
service). For online systems, the user-facing quantity is per-request **latency**;
report its distribution (p50, p90, p99), because a mean hides the slow tail. For streaming, use the
latency definitions of Lecture 09.

```python
# src/modern_asr/backends/base.py
def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> Transcript:
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    t0 = time.perf_counter()
    out = self._run(audio, language)
    out.compute_seconds = time.perf_counter() - t0
    out.audio_seconds = audio.size / self.sample_rate
    return out
```

- Timing wraps only the model call (feature extraction + inference + decoding), not data loading.
- The first call includes warm-up (weight loading to the device, kernel selection); discard it or warm up
  before timing.
- On GPU, work is asynchronous; here the pipeline returns text (already on the CPU), so the measured time
  includes the GPU work.

## 5. Statistics: how sure are we?

A test set is a sample of utterances. Re-recording the same kind of data would give a different WER.
The **bootstrap** (Bisani & Ney, 2004) estimates that variability without assumptions about the error
distribution:

1. Treat utterances (not words: errors within an utterance are correlated) as the sampling unit.
2. Draw $B$ samples of $U$ utterances with replacement; for each compute $\sum e_i / \sum n_i$.
3. The 2.5% and 97.5% quantiles of the $B$ values form a 95% confidence interval.

**Comparing two systems** A and B on the same utterances: their errors are strongly correlated (hard
utterances are hard for both), so two separate CIs overlap even when B is consistently better. The
**paired bootstrap** resamples utterance indices once per draw and computes
$\Delta = \text{WER}_B - \text{WER}_A$ on that draw; if the 95% interval of $\Delta$ excludes 0, the
difference is unlikely to be resampling noise. Classical alternatives are the matched-pairs test and the
sign test over utterances (Gillick & Cox, 1989).

How many utterances? The interval width shrinks roughly like $1/\sqrt{U}$. A common rule of thumb is
that with fewer than ~1k utterances a 0.3 WER-point gap is often noise; the lab lets you check such
statements on your own data instead of trusting them.

## 6. Benchmarks, leaderboards and their traps

```python
# src/modern_asr/bench/runner.py
    with out_path.open("w", encoding="utf-8") as f:
        for utt in iter_dataset(spec, limit):
            out = backend.transcribe(utt.audio, language=spec.lang)
            wc = word_counts(utt.text, out.text, norm)
            words += wc
            chars += char_counts(utt.text, out.text, norm)
            audio_s += out.audio_seconds
            compute_s += out.compute_seconds
            n += 1
            f.write(
                json.dumps(
                    {
                        "id": utt.id,
                        "ref": utt.text,
                        "hyp": out.text,
                        "wer": wc.rate,
                        "audio_s": out.audio_seconds,
                        "compute_s": out.compute_seconds,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
```

- One JSON line per utterance with the **raw** reference and hypothesis: anyone can re-score with a
  different normalizer, recompute CIs, or diff two runs.
- Errors are accumulated as counts (`words += wc`), so the summary line holds the corpus WER/CER.
- `norm` is `normalize(text, spec.lang)`: the dataset's language picks the normalizer.
- `iter_dataset` streams from the Hub with `datasets` (`streaming=True`, audio decoded by the repo), so
  nothing but metadata is cached.

**Leaderboards.** The Open ASR Leaderboard (Srivastav et al., 2025) reports WER and RTFx on English
short-form sets, plus multilingual and long-form tracks, with a fixed normalizer and public evaluation
code; its ranking changed several times in 2026, so always read the date. ESB (Gandhi et al., 2022)
argued for evaluating one system across many domains instead of tuning per dataset. Traps to check
before trusting any table:

| Trap | What happens | Check |
|---|---|---|
| Different normalizer | numbers shift by points with identical outputs | same normalizer, stated |
| Different slice | "LibriSpeech" = test-clean, test-other, or a sorted subset? | full split, named |
| Sorted mirrors | `hf-audio/esb-datasets-test-only-sorted` is sorted longest-first: `--limit 30` = 30 longest | random or full split |
| Contamination | training data contains test audio or text (common for LibriSpeech, FLEURS sentences from Wikipedia) | model card, data statement |
| Self-reported numbers | different decoding settings, prompts, or LM | re-run with public code |
| Averaging | mean of utterance WERs vs corpus WER, mean over datasets weighted or not | formula stated |
| Speed without context | RTFx at batch 64 on an H100 vs batch 1 on a T4 | hardware, batch, precision |
| Stale ranking | leaderboards change monthly | date of the snapshot |

Szymański et al. (2020) and Likhomanenko et al. (2020) show how far benchmark WER can be from WER on
other, realistic data: always add a test set from your own domain.

## 7. Lab

Notebook: [`notebooks/11_evaluation.ipynb`](../../notebooks/11_evaluation.ipynb) (source:
[`notebooks/py/11_evaluation.py`](../../notebooks/py/11_evaluation.py)). CPU is enough. Downloads:
whisper-tiny (~150 MB) and whisper-base (~290 MB), about 60 streamed utterances.

1. **Step through `align()`**: print the DP table, an sclite-style REF/HYP/OPS alignment, and check the
   counts against `align()`.
2. **Corpus vs mean WER** on a toy example where they disagree by an order of magnitude.
3. **Normalization**: `normalize_en` vs Whisper's `EnglishTextNormalizer`; NFC vs NFD; old vs new tone
   placement; written vs spoken numbers.
4. **Benchmark**: `run_bench` with whisper-tiny on 30 utterances of `librispeech-test-clean` and 30 of
   `fleurs-vi`, plus whisper-base on the same FLEURS-vi utterances (and on LibriSpeech when a GPU is
   available); JSONL written to a temp dir.
5. **Read the JSONL**: recompute per-utterance S/D/I, reproduce the summary WER, list the worst
   utterances, compare corpus and mean WER; measure the WER effect of each Vietnamese normalization step on
   real model output.
6. **Speed**: RTFx and p50/p90/max latency per run.
7. **Bootstrap** a 95% CI for each run and see how its width shrinks with more utterances.
8. **Paired bootstrap** whisper-base vs whisper-tiny on FLEURS-vi; compare with two unpaired CIs.

CLI equivalents:

```bash
masr datasets
masr bench -m whisper-tiny -d librispeech-test-clean --limit 30 --out-dir runs
masr bench -m whisper-tiny -d fleurs-vi --limit 30 --out-dir runs
masr bench -m hf:openai/whisper-base -d fleurs-vi --limit 30 --out-dir runs
```

Results land in `runs/<model>__<dataset>.jsonl` (`/` and `:` in the model name become `_`).

For reference, one run of the notebook on a laptop CPU (2026-12-18, batch 1, ~3.5 min in total):

| Run | Corpus WER | 95% bootstrap CI | Notes |
|---|---|---|---|
| whisper-tiny, LibriSpeech test-clean (30 longest, mean 28.6 s) | 8.5% | 6.6-10.5% | RTFx ≈ 26 |
| whisper-tiny, FLEURS-vi (30) | 66.6% | 52.1-87.1% | raw (unnormalized) 75.4%; one looping hypothesis has 114 errors for 52 reference words |
| whisper-base, same FLEURS-vi utterances | 38.2% | 32.4-44.9% | RTFx ≈ 7 |

Paired bootstrap, base − tiny on FLEURS-vi: −28.4 points, 95% CI [−48.5, −15.0]; base has fewer errors
on 27 of 30 utterances. A second run on the same (busy) laptop gave identical WERs but RTFx values up
to 2× different: time on an idle machine and repeat. Earlier repo measurements for whisper-tiny on 20 utterances (CPU) were 8.4%
(LibriSpeech test-clean) and 72% (FLEURS-vi), see `configs/models.yaml`. Your numbers will differ; the
point is the width of the intervals.

## 8. Common pitfalls
- **Averaging per-utterance WER** and calling it WER. Detect: recompute `sum(errors) / sum(ref_words)`
  from the JSONL and compare with the summary.
- **Scoring with different normalizers** for different systems (or only normalizing one side). Detect:
  look for case/punctuation-only "errors" in the alignment.
- **NFD text** from some keyboards, file names or web pages. Detect: `unicodedata.is_normalized("NFC", s)`
  on references and hypotheses.
- **Using `--limit` on a sorted dataset** and reporting the number. Detect: plot utterance durations of
  your slice vs the full split.
- **Joining runs by `id`** when ids repeat (a FLEURS `id` identifies the sentence, and a sentence can be
  recorded by several speakers). Detect: `df.id.is_unique`; join on position + reference text.
- **Timing the first call** (includes model loading and kernel warm-up). Warm up first.
- **Declaring a winner from 30 utterances.** Put a paired-bootstrap CI on the difference.
- **Ignoring hallucinations.** One looping hypothesis can add hundreds of insertions; inspect the worst
  utterances by error count, not only the average.

## 9. Exercises
1. ★ Compute FLEURS-vi WER for the lab runs with and without `normalize_vi`. How big is the gap, and
   which step (case/punctuation, NFC, tone placement) contributes most?
   <details><summary>Hint</summary>Section 5 of the notebook already has the table; extend it with
   <code>tone_style="new"</code> applied to one side only.</details>
2. ★ Add a 95% bootstrap CI for **CER** to the summary of a run.
   <details><summary>Hint</summary>Use <code>char_counts</code> per utterance instead of
   <code>word_counts</code>; the sampling unit is still the utterance.</details>
3. ★★ Write `masr compare runs/a.jsonl runs/b.jsonl` that prints corpus WER of both runs, the paired
   bootstrap CI of the difference and the 20 utterances whose error count changed most.
   <details><summary>Hint</summary>Add a <code>typer</code> command in <code>cli.py</code>; reuse
   <code>load_run</code> and <code>paired_bootstrap</code> from the notebook; refuse to compare runs whose
   references differ.</details>
4. ★★ Implement a small Vietnamese number normalizer (digits → spoken syllables for 0-999,
   "dd/mm" dates, decimal comma) and report raw vs normalized WER on utterances containing digits.
   <details><summary>Hint</summary>Watch the special forms: "mười" vs "mươi", "một" vs "mốt", "năm" vs
   "lăm", "linh/lẻ" for a zero tens digit.</details>
5. ★★ Quantify the length bias of the sorted LibriSpeech mirror: benchmark the first 30 vs 30 utterances
   taken from further into the split, and compare WER and RTFx.
   <details><summary>Hint</summary>Iterate <code>iter_dataset</code> and skip; or download one parquet
   shard and sample rows at random.</details>
6. ★★★ Implement a sign test and a paired permutation test on per-utterance error differences and compare
   their p-values with the paired bootstrap on the same runs.
   <details><summary>Hint</summary>Permutation: randomly swap A/B labels per utterance (flip the sign of
   the difference) 10,000 times.</details>

## 10. Check your understanding
1. Reference "a b c d" (4 words), hypothesis "a x c d e". What are S, D, I and WER?
2. Utterance 1 has 2 words and 1 error; utterance 2 has 98 words and 1 error. Corpus WER? Mean utterance WER?
3. Why can two systems' separate 95% CIs overlap even though one is better on almost every utterance?
4. A model outputs "hoà" where the FLEURS reference says "hòa". What does `wer` report without and with `normalize_vi`?
5. Why is the utterance, not the word, the unit to resample in the bootstrap?

<details><summary>Answers</summary>

1. S = 1 (b→x), D = 0, I = 1 (e); WER = 2/4 = 50%.
2. Corpus: 2/100 = 2%. Mean of utterance WERs: (50% + 1.02%)/2 ≈ 25.5%.
3. Their errors are correlated across utterances; separate CIs include the shared difficulty variance,
   while the paired difference cancels it.
4. Without normalization one substitution (100% for that word); with `normalize_vi` both become "hòa" and
   the error disappears.
5. Errors inside an utterance are not independent (one acoustic problem causes several word errors);
   utterances are the (approximately) independent units of the test set.
</details>

## 11. Further reading
- ⭐ Bisani, M., Ney, H. (2004). *Bootstrap estimates for confidence intervals in ASR performance evaluation*. ICASSP 2004. https://doi.org/10.1109/ICASSP.2004.1326009
- ⭐ Srivastav, V., Zheng, S., Bezzam, E., Le Bihan, E., et al. (2025). *Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation*. arXiv. https://arxiv.org/abs/2510.06961 · leaderboard: https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- Gillick, L., Cox, S. J. (1989). *Some statistical issues in the comparison of speech recognition algorithms*. ICASSP 1989. https://doi.org/10.1109/ICASSP.1989.266481
- Morris, A. C., Maier, V., Green, P. (2004). *From WER and RIL to MER and WIL: improved evaluation measures for connected speech recognition*. Interspeech 2004. https://doi.org/10.21437/Interspeech.2004-668
- Gandhi, S., von Platen, P., Rush, A. M. (2022). *ESB: A Benchmark For Multi-Domain End-to-End Speech Recognition*. arXiv. https://arxiv.org/abs/2210.13352
- Szymański, P., Żelasko, P., Morzy, M., Szymczak, A., et al. (2020). *WER we are and WER we think we are*. Findings of EMNLP 2020. https://arxiv.org/abs/2010.03432
- Likhomanenko, T., Xu, Q., Pratap, V., Tomasello, P., et al. (2020). *Rethinking Evaluation in ASR: Are Our Models Robust Enough?* arXiv. https://arxiv.org/abs/2010.11745
- Radford, A., Kim, J. W., Xu, T., Brockman, G., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (text normalizer described in an appendix). ICML 2023. https://arxiv.org/abs/2212.04356
- Conneau, A., Ma, M., Khanuja, S., Zhang, Y., et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*. arXiv. https://arxiv.org/abs/2205.12446
- Le, T.-T., Nguyen, L. T., Nguyen, D. Q. (2024). *PhoWhisper: Automatic Speech Recognition for Vietnamese*. ICLR 2024 Tiny Papers. https://arxiv.org/abs/2406.02555
- Vietnamese benchmark checklist for this repo: [docs/vietnamese.md](../../docs/vietnamese.md)

## Vietnamese corner
- **Syllable WER.** Vietnamese is written with spaces between syllables, so "WER" here is a syllable error
  rate; lexical words ("Việt Nam", "điện thoại") span several syllables. Report CER alongside it.
- **Normalize like this, every time**: NFC → lowercase → punctuation removal → one tone-placement style
  (`normalize_vi`, old style by default, matching FLEURS). State it in the report.
- **Numbers**: decide written vs spoken form, apply it to both sides, or report both raw and normalized
  WER. FLEURS-vi references come from Wikipedia sentences and contain digits.
- **Per-dialect reporting**: Northern, Central and Southern speakers differ in tones and consonants; if
  your test set has speaker metadata, report WER per region and the CI for each.
- **Small models are not Vietnamese models.** whisper-tiny's 72% FLEURS-vi WER (repo measurement, 20
  utterances) mostly reflects model capacity; compare PhoWhisper, Whisper large-v3-turbo and Qwen3-ASR
  under the same protocol before drawing conclusions (checklist in [docs/vietnamese.md](../../docs/vietnamese.md)).

← [Lecture 10](../10_long_form/README.md) · [Course index](../README.md) · [Lecture 12](../12_finetuning_vi/README.md) →
