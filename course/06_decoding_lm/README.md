# Lecture 06 · Decoding, language models & contextual biasing 🧪

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 02 (CTC, prefix beam search basics); log probabilities ·
> **Runtime** CPU · _Last updated: 2026-12-18 23:06 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/06_decoding_lm.ipynb)

**Code:** [`decoding/ctc.py`](../../src/modern_asr/decoding/ctc.py) · **Tests:**
[`tests/test_ctc.py`](../../tests/test_ctc.py) · **Lab:** [`notebooks/py/06_decoding_lm.py`](../../notebooks/py/06_decoding_lm.py)

## Learning objectives
- **Trace** CTC prefix beam search by hand, keeping the blank / non-blank probabilities
  ($p_b$, $p_{nb}$) of every prefix, and explain why it can beat greedy decoding.
- **Write** the shallow-fusion score $\log p_\text{AM} + \lambda \log p_\text{LM} + \beta |y|$ and
  explain what the length bonus β compensates for.
- **Build** a character n-gram LM, plug it into `prefix_beam_search`, and **tune** λ and β jointly
  on a dev set.
- **Compare** character vs word n-gram LMs, first-pass fusion vs n-best rescoring, and know when
  internal-LM estimation (ILME) matters.
- **Implement** hotword (contextual) biasing with a trie, and **measure** both recall of the
  hotwords and false alarms on audio that does not contain them.

## 1. Motivation
Lecture 02 trained a CTC model and decoded it two ways: greedy (best path) and prefix beam search.
On a well-trained model they mostly agree, and we said the real payoff of beam search comes later.
This is later.

A CTC acoustic model makes one strong assumption: given the audio, the output at each frame is
independent of the outputs at other frames. That is what makes it fast and parallel, and it is also
why it has only a weak sense of which *sequences* of tokens are plausible. Real errors look like
this: "their" vs "there", a rare surname spelled like a common word, a product code with one digit
wrong, a Vietnamese syllable with the right letters and the wrong tone. The acoustic evidence is
ambiguous; the context is not.

Decoding is where we add that context, at inference time, without retraining the acoustic model:
1. a **language model** (LM) trained on text, often much more text than we have transcribed audio,
   and often from the target domain (legal, medical, call-center);
2. **contextual biasing**: a short list of phrases that are likely *right now* (the names in this
   meeting, the products in this catalogue), which no static LM can know.

Both plug into the same search. The search itself (prefix beam search) is the subject of §2.

## 2. Prefix beam search, step by step

### 2.1 What we are searching for
For CTC, the probability of a label sequence $y$ sums over every alignment $a$ (a frame-level path
with blanks and repeats) that collapses to $y$:

$$p(y \mid x) = \sum_{a \in \mathcal B^{-1}(y)} \prod_{t=1}^{T} p_t(a_t \mid x).$$

Greedy decoding maximizes the single best alignment instead. When probability mass is spread over
many alignments of the same $y$, the two disagree. The classic case (also a unit test,
`test_beam_beats_greedy_on_classic_example`): two frames with $p(\_)=0.6$, $p(a)=0.4$. Greedy picks
`_ _` and outputs the empty string with probability 0.36, but `a_`, `_a` and `aa` all collapse to
`a`, for a total of $0.24 + 0.24 + 0.16 = 0.64$.

### 2.2 The bookkeeping: $p_b$ and $p_{nb}$
Prefix beam search walks through the frames once and keeps, for each candidate **prefix** (a
collapsed label sequence), two numbers:

- $p_b(\ell)$: total probability of all paths so far that collapse to $\ell$ and **end in blank**;
- $p_{nb}(\ell)$: total probability of those that **end in the last label of $\ell$**.

Why two numbers? Because the next frame means different things for the two kinds of paths. Suppose
the prefix is `a` and the next frame emits `a`:
- a path ending in `a` (non-blank) continues the *same* token: the prefix stays `a`;
- a path ending in blank starts a *new* token: the prefix becomes `aa`.

At frame $t$ with frame probabilities $p_t(\cdot)$, every prefix $\ell$ in the beam is extended
by every candidate symbol $k$:

| next symbol $k$ | update | meaning |
|---|---|---|
| blank | $p_b(\ell) \mathrel{+}= (p_b(\ell) + p_{nb}(\ell))\,p_t(\_)$ | prefix unchanged, now ends in blank |
| $k \neq$ last($\ell$) | $p_{nb}(\ell k) \mathrel{+}= (p_b(\ell) + p_{nb}(\ell))\,p_t(k)$ | a new token |
| $k =$ last($\ell$) | $p_{nb}(\ell k) \mathrel{+}= p_b(\ell)\,p_t(k)$ | a new, repeated token (needs the blank) |
| $k =$ last($\ell$) | $p_{nb}(\ell) \mathrel{+}= p_{nb}(\ell)\,p_t(k)$ | the same token continues |

(The right-hand sides use the values from frame $t-1$; the left-hand sides accumulate into a fresh
table for frame $t$.) After each frame, keep the `beam_size` prefixes with the highest score and
throw the rest away. The probability of a prefix is $p_b + p_{nb}$.

### 2.3 A worked example
Three identical frames over {blank, `a`, `b`} with $p(\_)=0.45$, $p(a)=0.40$, $p(b)=0.15$; beam 4.
Start: $p_b(\varnothing) = 1$.

| after frame | prefix | $p_b$ | $p_{nb}$ | how |
|---|---|---|---|---|
| 0 | ∅ | 0.450 | 0 | $1 \cdot 0.45$ |
| 0 | `a` | 0 | 0.400 | $1 \cdot 0.40$ |
| 0 | `b` | 0 | 0.150 | $1 \cdot 0.15$ |
| 1 | `a` | 0.180 | 0.340 | $p_b = 0.40 \cdot 0.45$; $p_{nb} = 0.45 \cdot 0.40$ (from ∅) $+ 0.40 \cdot 0.40$ (continue) |
| 1 | ∅ | 0.203 | 0 | $0.45 \cdot 0.45$ |
| 1 | `b` | 0.068 | 0.090 | |
| 1 | `ab` | 0 | 0.060 | $0.40 \cdot 0.15$ |
| 2 | `a` | 0.234 | 0.217 | total **0.451** |
| 2 | ∅ | 0.091 | 0 | the greedy output, $0.45^3$ |

Greedy outputs the empty string (each frame's argmax is blank). Beam search outputs `a` with
probability 0.451, the sum of six alignments (`a__ _a_ __a aa_ _aa aaa`). Note what `aa` would need:
`a _ a`, i.e. $p_b(\texttt a) \cdot 0.40 = 0.072$ at the last frame, which loses its place in the
beam. The notebook prints this table from an instrumented copy of the algorithm and checks it
against the repo implementation.

### 2.4 Code walkthrough: the search loop
The core of [`decoding/ctc.py`](../../src/modern_asr/decoding/ctc.py) was walked through in
[Lecture 02 §7.2](../02_ctc/README.md); here are the parts that matter for this lecture. Everything is
in log space, and the scores of a prefix live in two places:

```python
# src/modern_asr/decoding/ctc.py
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg)}
    lm_cache: dict[tuple[int, ...], float] = {(): 0.0}

    def total(prefix: tuple[int, ...], pb: float, pnb: float) -> float:
        return _lse(pb, pnb) + lm_weight * lm_cache[prefix] + length_bonus * len(prefix)

    for t in range(lp.shape[0]):
        frame = lp[t]
        candidates = np.argsort(frame)[::-1][:token_prune]
```

- `beams` holds $(\log p_b, \log p_{nb})$ per prefix: purely **acoustic** quantities.
- `lm_cache` holds $\log p_\text{LM}(\text{prefix})$, accumulated token by token.
- `total` is the **ranking** score used for pruning and for the final n-best list. The LM and the
  length bonus never enter `beams`; they only decide which prefixes survive. This keeps the
  acoustic sums exact for the prefixes that survive.
- `token_prune` expands only the top symbols of each frame (20 by default): with a large
  vocabulary (BPE, Vietnamese syllables) this is what keeps the search affordable.

The LM is queried exactly once per new prefix:

```python
# src/modern_asr/decoding/ctc.py
                last = prefix[-1] if prefix else None
                new = (*prefix, k)
                if new not in lm_cache:
                    lm_cache[new] = lm_cache[prefix] + (lm(prefix, k) if lm else 0.0)
```

So any callable `lm(prefix_ids, next_id) -> log p(next | prefix)` works: a bigram table, a KenLM
model wrapped to keep its state per prefix, a neural LM, or (§6) a wrapper that adds hotword
bonuses. The function returns the n-best list `[(label_ids, score), ...]`, best first, which is what
a second-pass rescorer (§5) consumes.

## 3. Shallow fusion

### 3.1 The score
Shallow fusion (Gulcehre et al., 2015; studied for attention-based ASR by Kannan et al., 2018)
combines the acoustic model and an external LM log-linearly at search time:

$$\text{score}(y) = \log p_\text{AM}(y \mid x) + \lambda \log p_\text{LM}(y) + \beta\,|y|.$$

- **λ (LM weight)** sets how much to trust the LM. The two models are trained separately, and their
  log-probabilities are on different scales; λ calibrates one against the other.
- **β (length bonus)**, also called insertion bonus or word insertion penalty (with the opposite
  sign). Every token adds $\log p_\text{LM}(\text{token} \mid \cdot) < 0$, so the LM always prefers
  *shorter* outputs. With large λ the decoder starts deleting tokens; β pays back a constant per
  token. This is why λ and β must be tuned **jointly**: the good region in the lab's grid search is
  a diagonal band, not a point.

A probabilistic reading: by Bayes, $p(y \mid x) \propto p(x \mid y)\,p(y)$. A discriminatively
trained AM already contains a (weak, training-data) prior over $y$, so adding $\log p_\text{LM}$ with
weight 1 double-counts it. λ < 1 or > 1, and β, are the empirical fix; §5.2 describes a more
principled one (ILME).

### 3.2 Tune on a dev set, report on a test set
λ and β are hyperparameters of the decoder. A typical procedure:
1. decode a dev set (a few hundred utterances from the target domain) on a grid, e.g.
   λ ∈ {0, 0.2, …, 1.5}, β ∈ {0, 0.5, …, 3};
2. pick the minimum WER; check that it is not on the edge of the grid;
3. report test WER with those values, and the values themselves.

Decoding is cheap compared with training, and the acoustic log-probs can be cached once and reused
across the whole grid (the notebook does exactly this).

### 3.3 What the toy lab shows
The notebook trains a tiny Conformer-CTC on *random* tone sequences with deliberately ambiguous
acoustics (neighbouring symbols are only 30 Hz apart) for 100 steps, so it confuses neighbours. The
test "language" is made of eight words; a character bigram trained on 2,000 generated sentences
knows that structure. In our run (CPU, seed 0) greedy decoding gave a symbol error rate of about 27%,
beam search without LM about 23%, and beam search with the bigram at the best (λ, β) from the dev
grid about 16%. A bigram trained on the *reversed* language, fused with the same (λ, β), pushed the
error rate above 50%. Results vary with hardware and seed; the ordering is the point.

## 4. n-gram language models

### 4.1 Why n-grams are still here in 2026
Neural LMs are better language models, but an n-gram LM has properties that matter in a decoder:
- **O(1) lookup** per token with a small state, so it fits inside a beam search that queries it
  millions of times;
- **trained in minutes** on a CPU from plain text, so you can build one per customer or domain;
- **predictable**: a phrase that is not in the text gets a back-off probability, not a confident
  hallucination.

For CTC and transducer models used in production (call centers, domain dictation), an in-domain
n-gram with shallow fusion remains one of the cheapest accuracy gains available.

### 4.2 KenLM in one page
KenLM (Heafield, 2011) is the standard toolkit:

```bash
# one normalized sentence per line, same normalizer as your references (lecture 11)
lmplz -o 4 < corpus.txt > lm.arpa          # 4-gram with modified Kneser-Ney smoothing
build_binary lm.arpa lm.bin                 # compact, memory-mapped binary
```
```python
import kenlm

lm = kenlm.Model("lm.bin")
lm.score("hôm nay trời đẹp", bos=True, eos=True)  # log10 probability of the whole sentence
```

Note the base: KenLM returns **log10** probabilities, while acoustic models produce natural logs.
Either convert ($\ln p = \log_{10} p \cdot \ln 10$) or let λ absorb the factor, but be consistent
between tuning and deployment.

### 4.3 Character vs word (or syllable) LMs
| | character LM | word / syllable LM |
|---|---|---|
| OOV words | none: any string can be scored | unknown words get a fixed penalty |
| context per order | short (a 6-gram ≈ one word) | long (a 4-gram ≈ four words) |
| fusion with a char/BPE CTC model | token by token, as in our `lm(prefix, k)` | only at word boundaries |
| typical use | toys, very small data, spelling-heavy domains | production n-gram fusion |

Fusing a word LM into a character- or BPE-level search has a timing problem: the word's LM score is
only known when the word *ends* (the decoder emits the delimiter, `|` or `▁`). Until then, prefixes
with a half-finished word and prefixes with a finished word are not comparable. Decoders such as
pyctcdecode therefore give partial words a heuristic score from the list of known words, and apply
the n-gram at each word boundary. Our `lm(prefix, k)` interface can express this: return 0 inside a
word and the word's n-gram score when `k` is the delimiter (exercise 2).

## 5. Beyond first-pass fusion

### 5.1 n-best rescoring
Instead of putting the LM inside the search, run the search with a small LM (or none), keep the
n-best list, and re-rank it with a model that is too expensive to query per token:

$$\hat y = \arg\max_{y \in \text{n-best}} \; \log p_\text{AM}(y \mid x) + \lambda' \log p_\text{big}(y) + \beta' |y|.$$

The second-pass model can be a large neural LM, a bidirectional model, or an LLM prompted with the
conversation so far. Rescoring is limited by the n-best list: if the right answer was pruned in the
first pass, no rescorer can bring it back. `prefix_beam_search` returns the full final beam as an
n-best list, so rescoring needs no extra code in the decoder (exercise 3).

### 5.2 Internal LM estimation (ILME)
Attention encoder-decoders (Lecture 04) and transducers (Lecture 05) have an autoregressive
decoder/predictor, so they learn a real **internal LM** of their training transcripts. When the
test domain differs, that internal LM fights the external one. ILME (Meng et al., 2021) estimates
the internal LM by running the decoder with the acoustic context removed, and subtracts it:

$$\text{score}(y) = \log p(y \mid x) - \mu \log p_\text{ILM}(y) + \lambda \log p_\text{LM}(y) + \beta |y|.$$

The intuition is Bayes again: dividing out the source-domain prior before multiplying in the
target-domain prior. A related earlier idea, the density ratio approach, subtracts a separately
trained source-domain LM instead. CTC's conditional independence leaves it with a much weaker
internal LM, which is one reason plain shallow fusion works well for CTC.

### 5.3 Other ways to combine LMs (for reference)
*Deep fusion* and *cold fusion* integrate an LM's hidden states into the decoder during training;
Toshniwal et al. (2018) compared these integration methods for encoder-decoder ASR. In 2026 the
most common "deep" combination is a different architecture altogether: put a pre-trained LLM *as*
the decoder (speech-LLMs, Lecture 08).

## 6. Contextual biasing and hotwords

### 6.1 The problem
A static LM cannot know that the next meeting mentions "Nguyễn Thị Thu Hà" and "VinFast VF 8".
Contextual biasing gives the decoder a short list of phrases that are likely right now, and boosts
them during search. The two failure modes to measure are symmetric: **missed** hotwords (recall)
and **false alarms** (the hotword written where nobody said it).

### 6.2 Shallow-fusion biasing with a trie
Put the phrases in a prefix tree over output tokens. While a hypothesis walks down the trie, each
matching token earns a bonus. If the match breaks, the bonus earned so far is **taken back**,
otherwise every hypothesis that starts with the first token of a hotword would be rewarded. This
"failure arc" trick is how shallow-fusion contextual biasing is usually done (Zhao et al., 2019).

A clean way to implement it with our `lm(prefix, k)` interface: define a potential

$$\Phi(y) = b \cdot \big(\text{tokens in completed hotwords of } y + \text{depth of the current partial match}\big)$$

and return $\Delta = \Phi(yk) - \Phi(y)$ in addition to the base LM. Extending a match adds $b$;
completing a hotword keeps the credit; breaking a match of depth $d$ returns $-b\,d$ (plus whatever
the new token earns). From the notebook:

```python
# notebooks/py/06_decoding_lm.py
class HotwordLM:
    """Wrap any LM callable and add a trie-based hotword bonus (in log-prob units)."""

    def __init__(self, base, hotwords, bonus=2.0, lm_weight=1.0):
        self.base, self.trie, self.bonus, self.lm_weight = base, Trie(hotwords), bonus, lm_weight
        self.phi = lru_cache(maxsize=None)(self._phi)

    def _phi(self, ids: tuple[int, ...]) -> float:
        completed, depth = self.trie.scan(ids)
        return self.bonus * (completed + depth)

    def __call__(self, prefix: tuple[int, ...], k: int) -> float:
        base = self.base(prefix, k) if self.base else 0.0
        delta = self.phi((*prefix, k)) - self.phi(prefix)
        return base + delta / max(self.lm_weight, 1e-6)
```

`prefix_beam_search` multiplies whatever the callable returns by λ, so the wrapper divides the
bonus by λ to keep it in log-probability units. In the lab, a new word `chef` appears in test audio
but never in the LM text. In our run the in-domain bigram dropped its recall from about 20% (no LM)
to 0% (it has never seen `c→h`); a bonus of 3-4 brought recall to about 90-97%, at the price of a few
false `chef`s and a higher error rate on audio without `chef`; a bonus of 8 wrote `chef` almost
everywhere. That trade-off curve, not a single number, is the thing to measure on your own data.

### 6.3 Biasing in real systems
| system | mechanism | where |
|---|---|---|
| CTC + pyctcdecode | `hotwords=[...]`, `hotword_weight` in `decode()` | CPU beam search with KenLM |
| sherpa-onnx (Zipformer transducers) | `hotwords_file`, `hotwords_score` with modified beam search | edge / CPU, Lecture 15 |
| NeMo (Parakeet, Canary) | GPU phrase boosting during decoding | GPU, Lecture 05 |
| Whisper-style AED | a text prompt (previous text / glossary) as decoder context | Lecture 04 |
| speech-LLMs | glossary or context in the system prompt | Lecture 08 |
| neural biasing (CLAS, Pundak et al., 2018) | an attention module over a bias-phrase list, trained jointly | research / large production systems |

Prompt-based biasing (the Whisper and speech-LLM rows) is soft: the model may or may not use the hint, and it
can also write prompt words that were not spoken. Trie biasing is hard-wired and predictable, but
only boosts exact token sequences, so spelling and tokenization of the phrase must match the model's
output units.

## 7. Lab
Notebook: [`notebooks/06_decoding_lm.ipynb`](../../notebooks/06_decoding_lm.ipynb) (CPU, no
downloads, a few minutes; under a minute on a recent laptop).

1. **Greedy vs beam by hand.** The two-frame example, then the three-frame table of §2.3 printed by
   an instrumented copy of the algorithm and checked against `prefix_beam_search`.
2. **Toy world.** `LexiconSpeech`, a subclass of `ToneSpeech` whose transcripts are 1-2 words from an
   eight-word lexicon. The acoustic model is trained on uniformly random symbols with pitches only
   30 Hz apart, for 100 steps: it confuses neighbours (greedy SER ≈ 25-30% in our runs).
3. **Bigram LM + shallow fusion.** Add-k smoothed character bigram from generated text; greedy vs
   beam vs beam + LM, with examples of fixed and "wrongly fixed" outputs.
4. **Grid over λ × β** on a dev set, heatmap, best values applied to the eval set.
5. **Wrong LM.** The same bigram trained on reversed sentences: fusion now hurts badly.
6. **Hotwords.** A trie-based `HotwordLM` wrapper; recall of `chef` vs false alarms and clean-set
   error rate for bonus ∈ {2, 3, 4, 6, 8}.
7. **Real systems** (markdown only): KenLM + pyctcdecode on top of a Hugging Face CTC model.

Related CLI and tests:
```bash
masr toy-train --steps 400                        # Lecture 02's toy: greedy vs beam SER
uv run pytest tests/test_ctc.py -k "beam" -q       # beam beats greedy; LM bias changes the argmax
```
Expected outputs: SER numbers vary with hardware and seed (the notebook trains on GPU when one is
available); the qualitative pattern (beam ≤ greedy, right LM < no LM < wrong LM, a recall/false-alarm
trade-off for the hotword bonus) should hold.

## 8. Common pitfalls
- **Tuning λ without β.** Large λ with β = 0 silently turns into deletions. Symptom: WER improves,
  then gets worse with deletions dominating. Always grid both, and look at the S/D/I breakdown
  (`modern_asr.metrics.word_counts`).
- **Tuning on the test set.** λ and β are hyperparameters; tune on dev, report on test.
- **Normalizer mismatch.** The LM text must be normalized exactly like the model's output units
  (case, punctuation, numbers, Vietnamese NFC and tone placement). An LM trained on "Hoà" will not
  help a model that writes "hòa".
- **Mixing log bases.** KenLM returns log10. Fine if λ is tuned with the same scorer, wrong if you
  compare λ values across scorers.
- **Unseen n-grams with zero probability.** An unsmoothed LM returns $-\infty$ and silently deletes
  any hypothesis containing a new word. Use smoothing / back-off (KenLM does this for you).
- **No end-of-sentence term.** `prefix_beam_search` scores prefixes only; an LM's
  $p(\langle/s\rangle \mid y)$ is never added, so the search cannot prefer complete sentences. Add
  it when ranking the final n-best list if your LM has one (exercise 4).
- **Hotword bonus not undone on failure.** A bonus per matching token without revocation rewards
  every hypothesis that *starts* like a hotword. Check false alarms on audio without the hotwords.
- **Biasing token mismatch.** Trie biasing matches output tokens; a phrase tokenized differently from
  the model's BPE, or with different casing/diacritics, never matches.
- **Beam too small for fusion.** With an LM, the right answer may need to survive several frames
  with a low acoustic score; beams of 1-4 cut it early. Increase the beam until WER stops changing.

## 9. Exercises
1. ★ Reproduce the §2.3 table by hand for beam size 2. Which prefix is pruned first, and does the
   final answer change?
   <details><summary>Hint</summary>After frame 0 the beam keeps ∅ (0.45) and <code>a</code> (0.40);
   <code>b</code> is gone, so <code>ab</code> and <code>ba</code> can never appear.</details>
2. ★★ Write a word-level (here: lexicon-word) bigram for the toy language and fuse it through the
   `lm(prefix, k)` interface: return 0 while the current word is still a prefix of some lexicon word,
   the word's bigram log-prob when a word completes, and a large penalty when the prefix cannot be
   completed into any lexicon word. Compare with the character bigram.
   <details><summary>Hint</summary>The toy language has no delimiter, so detect word ends with the
   lexicon trie (like <code>Trie.scan</code>). In real systems the delimiter token
   (<code>|</code>, <code>▁</code>) tells you where words end.</details>
3. ★★ n-best rescoring: decode with a beam of 16 and no LM, then re-rank the n-best list with the
   bigram (score = AM score + λ log p_LM + β|y|). How close do you get to first-pass fusion? Why can
   rescoring never fix an utterance whose reference is not in the n-best list?
4. ★★ Add an end-of-sentence term: extend `BigramLM` with an end state, and add
   λ·log p(⟨/s⟩ | last symbol) to every final n-best score before choosing the best. Does the optimal
   β change?
5. ★★★ Train a trigram (or a 4-gram with KenLM on the generated text, `pip install kenlm` and the
   KenLM binaries) and wrap it so that the state is cached per prefix. Measure SER and decoding time
   vs the bigram.
6. ★★★ Contextual biasing on real audio: fine-tune or reuse a Hugging Face CTC model (Lecture 07),
   decode 50 FLEURS-vi utterances with pyctcdecode, choose 20 rare words from the references as
   hotwords, and plot hotword recall and overall WER against `hotword_weight`. Then repeat with 20
   hotwords that do *not* occur in the audio.

## 10. Check your understanding
1. Why does prefix beam search need two probabilities per prefix instead of one?
2. With λ > 0 and β = 0, what kind of error increases, and why?
3. Where in `prefix_beam_search` is the LM applied, and why is it not added into `beams`?
4. Give one advantage of a character LM and one of a word LM for fusion with a character CTC model.
5. Why does ILME matter more for an attention encoder-decoder than for a CTC model?
6. What two quantities must you measure when you tune a hotword bonus?

<details><summary>Answers</summary>

1. The next frame's label means different things for paths ending in blank (a repeated label starts
   a new token) and paths ending in the label (it continues the same token). Merging them would
   either lose "aa" or double-count "a".
2. Deletions: each token adds a negative $\lambda \log p_\text{LM}$, so shorter hypotheses score
   higher; β is the per-token compensation.
3. In `lm_cache`, accumulated once per new prefix and added only in `total`, the ranking score. The
   acoustic sums $p_b, p_{nb}$ stay exact, and the LM decides which prefixes survive pruning.
4. Character LM: no out-of-vocabulary problem and can score every token as it is emitted. Word LM:
   much longer effective context per n-gram order (and it matches how WER is counted).
5. AED decoders are autoregressive and learn a strong internal LM of the training transcripts, which
   conflicts with an external target-domain LM; CTC's frame-independence leaves only a weak one.
6. Recall of the hotwords on audio that contains them, and false alarms / overall WER on audio that
   does not.

</details>

## 11. Further reading
- ⭐ Hannun, A. Y., Maas, A. L., Jurafsky, D., Ng, A. Y. (2014). *First-Pass Large Vocabulary
  Continuous Speech Recognition using Bi-Directional Recurrent DNNs*.
  [arXiv:1408.2873](https://arxiv.org/abs/1408.2873). Prefix beam search with an n-gram LM.
- ⭐ Hannun, A. (2017). *Sequence Modeling with CTC*. Distill.
  [distill.pub/2017/ctc](https://distill.pub/2017/ctc/). The beam search section with pictures.
- Gulcehre, C., et al. (2015). *On Using Monolingual Corpora in Neural Machine Translation*.
  [arXiv:1503.03535](https://arxiv.org/abs/1503.03535). Shallow and deep fusion.
- Kannan, A., Wu, Y., Nguyen, P., Sainath, T. N., Chen, Z., Prabhavalkar, R. (2018). *An Analysis of
  Incorporating an External Language Model into a Sequence-to-Sequence Model*. ICASSP 2018.
  [arXiv:1712.01996](https://arxiv.org/abs/1712.01996).
- Toshniwal, S., Kannan, A., Chiu, C.-C., Wu, Y., Sainath, T. N., Livescu, K. (2018). *A Comparison
  of Techniques for Language Model Integration in Encoder-Decoder Speech Recognition*. SLT 2018.
  [arXiv:1807.10857](https://arxiv.org/abs/1807.10857).
- Meng, Z., et al. (2021). *Internal Language Model Estimation for Domain-Adaptive End-to-End Speech
  Recognition*. SLT 2021. [arXiv:2011.01991](https://arxiv.org/abs/2011.01991).
- Heafield, K. (2011). *KenLM: Faster and Smaller Language Model Queries*. Workshop on Statistical
  Machine Translation (WMT) 2011. [kheafield.com/code/kenlm](https://kheafield.com/code/kenlm/).
- Pundak, G., Sainath, T. N., Prabhavalkar, R., Kannan, A., Zhao, D. (2018). *Deep Context:
  End-to-End Contextual Speech Recognition*. SLT 2018.
  [arXiv:1808.02480](https://arxiv.org/abs/1808.02480). CLAS, neural contextual biasing.
- Zhao, D., et al. (2019). *Shallow-Fusion End-to-End Contextual Biasing*. Interspeech 2019.
- Tools: [pyctcdecode](https://github.com/kensho-technologies/pyctcdecode) (CTC beam search with
  KenLM and hotwords) · [sherpa-onnx hotwords](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html).

## Vietnamese corner
- **Syllables are the natural LM unit.** Written Vietnamese separates syllables with spaces, so a
  "word" n-gram over space-separated units is really a *syllable* n-gram, with a closed and fairly
  small vocabulary. A 4- or 5-gram over syllables covers two or three lexical words ("điện thoại di
  động"). Word segmentation (joining syllables into lexical words) is optional for the LM and should
  not be applied to WER references (WER is computed on syllables; Lecture 11).
- **Normalize the LM text like the references.** NFC, lowercase, punctuation removed, and one
  tone-placement convention (`normalize_vi` maps "hoà/thuỷ/khoẻ" to "hòa/thủy/khỏe"). Otherwise the
  LM learns two spellings of the same syllable and splits its probability mass.
- **Tones are where the LM helps most.** Acoustic confusions between tones of the same base
  syllable ("ma/má/mà/mả/mã/mạ") are often resolved by context; an in-domain syllable n-gram is a
  cheap fix for a CTC or transducer model on your domain.
- **Hotwords for names and loanwords.** Vietnamese names, place names and code-switched English
  brand names are the classic biasing targets. Make sure the biasing list is written in the model's
  output form (diacritics, casing, spacing of syllables), or the trie will never match.

← [Lecture 05](../05_transducers/README.md) · [Course index](../README.md) · [Lecture 07](../07_ssl/README.md) →
