# %% [markdown]
# # Lecture 06 · Decoding, language models & contextual biasing: lab
# Everything here runs on a laptop CPU in a few minutes with zero downloads. We
# 1. trace CTC **prefix beam search** by hand on a tiny example where it beats greedy decoding,
# 2. train a deliberately *under-trained* toy Conformer-CTC on random tone "speech",
# 3. train a character **bigram LM** on text from a toy "language" with a strong structure, and use
#    **shallow fusion** to fix acoustic errors; grid-search the LM weight λ and length bonus β,
# 4. show that a *wrong* LM hurts,
# 5. implement **hotword boosting** with a trie as a wrapper around the LM callable.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/06_decoding_lm/README.md)

# %% [markdown]
# ## 0. Setup

# %%
import importlib.util
import subprocess
import sys

# fmt: off
if importlib.util.find_spec("modern_asr") is None:  # Colab: install the course package (+ extras)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "modern-asr @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026"],
                   check=True)
# fmt: on

# %%
import math
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

from modern_asr.data.toy import ALPHABET, ToneSpeech, ids_to_text
from modern_asr.decoding import greedy_decode, prefix_beam_search
from modern_asr.metrics import wer
from modern_asr.models import ConformerCTC

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
print(f"device={device}  torch={torch.__version__}  alphabet={ALPHABET!r} (id 0 = blank)")

try:
    import matplotlib.pyplot as plt
except ImportError:  # plots are optional
    plt = None

# %% [markdown]
# ## 1. Greedy vs prefix beam search, by hand
# Two frames, two symbols: blank (id 0) with p = 0.6 and `a` (id 1) with p = 0.4 at both frames.
# Greedy takes the argmax per frame (`_ _`) and outputs the empty string. But three alignments
# collapse to `a` (`a _`, `_ a`, `a a`), and together they have probability
# 0.24 + 0.24 + 0.16 = 0.64 > 0.36.

# %%
lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
print("greedy :", greedy_decode(lp))
for prefix, score in prefix_beam_search(lp, beam_size=4):
    print(f"beam   : {prefix!s:8}  p = {math.exp(score):.2f}")

# %% [markdown]
# ### The p_b / p_nb bookkeeping, step by step
# Prefix beam search keeps, for every prefix, two numbers: **p_b** = probability of all paths
# that produce this prefix and *end in blank*, **p_nb** = those that *end in the last label*.
# The split matters for repeated labels: from `a` ending in a non-blank, another `a` frame
# *continues* the same token (prefix stays `a`), while from `a` ending in blank it *starts a new*
# `a` (prefix becomes `aa`).
#
# Below is a 20-line instrumented copy of `modern_asr.decoding.ctc.prefix_beam_search` (no LM, no
# pruning) that prints the table after every frame. Example: 3 identical frames, labels {blank, a, b}.


# %%
def traced_prefix_beam(log_probs, beam_size=4, blank=0, names="_ab"):
    """Same recursions as the repo implementation, in probability space for readability."""
    probs = np.exp(log_probs)
    beams = {(): (1.0, 0.0)}  # prefix -> (p_b, p_nb)
    for t, frame in enumerate(probs):
        nxt = defaultdict(lambda: [0.0, 0.0])  # prefix -> [p_b, p_nb] after this frame
        for prefix, (pb, pnb) in beams.items():
            for k, p in enumerate(frame):
                if k == blank:  # blank keeps the prefix; the path now ends in blank
                    nxt[prefix][0] += (pb + pnb) * p
                elif prefix and k == prefix[-1]:
                    nxt[(*prefix, k)][1] += pb * p  # a new token only after a blank
                    nxt[prefix][1] += pnb * p  # the same token continues ("aa" -> "a")
                else:
                    nxt[(*prefix, k)][1] += (pb + pnb) * p
        beams = dict(sorted(nxt.items(), key=lambda kv: -sum(kv[1]))[:beam_size])
        print(
            f"after frame {t}: "
            + "  ".join(
                f"'{''.join(names[i] for i in pre)}' b={pb:.3f} nb={pnb:.3f}"
                for pre, (pb, pnb) in beams.items()
            )
        )
    return beams


lp3 = np.log(np.array([[0.45, 0.4, 0.15]] * 3))  # same distribution at all 3 frames
final = traced_prefix_beam(lp3)
print("\ngreedy       :", "'" + "".join("_ab"[i] for i in greedy_decode(lp3)) + "'")
best, score = prefix_beam_search(lp3, beam_size=4)[0]
print("repo beam    :", "'" + "".join("_ab"[i] for i in best) + f"'  p = {math.exp(score):.3f}")
print(
    "traced total :",
    {"".join("_ab"[i] for i in k): round(float(sum(v)), 3) for k, v in final.items()},
)

# %% [markdown]
# **What to notice**
# - Greedy outputs `''` (the single best path `_ _ _` has p = 0.45³ ≈ 0.09), while the prefix `'a'`
#   collects six alignments (`a__`, `_a_`, `__a`, `aa_`, `_aa`, `aaa`) worth ≈ 0.45 in total.
# - The traced totals equal `exp(score)` from the repo implementation (no LM, β = 0).
# - A repeated label extends a prefix only from its `p_b` (the `elif` branch): a blank must separate
#   two identical tokens. Here `'aa'` needs `a _ a` (0.4 · 0.45 · 0.4 = 0.072) and falls out of the
#   beam of 4 at the last frame.
# - Beam search scores a *prefix* by the sum over its alignments; greedy scores one path.

# %% [markdown]
# ## 2. A toy world with structure in the *text*
# Our "language" has 8 words over the toy alphabet `abcdefgh`. A sentence is 1-2 words written
# without spaces (the toy alphabet has no space symbol). The **acoustic model** never sees this
# language: we train it on uniformly random symbol strings (generic audio), on purpose with
# ambiguous acoustics and few steps so it still makes mistakes. The **LM** is trained on text only. This is the classic CTC + n-gram setup:
# a generic acoustic model plus an in-domain LM trained on cheap text.

# %%
WORDS = ["bad", "cab", "face", "fed", "hag", "head", "egg", "deaf"]


def sym(text: str) -> list[int]:
    return [ALPHABET.index(c) + 1 for c in text]


class LexiconSpeech(ToneSpeech):
    """ToneSpeech whose transcripts are sentences of 1-2 words drawn from `words`."""

    words: tuple[str, ...] = tuple(WORDS)
    extra: tuple[str, ...] = ()  # words to inject with probability p_extra (used for hotwords)
    p_extra: float = 0.0

    def sentence(self) -> str:
        n = int(self.rng.integers(1, 3))
        out = []
        for _ in range(n):
            if self.extra and self.rng.random() < self.p_extra:
                out.append(self.extra[int(self.rng.integers(len(self.extra)))])
            else:
                out.append(self.words[int(self.rng.integers(len(self.words)))])
        return "".join(out)

    def sample(self):
        symbols = sym(self.sentence())
        return self.render(symbols), symbols


demo = LexiconSpeech(seed=1)
print([demo.sentence() for _ in range(8)])

# %% [markdown]
# ### The acoustic model: a tiny Conformer-CTC, under-trained on purpose
# Same model and recipe as `modern_asr.labs.toy_ctc.train_toy_ctc` (which only returns metrics),
# written out here so that we keep the model and its log-probs. With the default ToneSpeech
# (pitches 180 Hz apart) the toy model becomes near-perfect within ~60 steps on CPU, which leaves
# nothing for an LM to fix. So we make the acoustics *ambiguous*: neighbouring symbols are only
# `STEP_HZ = 30` Hz apart (close to the width of a mel band at these frequencies), and we train for
# only 100 steps. The result is an acoustic model that confuses neighbours, like a real model on
# hard audio.

# %%
STEP_HZ = 30.0  # ToneSpeech default: 180.0
AM_STEPS = 100  # train_toy_ctc default: 400


def train_am(steps: int, seed: int = 0, batch_size: int = 16, lr: float = 2e-3):
    torch.manual_seed(seed)
    data = ToneSpeech(seed=seed, step_hz=STEP_HZ)  # uniform random symbols: no structure to learn
    model = ConformerCTC(data.vocab_size, n_mels=40, d_model=96, n_layers=2, heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    model.train()
    for step in range(1, steps + 1):
        b = {k: v.to(device) for k, v in data.batch(batch_size).items()}
        log_probs, out_len = model(b["feats"], b["lengths"])
        loss = torch.nn.functional.ctc_loss(
            log_probs.transpose(0, 1), b["targets"], out_len, b["target_lengths"], blank=0
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            print(f"step {step:4d}  ctc_loss {loss.item():.3f}")
    return model.eval()


t0 = time.perf_counter()
am = train_am(AM_STEPS)
print(f"trained in {time.perf_counter() - t0:.0f} s")


# %%
@torch.no_grad()
def make_eval_set(data: ToneSpeech, n: int):
    """Returns [(log_probs (T, C) numpy, reference string)]."""
    b = data.batch(n)
    log_probs, out_len = am(b["feats"].to(device), b["lengths"].to(device))
    return [
        (
            log_probs[i, : out_len[i]].cpu().double().numpy(),
            ids_to_text(b["targets"][i, : b["target_lengths"][i]].tolist()),
        )
        for i in range(n)
    ]


N_EVAL = 100
eval_set = make_eval_set(LexiconSpeech(seed=1234, step_hz=STEP_HZ), N_EVAL)


def ser(hyps: list[str], refs: list[str]) -> float:
    """Symbol error rate = WER over space-separated symbols."""
    return wer([" ".join(r) for r in refs], [" ".join(h) for h in hyps])


refs = [r for _, r in eval_set]
greedy_hyps = [ids_to_text(greedy_decode(lp)) for lp, _ in eval_set]
print(f"greedy SER: {ser(greedy_hyps, refs):.1%}")
for h, r in list(zip(greedy_hyps, refs, strict=True))[:8]:
    print(f"  ref {r:14} greedy {h:14} {'ok' if h == r else 'ERR'}")

# %% [markdown]
# **What to notice:** the errors are mostly substitutions between *neighbouring* symbols (adjacent
# pitches, e.g. `e`↔`f`) and dropped or doubled symbols. Many errors produce strings that are not
# sentences of our language at all: that is what an LM can fix.

# %% [markdown]
# ## 3. A character bigram LM and shallow fusion
# `prefix_beam_search` accepts any callable `lm(prefix_ids, next_id) -> log p(next | prefix)`.
# A bigram only looks at the last symbol (or a begin-of-sentence state). We use add-k smoothing so
# that unseen bigrams get a small, non-zero probability.


# %%
class BigramLM:
    def __init__(self, sentences, vocab_size=len(ALPHABET) + 1, k=0.1):
        counts = np.full((vocab_size, vocab_size), k)  # row 0 = <s> (id 0 is never a label)
        counts[:, 0] = 0.0  # never predict the blank/<s> id
        for s in sentences:
            prev = 0
            for c in sym(s):
                counts[prev, c] += 1
                prev = c
        self.logp = np.log(
            counts / counts.sum(1, keepdims=True),
            where=counts > 0,
            out=np.full_like(counts, -np.inf),
        )

    def __call__(self, prefix: tuple[int, ...], k: int) -> float:
        return float(self.logp[prefix[-1] if prefix else 0, k])

    def sentence_logp(self, text: str) -> float:
        ids = sym(text)
        return sum(self(tuple(ids[:i]), c) for i, c in enumerate(ids))


text_gen = LexiconSpeech(seed=7)
lm_text = [text_gen.sentence() for _ in range(2000)]
lm = BigramLM(lm_text)
for s in ["badfed", "bacfed", "fedhag", "fdehag"]:
    print(f"log p_LM({s!r}) = {lm.sentence_logp(s):7.2f}")


# %%
def decode_all(eval_set, lm=None, lm_weight=0.0, length_bonus=0.0, beam_size=8):
    return [
        ids_to_text(
            list(
                prefix_beam_search(
                    lp, beam_size=beam_size, lm=lm, lm_weight=lm_weight, length_bonus=length_bonus
                )[0][0]
            )
        )
        for lp, _ in eval_set
    ]


t0 = time.perf_counter()
beam_hyps = decode_all(eval_set)
fused_hyps = decode_all(eval_set, lm=lm, lm_weight=0.8, length_bonus=1.0)
print(f"({time.perf_counter() - t0:.1f} s for 2 x {N_EVAL} beam searches)")
print(f"greedy            SER {ser(greedy_hyps, refs):.1%}")
print(f"beam, no LM       SER {ser(beam_hyps, refs):.1%}")
print(f"beam + bigram LM  SER {ser(fused_hyps, refs):.1%}   (λ=0.8, β=1.0)")
print("\nexamples where fusion changed the output:")
shown = 0
for g, f, r in zip(greedy_hyps, fused_hyps, refs, strict=True):
    if g != f and shown < 8:
        print(f"  ref {r:14} greedy {g:14} fused {f:14} {'fixed' if f == r else ''}")
        shown += 1

# %% [markdown]
# **What to notice:** with fusion more outputs become valid sentences of the toy language and
# several are fixed outright; some are "fixed" into the *wrong* valid word. Fusion cannot invent information that the audio does not support: if the
# acoustic model is confident and wrong, the LM rarely overrides it at a moderate λ.

# %% [markdown]
# ## 4. Tuning λ (LM weight) and β (length bonus)
# The fused score is `log p_AM + λ log p_LM + β |y|`. The LM adds a negative number per emitted
# symbol, so a large λ alone favours *short* outputs (deletions); β pays back a constant per symbol.
# Tune both on a dev set (here: a separate dev set, then report on the eval set).

# %%
dev_set = make_eval_set(LexiconSpeech(seed=99, step_hz=STEP_HZ), 60)
dev_refs = [r for _, r in dev_set]
LAMBDAS = [0.0, 0.3, 0.6, 1.0, 1.5, 2.5]
BETAS = [0.0, 0.5, 1.0, 2.0, 3.0]
grid = np.zeros((len(LAMBDAS), len(BETAS)))
t0 = time.perf_counter()
for i, lam in enumerate(LAMBDAS):
    for j, beta in enumerate(BETAS):
        grid[i, j] = ser(
            decode_all(dev_set, lm=lm, lm_weight=lam, length_bonus=beta, beam_size=6), dev_refs
        )
print(f"grid search: {time.perf_counter() - t0:.0f} s")
print("dev SER (rows λ, cols β)")
print("        " + "".join(f"β={b:<6}" for b in BETAS))
for lam, row in zip(LAMBDAS, grid, strict=True):
    print(f"λ={lam:<5} " + "".join(f"{v:7.1%} " for v in row))
bi, bj = np.unravel_index(grid.argmin(), grid.shape)
best_lam, best_beta = LAMBDAS[bi], BETAS[bj]
test_ser = ser(decode_all(eval_set, lm=lm, lm_weight=best_lam, length_bonus=best_beta), refs)
print(f"best on dev: λ={best_lam}, β={best_beta} -> eval SER {test_ser:.1%}")

if plt is not None:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    im = ax.imshow(grid * 100, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(BETAS)), [str(b) for b in BETAS])
    ax.set_yticks(range(len(LAMBDAS)), [str(x) for x in LAMBDAS])
    ax.set_xlabel("length bonus β")
    ax.set_ylabel("LM weight λ")
    ax.set_title("dev symbol error rate (%)")
    fig.colorbar(im)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **What to notice**
# - Row λ = 0 is plain beam search: β alone mostly trades deletions for insertions.
# - Large λ with β = 0 deletes symbols; raising β with λ recovers them. The good region is a
#   diagonal band, which is why λ and β must be tuned *jointly*.
# - With 60 dev utterances the surface is noisy: differences of a point or two are not meaningful.

# %% [markdown]
# ## 5. A wrong LM hurts
# Train the same bigram on a *different* language (the words reversed) and fuse it with the
# λ, β that were best for the right LM.

# %%
wrong_lm = BigramLM([s[::-1] for s in lm_text])
wrong_hyps = decode_all(eval_set, lm=wrong_lm, lm_weight=best_lam, length_bonus=best_beta)
print(f"beam, no LM        SER {ser(beam_hyps, refs):.1%}")
print(f"beam + right LM    SER {test_ser:.1%}")
print(f"beam + wrong LM    SER {ser(wrong_hyps, refs):.1%}")

# %% [markdown]
# **What to notice:** shallow fusion is only as good as the match between the LM's text and the
# test domain. In real systems this is why you tune λ per domain and keep λ small for general text.

# %% [markdown]
# ## 6. Contextual biasing: hotwords with a trie
# Now a new word, `chef`, appears in the test audio, e.g. a product name. It is **not** in the LM
# text, so the bigram LM actively pushes it away (`c→h` and `e→f` are unseen bigrams).
#
# Hotword boosting adds a bonus for every symbol that extends a partial match of a hotword, and
# **takes the bonus back** if the match breaks, so that partial matches that go nowhere are not
# rewarded. A clean way to write it: define a potential
# Φ(y) = bonus × (symbols of completed hotwords in y + depth of the current partial match),
# and return `Δ = Φ(y + k) − Φ(y)` from the LM callable. Because `prefix_beam_search` multiplies the
# callable's output by λ, we divide the bonus by λ to keep it in "log-prob" units.


# %%
class Trie:
    def __init__(self, words):
        self.root: dict = {}
        for w in words:
            node = self.root
            for c in sym(w):
                node = node.setdefault(c, {})
            node["$"] = len(w)  # end marker

    def scan(self, ids: tuple[int, ...]) -> tuple[int, int]:
        """Return (symbols of completed hotwords, depth of current partial match), greedily."""
        completed, node, depth = 0, self.root, 0
        for c in ids:
            if c in node:
                node, depth = node[c], depth + 1
            else:  # restart the match at this symbol
                node, depth = (self.root[c], 1) if c in self.root else (self.root, 0)
            if "$" in node:
                completed += node["$"]
                node, depth = self.root, 0
        return completed, depth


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


hot_lam = best_lam if best_lam > 0 else 0.6  # the wrapper needs λ > 0 to have any effect
hot = HotwordLM(lm, ["chef"], bonus=2.0, lm_weight=hot_lam)
for pre, k in [("", "c"), ("c", "h"), ("ch", "e"), ("che", "f"), ("che", "a")]:
    print(
        f"prefix {pre!r:6} + {k!r}: bigram {lm(tuple(sym(pre)), sym(k)[0]):6.2f}"
        f"   with hotword {hot(tuple(sym(pre)), sym(k)[0]):6.2f}"
    )

# %%
hot_data = LexiconSpeech(seed=4321, step_hz=STEP_HZ)
hot_data.extra, hot_data.p_extra = ("chef",), 0.5
hot_set = [x for x in make_eval_set(hot_data, 120) if "chef" in x[1]][:50]
hot_refs = [r for _, r in hot_set]
print(f"{len(hot_set)} test utterances contain 'chef'")


def chef_recall(hyps, refs):
    hit = sum(min(h.count("chef"), r.count("chef")) for h, r in zip(hyps, refs, strict=True))
    return hit / sum(r.count("chef") for r in refs)


def report(name, lm_fn, lam, beta):
    hyps = decode_all(hot_set, lm=lm_fn, lm_weight=lam, length_bonus=beta)
    clean = decode_all(eval_set, lm=lm_fn, lm_weight=lam, length_bonus=beta)  # no 'chef' here
    false_alarms = sum(h.count("chef") for h in clean)
    print(
        f"{name:26} {ser(hyps, hot_refs):6.1%} {chef_recall(hyps, hot_refs):12.0%} "
        f"{false_alarms:10d} {ser(clean, refs):10.1%}"
    )


print(f"{'decoder':26} {'SER':>6} {'chef recall':>12} {'false chef':>10} {'clean SER':>10}")
report("beam, no LM", None, 0.0, 0.0)
report("beam + LM", lm, hot_lam, best_beta)
for bonus in [2.0, 3.0, 4.0, 6.0, 8.0]:
    report(
        f"beam + LM + hotword {bonus:.0f}",
        HotwordLM(lm, ["chef"], bonus, hot_lam),
        hot_lam,
        best_beta,
    )

# %% [markdown]
# **What to notice**
# - The in-domain LM *lowers* recall of the new word compared with no LM: an LM is a prior over
#   what it has seen. Biasing is how you tell the decoder about what it has not seen.
# - The hotword bonus restores recall as it grows. The last two columns are the price: on the clean
#   set (no `chef` in the audio) count false `chef`s and watch the error rate. A bonus that is too
#   large starts forcing the hotword onto similar-sounding audio. Pick it on a dev set that has
#   both kinds of utterances.
# - Real systems do the same thing at scale: sherpa-onnx `hotwords_file` / `hotwords_score`, NeMo
#   GPU phrase boosting, pyctcdecode `hotwords=` (lecture §6).

# %% [markdown]
# ## 7. From the toy to real systems (not executed)
# The same shallow-fusion interface works with a KenLM n-gram on real text. A typical setup with
# `pyctcdecode` on top of a Hugging Face CTC model (e.g. the one you fine-tune in lecture 07):
#
# ```bash
# # build a 4-gram on in-domain text, one normalized sentence per line (KenLM's lmplz)
# lmplz -o 4 < corpus_vi.txt > vi_4gram.arpa
# build_binary vi_4gram.arpa vi_4gram.bin
# ```
# ```python
# from pyctcdecode import build_ctcdecoder
# vocab = processor.tokenizer.get_vocab()  # token -> id
# labels = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]  # ordered by id
# decoder = build_ctcdecoder(labels, kenlm_model_path="vi_4gram.bin", alpha=0.5, beta=1.0)
# text = decoder.decode(logits[0].cpu().numpy(), hotwords=["Vingroup"], hotword_weight=10.0)
# ```
# Check the pyctcdecode README for how it maps the tokenizer's word delimiter (`|`) and special
# tokens to labels before relying on it.

# %% [markdown]
# ## Exercises
# See the [lecture](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/06_decoding_lm/README.md#exercises):
# a trigram LM, an end-of-sentence term, n-best rescoring, and hotwords inside the beam vs as an LM.
