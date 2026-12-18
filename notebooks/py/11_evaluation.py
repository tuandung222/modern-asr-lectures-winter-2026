# %% [markdown]
# # Lecture 11 · Evaluation done right: lab
#
# We open up the WER computation (Levenshtein alignment + backtrace), show why corpus WER differs
# from the mean of per-utterance WERs, measure how much Unicode form and tone placement change
# Vietnamese WER, run the repo benchmark (`run_bench`) on ~30 LibriSpeech and ~30 FLEURS-vi
# utterances, read its JSONL output, find the worst utterances, put bootstrap confidence intervals
# on WER and compare two systems with a **paired** bootstrap.
#
# CPU is enough (whisper-tiny + whisper-base, roughly 5-10 minutes on a laptop CPU; much faster on a GPU).
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/11_evaluation/README.md)

# %% [markdown]
# ## 0. Setup

# %%
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("modern_asr") is None:  # Colab: install the course package (+ extras)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "modern-asr[hf] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )

# %%
import json
import re
import tempfile
import unicodedata
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `python 11_evaluation.py`: draw off-screen, never block
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from modern_asr.bench.runner import run_bench
from modern_asr.metrics import align, wer, word_counts
from modern_asr.registry import datasets, load_backend
from modern_asr.text import normalize, normalize_en, normalize_vi

device = "cuda" if torch.cuda.is_available() else "cpu"
N_UTTS = 30
SYSTEM_A, SYSTEM_B = "whisper-tiny", "hf:openai/whisper-base"
OUT = (
    Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
) / "masr_lab11"
RUNS = OUT / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)
print(f"device={device}  runs -> {RUNS}")


def show(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=110, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


# %% [markdown]
# ## 1. WER is an alignment: step through `align()`
#
# `modern_asr.metrics.align` fills the Levenshtein table `d[i][j]` (edits to turn the first *i*
# reference words into the first *j* hypothesis words) and backtraces to split the errors into
# substitutions (S), deletions (D) and insertions (I). It returns only the counts; below we re-run
# the same recurrence and keep the path so we can print an sclite-style alignment.


# %%
def align_path(ref: list[str], hyp: list[str]):
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1
            )
    ops, i, j = [], n, m  # same tie-breaking order as align(): diagonal, deletion, insertion
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", ref[i - 1], "*" * len(ref[i - 1])))
            i -= 1
        else:
            ops.append(("I", "*" * len(hyp[j - 1]), hyp[j - 1]))
            j -= 1
    return d, ops[::-1]


def show_alignment(ref: str, hyp: str) -> None:
    d, ops = align_path(ref.split(), hyp.split())
    w = [max(len(r), len(h)) for _, r, h in ops]
    print("REF: " + " ".join(r.ljust(k) for (_, r, _), k in zip(ops, w, strict=True)))
    print("HYP: " + " ".join(h.ljust(k) for (_, _, h), k in zip(ops, w, strict=True)))
    print(
        "     "
        + " ".join(("" if o == "=" else o).ljust(k) for (o, _, _), k in zip(ops, w, strict=True))
    )
    c = align(ref.split(), hyp.split())
    mine = {o: sum(op == o for op, _, _ in ops) for o in "SDI"}
    assert (mine["S"], mine["D"], mine["I"]) == (c.substitutions, c.deletions, c.insertions)
    print(f"S={c.substitutions} D={c.deletions} I={c.insertions} N={c.ref_len}  WER={c.rate:.1%}\n")


ref, hyp = "the cat sat on the mat", "the cat sit on mat now"
d, _ = align_path(ref.split(), hyp.split())
print(pd.DataFrame(d, index=["∅", *ref.split()], columns=["∅", *hyp.split()]))
print()
show_alignment(ref, hyp)
show_alignment("một hai ba", "một ba bốn năm")
show_alignment("a", "x y z")  # WER can exceed 100%

# %% [markdown]
# **What to notice.** The bottom-right cell is the edit distance (= S + D + I). Several paths can tie:
# `align()` reports 3 substitutions for the first pair, but "sat→sit, delete *the*, insert *now*" is
# equally short (1 S + 1 D + 1 I). Only the *total* is well defined; the S/D/I split depends on
# tie-breaking. Insertions make WER unbounded above.

# %% [markdown]
# ## 2. Corpus WER ≠ mean of utterance WERs
#
# Papers and leaderboards sum errors over the whole test set and divide by the total number of
# reference words. Averaging per-utterance WERs gives every utterance equal weight, so short
# utterances (where one error is 50% or 100%) dominate.

# %%
refs = ["yes", "no", "the quick brown fox jumps over the lazy dog near the river bank today"]
hyps = ["yes", "know", "the quick brown fox jumps over the lazy dog near the river bank today"]
per_utt = [wer(r, h) for r, h in zip(refs, hyps, strict=True)]
print("per-utterance WER:", [f"{x:.0%}" for x in per_utt])
print(f"mean of utterance WERs: {np.mean(per_utt):.1%}")
print(
    f"corpus WER:             {wer(refs, hyps):.1%}   (1 error / {sum(len(r.split()) for r in refs)} words)"
)

# %% [markdown]
# ## 3. Normalization decides the number
#
# ### English

# %%
pairs = [
    ("Hello, World! It's fine.", "hello world it's fine"),
    ("Mr. Smith paid $25.", "mister smith paid twenty five dollars"),
    ("The colour is grey", "the color is gray"),
]
whisper_norm = None
try:  # Whisper's EnglishTextNormalizer (used by the Open ASR Leaderboard), via the tokenizer
    from transformers import AutoTokenizer

    whisper_norm = AutoTokenizer.from_pretrained("openai/whisper-tiny").normalize
except Exception as e:
    print("Whisper normalizer unavailable:", repr(e))
for r, h in pairs:
    line = f"raw {wer(r, h):5.0%} | normalize_en {wer(r, h, normalize_en):5.0%}"
    if whisper_norm:
        line += f" | whisper {wer(r, h, whisper_norm):5.0%}"
    print(f"{line} | {r!r} vs {h!r}")

# %% [markdown]
# `normalize_en` only lowercases and strips punctuation. Whisper's `EnglishTextNormalizer` also
# expands/standardizes numbers, currencies, titles and British/American spellings. Neither is "right":
# what matters is using the **same** normalizer for every system you compare.
#
# ### Vietnamese: Unicode form and tone placement

# %%
word_nfc = "Việt"
word_nfd = unicodedata.normalize("NFD", word_nfc)
print(
    f"{word_nfc!r}: NFC {len(word_nfc)} code points, NFD {len(word_nfd)} code points, equal strings? {word_nfc == word_nfd}"
)
print("NFD code points:", [f"U+{ord(c):04X}" for c in word_nfd])

ref_vi = "hòa bình và thủy điện giúp sức khỏe kinh tế việt nam"
cases = {
    "identical": ref_vi,
    "NFD (same text, decomposed)": unicodedata.normalize("NFD", ref_vi),
    "new tone style (hoà, thuỷ, khoẻ)": normalize_vi(ref_vi, tone_style="new"),
}
for name, h in cases.items():
    print(
        f"{name:34s} raw WER {wer(ref_vi, h):5.0%} | normalize_vi WER {wer(ref_vi, h, normalize_vi):5.0%}"
    )

# %% [markdown]
# ### Numbers: written vs spoken form

# %%
ref_num = "ngày 15/3 giá vàng tăng 2,5 triệu"
hyp_num = "ngày mười lăm tháng ba giá vàng tăng hai phẩy năm triệu"
print(
    f"WER with normalize_vi: {wer(ref_num, hyp_num, normalize_vi):.0%}  <- a correct transcript, scored as mostly wrong"
)
print("normalized ref:", normalize_vi(ref_num))
print("normalized hyp:", normalize_vi(hyp_num))

# %% [markdown]
# **What to notice.** NFD text looks identical on screen but every accented word becomes a
# "substitution"; tone placement ("hòa" vs "hoà") is a spelling convention, not an acoustic error.
# Numbers need an explicit decision (text normalization / inverse text normalization) applied to both
# sides; `normalize_vi` does not do it, it even splits "15/3" into "15 3".

# %% [markdown]
# ## 4. Run the benchmark
#
# `run_bench` streams a registered dataset from the Hub, transcribes each utterance, scores it with
# the dataset's language normalizer and writes one JSON line per utterance plus a summary line.
# CLI equivalent: `masr bench -m whisper-tiny -d fleurs-vi --limit 30 --out-dir runs`.
#
# Heads-up: the LibriSpeech mirror used here (`hf-audio/esb-datasets-test-only-sorted`) is **sorted
# by duration, longest first**, so `--limit 30` takes the 30 longest test-clean utterances (~30-35 s
# each), not a random sample. Small limits are for smoke tests, not for reporting.

# %%
SPECS = {k: datasets()[k] for k in ("librispeech-test-clean", "fleurs-vi")}


def run_path(model_key: str, spec_key: str) -> Path:  # same naming rule as run_bench
    return RUNS / f"{model_key.replace('/', '_').replace(':', '_')}__{spec_key}.jsonl"


summaries = []
backend_a = load_backend(SYSTEM_A, device=device)
for spec in SPECS.values():
    summaries.append(run_bench(backend_a, SYSTEM_A, spec, limit=N_UTTS, out_dir=RUNS))
del backend_a

backend_b = load_backend(SYSTEM_B, device=device)
for key in ("fleurs-vi", "librispeech-test-clean") if device == "cuda" else ("fleurs-vi",):
    summaries.append(run_bench(backend_b, SYSTEM_B, SPECS[key], limit=N_UTTS, out_dir=RUNS))
del backend_b

summary = pd.DataFrame([s.__dict__ for s in summaries])
print(
    summary[["model", "dataset", "n", "wer", "cer", "audio_seconds", "compute_seconds", "rtfx"]]
    .round(3)
    .to_string(index=False)
)

# %% [markdown]
# ## 5. Read the JSONL and look at the errors


# %%
def load_run(model_key: str, spec_key: str):
    rows, summ = [], None
    for line in run_path(model_key, spec_key).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if "summary" in rec:
            summ = rec["summary"]
        else:
            rows.append(rec)
    df = pd.DataFrame(rows)
    lang = SPECS[spec_key].lang
    counts = [
        word_counts(r, h, lambda s: normalize(s, lang)) for r, h in zip(df.ref, df.hyp, strict=True)
    ]
    df["S"] = [c.substitutions for c in counts]
    df["D"] = [c.deletions for c in counts]
    df["I"] = [c.insertions for c in counts]
    df["errors"] = [c.errors for c in counts]
    df["ref_words"] = [c.ref_len for c in counts]
    assert (
        abs(df.errors.sum() / df.ref_words.sum() - summ["wer"]) < 1e-9
    )  # we reproduce the summary
    return df, summ


runs = {(SYSTEM_A, k): load_run(SYSTEM_A, k)[0] for k in SPECS}
for k, df in ((k, runs[(SYSTEM_A, k)]) for k in SPECS):
    corpus = df.errors.sum() / df.ref_words.sum()
    print(
        f"{k:24s} corpus WER {corpus:6.1%} | mean utt WER {df.wer.mean():6.1%} | "
        f"S/D/I = {df.S.sum()}/{df.D.sum()}/{df.I.sum()} of {df.ref_words.sum()} words | ids unique: {df.id.is_unique}"
    )

# %%
for k in SPECS:
    df = runs[(SYSTEM_A, k)]
    print(f"\n=== {SYSTEM_A} on {k}: 5 utterances with the most errors ===")
    for _, r in df.sort_values("errors", ascending=False).head(5).iterrows():
        lang = SPECS[k].lang
        print(f"[{r.id}] errors={r.errors} (S{r.S} D{r.D} I{r.I}) / {r.ref_words} words")
        print("  REF:", normalize(r.ref, lang)[:150])
        print("  HYP:", normalize(r.hyp, lang)[:150])

# %% [markdown]
# **What to notice.** A few utterances usually carry a large share of the errors: hallucinated
# repetitions (many insertions), wrong language, or a truncated output (many deletions). Corpus WER
# and mean utterance WER can differ by several points on the same run. Note whether `id` is unique:
# a FLEURS `id` identifies the *sentence*, and a sentence can be recorded by more than one speaker,
# so join runs by position and reference text, not by `id` alone.

# %% [markdown]
# ### Normalization on real outputs (FLEURS-vi)

# %%
df_vi = runs[(SYSTEM_A, "fleurs-vi")]
_PUNCT = re.compile(r"[^\w\s']|_")


def basic_vi(s: str) -> str:  # NFC + lowercase + no punctuation, but no tone-placement unification
    return " ".join(_PUNCT.sub(" ", unicodedata.normalize("NFC", s).lower()).split())


refs_vi, hyps_vi = list(df_vi.ref), list(df_vi.hyp)
# simulate a system that emits decomposed (NFD) text: same words, same punctuation-free form
hyps_nfd = [unicodedata.normalize("NFD", basic_vi(h)) for h in hyps_vi]
table = {
    "no normalization": wer(refs_vi, hyps_vi),
    "NFC + lowercase + strip punctuation": wer(refs_vi, hyps_vi, basic_vi),
    "normalize_vi (+ tone placement)": wer(refs_vi, hyps_vi, normalize_vi),
    "NFD hyps, compared as they are": wer([basic_vi(r) for r in refs_vi], hyps_nfd),
    "NFD hyps, then a punctuation regex": wer(
        refs_vi, hyps_nfd, lambda s: " ".join(_PUNCT.sub(" ", s).split())
    ),
    "NFD hyps, normalize_vi": wer(refs_vi, hyps_nfd, normalize_vi),
}
for k, v in table.items():
    print(f"{k:38s} WER {v:6.1%}")
tone_words = sorted(
    {
        w
        for t in refs_vi + hyps_vi
        for w in basic_vi(t).split()
        if normalize_vi(w) != normalize_vi(w, tone_style="new")
    }
)
print(f"\nwords whose spelling depends on tone placement in these refs/hyps: {tone_words[:20]}")
print(
    "same, after converting the hypotheses to the new style:",
    f"{wer(refs_vi, [normalize_vi(h, tone_style='new') for h in hyps_vi], basic_vi):.1%} (basic) vs "
    f"{wer(refs_vi, [normalize_vi(h, tone_style='new') for h in hyps_vi], normalize_vi):.1%} (normalize_vi)",
)

# %% [markdown]
# **What to notice.**
# - Case and punctuation alone move WER by several points: never compare a raw number with a
#   normalized one.
# - NFD text compared as-is turns every accented syllable into an error. Worse, a punctuation
#   regex like `[^\w\s']` treats combining marks as punctuation (they are not `\w`), so it splits
#   NFD words apart and *adds* insertions: WER above 100% for a perfectly good transcript. Normalize to
#   NFC **first**, then strip punctuation (which is the order `normalize_vi` uses).
# - Tone placement only matters when the two sides use different conventions. Whisper and the FLEURS
#   references may well agree for the words in this slice; the last line shows what happens when they
#   don't, and how `normalize_vi` removes it.

# %% [markdown]
# ## 6. Speed: RTFx and latency percentiles
#
# RTFx = total audio seconds / total compute seconds (higher is faster). It depends on hardware,
# batch size (here 1) and precision, so always report them with it. Per-request latency is a
# distribution: report percentiles, not just the mean.

# %%
rows = []
for s in summaries:
    model, key = s.model, s.dataset
    df = load_run(model, key)[0]
    rows.append(
        {
            "model": model,
            "dataset": key,
            "RTFx": df.audio_s.sum() / df.compute_s.sum(),
            "p50_latency_s": df.compute_s.quantile(0.5),
            "p90_latency_s": df.compute_s.quantile(0.9),
            "max_latency_s": df.compute_s.max(),
            "mean_audio_s": df.audio_s.mean(),
        }
    )
print(pd.DataFrame(rows).round(3).to_string(index=False))

# %% [markdown]
# ## 7. How sure are we? Bootstrap confidence intervals
#
# Resample *utterances* with replacement (they are the independent units, words are not), recompute
# corpus WER each time, and take the 2.5% and 97.5% quantiles (Bisani & Ney, 2004).


# %%
def bootstrap_wer(errors, ref_words, n_boot=5000, seed=0, alpha=0.05):
    e, n = np.asarray(errors, float), np.asarray(ref_words, float)
    idx = np.random.default_rng(seed).integers(0, e.size, size=(n_boot, e.size))
    samples = e[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return e.sum() / n.sum(), lo, hi, samples


for k in SPECS:
    df = runs[(SYSTEM_A, k)]
    w, lo, hi, _ = bootstrap_wer(df.errors, df.ref_words)
    print(f"{SYSTEM_A} on {k:24s}: WER {w:6.1%}  95% CI [{lo:6.1%}, {hi:6.1%}]  (n={len(df)})")

df = runs[(SYSTEM_A, "fleurs-vi")]
widths = []
for n_sub in (10, 20, len(df)):
    _, lo, hi, _ = bootstrap_wer(df.errors[:n_sub], df.ref_words[:n_sub])
    widths.append((n_sub, hi - lo))
print("CI width vs number of utterances (FLEURS-vi):", [(n, f"{w:.1%}") for n, w in widths])

# %% [markdown]
# ## 8. Comparing two systems: the paired bootstrap
#
# Two systems scored on the *same* utterances are strongly correlated (hard utterances are hard for
# both). Resample utterance indices once per bootstrap draw and compute both WERs on that sample;
# the distribution of the difference is much narrower than comparing two independent CIs.

# %%
df_a = load_run(SYSTEM_A, "fleurs-vi")[0]
df_b = load_run(SYSTEM_B, "fleurs-vi")[0]
assert len(df_a) == len(df_b) and (df_a.ref.values == df_b.ref.values).all(), (
    "runs must cover the same utterances in the same order"
)


def paired_bootstrap(err_a, err_b, ref_words, n_boot=5000, seed=0):
    ea, eb, n = (np.asarray(x, float) for x in (err_a, err_b, ref_words))
    idx = np.random.default_rng(seed).integers(0, n.size, size=(n_boot, n.size))
    tot = n[idx].sum(1)
    return eb[idx].sum(1) / tot - ea[idx].sum(1) / tot  # WER(B) - WER(A) per draw


delta = paired_bootstrap(df_a.errors, df_b.errors, df_a.ref_words)
wa = df_a.errors.sum() / df_a.ref_words.sum()
wb = df_b.errors.sum() / df_b.ref_words.sum()
lo, hi = np.quantile(delta, [0.025, 0.975])
print(f"WER A ({SYSTEM_A}) {wa:.1%} | WER B ({SYSTEM_B}) {wb:.1%} | B - A = {wb - wa:+.1%}")
print(
    f"paired 95% CI for B - A: [{lo:+.1%}, {hi:+.1%}];  share of draws where B is better: {(delta < 0).mean():.1%}"
)
_, lo_a, hi_a, _ = bootstrap_wer(df_a.errors, df_a.ref_words)
_, lo_b, hi_b, _ = bootstrap_wer(df_b.errors, df_b.ref_words)
print(f"unpaired CIs: A [{lo_a:.1%}, {hi_a:.1%}]  B [{lo_b:.1%}, {hi_b:.1%}]")

per_utt_diff = (df_b.errors - df_a.errors).to_numpy()
print(
    f"utterances where B has fewer / more / equal errors: "
    f"{(per_utt_diff < 0).sum()} / {(per_utt_diff > 0).sum()} / {(per_utt_diff == 0).sum()}"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].hist(delta * 100, bins=50, color="tab:blue", alpha=0.8)
axes[0].axvline(0, color="k", lw=1)
axes[0].set(title="paired bootstrap: WER(B) - WER(A)", xlabel="points of WER", ylabel="draws")
axes[1].scatter(df_a.wer * 100, df_b.wer * 100, s=15)
lim = max(df_a.wer.max(), df_b.wer.max()) * 100 + 5
axes[1].plot([0, lim], [0, lim], "k--", lw=1)
axes[1].set(
    xlabel=f"{SYSTEM_A} utterance WER (%)",
    ylabel=f"{SYSTEM_B} utterance WER (%)",
    title="per-utterance WER, same utterances",
)
show(fig, "01_paired_bootstrap")

# %% [markdown]
# **What to notice.** If the paired CI excludes 0, the difference is unlikely to be resampling
# noise *for this kind of data*. It says nothing about other domains, and with 30 utterances the
# intervals are wide: real comparisons need hundreds to thousands of utterances. The scatter shows
# why pairing helps: points hug the diagonal (shared difficulty).

# %% [markdown]
# ## 9. Leaderboard protocol checklist
#
# Before you believe (or publish) a number:
# 1. Same test set *and version*, full split (not a sorted `--limit` slice), same audio decoding.
# 2. Same normalizer on both sides; for Vietnamese: NFC + one tone-placement style; numbers decided.
# 3. Corpus WER (and CER), n utterances, hours; bootstrap CI or a paired test for comparisons.
# 4. RTFx with hardware, batch size, precision; latency percentiles for online systems.
# 5. Keep per-utterance outputs (`runs/*.jsonl`) so anyone can re-score and diff.
# 6. Check the date: leaderboards change monthly.

# %% [markdown]
# ## Exercises
# See [Lecture 11 · Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/11_evaluation/README.md#9-exercises):
# a `masr compare` command, CER bootstrap, a Vietnamese number normalizer, and the length bias of
# sorted test sets.
