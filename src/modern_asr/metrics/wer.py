"""Word / character error rate from scratch (Levenshtein alignment with backtrace).

WER = (S + D + I) / N, where N = number of reference words. It can exceed 100%.
Corpus WER sums errors over all utterances before dividing (what papers report),
which is NOT the mean of per-utterance WERs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorCounts:
    hits: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    @property
    def ref_len(self) -> int:
        return self.hits + self.substitutions + self.deletions

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        return self.errors / self.ref_len if self.ref_len else float(self.insertions > 0)

    def __add__(self, other: ErrorCounts) -> ErrorCounts:
        return ErrorCounts(
            self.hits + other.hits,
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
        )


def align(ref: Sequence[str], hyp: Sequence[str]) -> ErrorCounts:
    """O(len(ref) * len(hyp)) dynamic programming; backtrace to split errors into S / D / I."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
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


Normalizer = Callable[[str], str]


def _pairs(refs: str | Iterable[str], hyps: str | Iterable[str]) -> list[tuple[str, str]]:
    r = [refs] if isinstance(refs, str) else list(refs)
    h = [hyps] if isinstance(hyps, str) else list(hyps)
    if len(r) != len(h):
        raise ValueError(f"{len(r)} references vs {len(h)} hypotheses")
    return list(zip(r, h, strict=True))


def word_counts(refs, hyps, normalizer: Normalizer | None = None) -> ErrorCounts:
    total = ErrorCounts()
    for r, h in _pairs(refs, hyps):
        if normalizer:
            r, h = normalizer(r), normalizer(h)
        total += align(r.split(), h.split())
    return total


def char_counts(refs, hyps, normalizer: Normalizer | None = None) -> ErrorCounts:
    total = ErrorCounts()
    for r, h in _pairs(refs, hyps):
        if normalizer:
            r, h = normalizer(r), normalizer(h)
        total += align(list(r), list(h))
    return total


def wer(
    refs: str | Iterable[str], hyps: str | Iterable[str], normalizer: Normalizer | None = None
) -> float:
    return word_counts(refs, hyps, normalizer).rate


def cer(
    refs: str | Iterable[str], hyps: str | Iterable[str], normalizer: Normalizer | None = None
) -> float:
    return char_counts(refs, hyps, normalizer).rate
