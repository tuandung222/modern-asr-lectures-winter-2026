"""CTC decoding: greedy (best path) and prefix beam search with optional LM shallow fusion.

Greedy picks argmax per frame, then collapses repeats and drops blanks.
Prefix beam search instead sums over *all* alignments of a prefix: it keeps, for each prefix,
p_b (paths ending in blank) and p_nb (paths ending in the last label), so "a a" separated by a
blank and "a" repeated are handled correctly.

    score(prefix) = log(p_b + p_nb) + lm_weight * log p_LM(prefix) + length_bonus * |prefix|
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np

LMScore = Callable[[tuple[int, ...], int], float]  # (prefix, next_label) -> log p(next | prefix)


def greedy_decode(log_probs: np.ndarray, blank: int = 0) -> list[int]:
    """log_probs: (T, C). Collapse repeats, then remove blanks."""
    best = np.asarray(log_probs).argmax(axis=-1)
    out: list[int] = []
    prev = -1
    for k in best.tolist():
        if k != prev and k != blank:
            out.append(k)
        prev = k
    return out


def _lse(*xs: float) -> float:
    m = max(xs)
    if m == -np.inf:
        return -np.inf
    return m + float(np.log(sum(np.exp(x - m) for x in xs)))


def prefix_beam_search(
    log_probs: np.ndarray,
    beam_size: int = 8,
    blank: int = 0,
    lm: LMScore | None = None,
    lm_weight: float = 0.5,
    length_bonus: float = 0.0,
    token_prune: int = 20,
) -> list[tuple[tuple[int, ...], float]]:
    """Returns the n-best list [(label_ids, score)], best first."""
    lp = np.asarray(log_probs, dtype=np.float64)
    neg = -np.inf
    # prefix -> (log p_blank, log p_nonblank), plus accumulated LM score per prefix
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg)}
    lm_cache: dict[tuple[int, ...], float] = {(): 0.0}

    def total(prefix: tuple[int, ...], pb: float, pnb: float) -> float:
        return _lse(pb, pnb) + lm_weight * lm_cache[prefix] + length_bonus * len(prefix)

    for t in range(lp.shape[0]):
        frame = lp[t]
        candidates = np.argsort(frame)[::-1][:token_prune]
        nxt: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [neg, neg])
        for prefix, (pb, pnb) in beams.items():
            for k in candidates.tolist():
                p = frame[k]
                if k == blank:
                    e = nxt[prefix]
                    e[0] = _lse(e[0], pb + p, pnb + p)
                    continue
                last = prefix[-1] if prefix else None
                new = (*prefix, k)
                if new not in lm_cache:
                    lm_cache[new] = lm_cache[prefix] + (lm(prefix, k) if lm else 0.0)
                e = nxt[new]
                if k == last:
                    # repeated label: only a path that ended in blank can start a new token
                    e[1] = _lse(e[1], pb + p)
                    same = nxt[prefix]  # collapsing "a a" -> "a"
                    same[1] = _lse(same[1], pnb + p)
                else:
                    e[1] = _lse(e[1], pb + p, pnb + p)
        ranked = sorted(nxt.items(), key=lambda kv: total(kv[0], *kv[1]), reverse=True)
        beams = {k: (v[0], v[1]) for k, v in ranked[:beam_size]}

    return sorted(((k, total(k, *v)) for k, v in beams.items()), key=lambda kv: kv[1], reverse=True)
