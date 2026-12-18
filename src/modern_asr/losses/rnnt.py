"""RNN-Transducer loss (Graves, 2012) from scratch, for understanding (not speed).

The joint network outputs log p(k | t, u) for every encoder frame t and every predictor state u
(u = number of labels emitted so far). A path walks a T x (U+1) lattice from (0, 0):
    - emit blank   at (t, u)  -> (t+1, u)     consume one frame
    - emit y_{u+1} at (t, u)  -> (t, u+1)     stay on the same frame (several labels per frame OK)
and must end by emitting blank at (T-1, U).

    alpha[t, u] = logaddexp(alpha[t-1, u] + lp[t-1, u, blank], alpha[t, u-1] + lp[t, u-1, y_u])
    loss        = -(alpha[T-1, U] + lp[T-1, U, blank])

The memory problem: lp has shape (B, T, U+1, V). For T=500, U=100, V=1024 that's 51M floats per
utterance, which is why k2's *pruned* RNN-T and NeMo's TDT/fused joints exist (see course/05).
"""

from __future__ import annotations

import torch


def rnnt_loss_single(log_probs: torch.Tensor, target: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """log_probs: (T, U+1, V) log-softmax of the joint; target: (U,). Returns -log p(y|x)."""
    T, U1, _ = log_probs.shape
    U = U1 - 1
    if target.shape[0] != U:
        raise ValueError(f"lattice has U={U} but target has {target.shape[0]} labels")
    # alpha as a Python grid of 0-d tensors keeps autograd simple and the recursion readable
    alpha: list[list[torch.Tensor]] = [[log_probs.new_zeros(())] * U1 for _ in range(T)]
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            terms = []
            if t > 0:
                terms.append(alpha[t - 1][u] + log_probs[t - 1, u, blank])
            if u > 0:
                terms.append(alpha[t][u - 1] + log_probs[t, u - 1, target[u - 1]])
            alpha[t][u] = torch.logsumexp(torch.stack(terms), dim=0)
    return -(alpha[T - 1][U] + log_probs[T - 1, U, blank])


def rnnt_loss_bruteforce(
    log_probs: torch.Tensor, target: torch.Tensor, blank: int = 0
) -> torch.Tensor:
    """Enumerate every alignment explicitly. Exponential: only for tiny T, U (used in tests)."""
    from itertools import combinations

    T, U1, _ = log_probs.shape
    U = U1 - 1
    path_scores = []
    # T + U moves; the last one must be blank, so choose positions of the U labels among the first T+U-1
    for label_pos in combinations(range(T + U - 1), U):
        positions = set(label_pos)
        t = u = 0
        score = log_probs.new_zeros(())
        for i in range(T + U):
            if i in positions:
                score = score + log_probs[t, u, target[u]]
                u += 1
            else:
                score = score + log_probs[t, u, blank]
                t += 1
        path_scores.append(score)
    return -torch.logsumexp(torch.stack(path_scores), dim=0)
