"""CTC loss (Graves et al., 2006) from scratch with the forward (alpha) recursion in log space.

Extended label sequence for target y = (y1..yU):  l' = [_, y1, _, y2, ..., _, yU, _], |l'| = 2U + 1.
    alpha[t, s] = logsumexp(alpha[t-1, s], alpha[t-1, s-1], alpha[t-1, s-2]*) + log p_t(l'[s])
    (*) the skip is allowed only if l'[s] != blank and l'[s] != l'[s-2]  (that's why "aa" needs a blank)
    loss = -logsumexp(alpha[T-1, L-1], alpha[T-1, L-2])

Vectorized over s; one Python loop over time. Autograd gives the gradient for free.
Compare: torch.nn.functional.ctc_loss (tests check values + gradients match).
"""

from __future__ import annotations

import torch

# A large finite negative instead of -inf: keeps logsumexp gradients NaN-free on unreachable states.
NEG = -1e30


def ctc_loss_single(log_probs: torch.Tensor, target: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """log_probs: (T, C) log-softmax outputs; target: (U,) label ids (no blanks). Returns -log p(y|x)."""
    T = log_probs.shape[0]
    U = target.shape[0]
    L = 2 * U + 1
    ext = torch.full((L,), blank, dtype=torch.long, device=log_probs.device)
    ext[1::2] = target
    allow_skip = torch.zeros(L, dtype=torch.bool, device=log_probs.device)
    if L > 2:
        allow_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    neg = torch.full((L,), NEG, dtype=log_probs.dtype, device=log_probs.device)
    k = min(2, L)  # a path may start with the first blank or with y1
    alpha = torch.cat([log_probs[0, ext[:k]], neg[k:]])

    pad1 = torch.full((1,), NEG, dtype=log_probs.dtype, device=log_probs.device)
    pad2 = torch.full((2,), NEG, dtype=log_probs.dtype, device=log_probs.device)
    for t in range(1, T):
        stay = alpha
        step = torch.cat([pad1, alpha[:-1]])
        skip = torch.where(allow_skip, torch.cat([pad2, alpha[:-2]]), neg)
        alpha = torch.logsumexp(torch.stack([stay, step, skip]), dim=0) + log_probs[t, ext]

    if L == 1:
        return -alpha[0]
    return -torch.logaddexp(alpha[L - 1], alpha[L - 2])


def ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = 0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Same signature/semantics as torch.nn.functional.ctc_loss with log_probs of shape (T, B, C).

    reduction="mean" divides each loss by its target length, then averages over the batch.
    """
    losses = []
    for b in range(log_probs.shape[1]):
        T_b, U_b = int(input_lengths[b]), int(target_lengths[b])
        losses.append(ctc_loss_single(log_probs[:T_b, b], targets[b, :U_b], blank))
    loss = torch.stack(losses)
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return (loss / target_lengths.clamp(min=1).to(loss.dtype)).mean()
    return loss
