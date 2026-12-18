import numpy as np
import pytest
import torch

from modern_asr.decoding.ctc import greedy_decode, prefix_beam_search
from modern_asr.losses.ctc import ctc_loss


@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
def test_ctc_matches_torch_values_and_grads(reduction):
    torch.manual_seed(0)
    T, B, C = 12, 3, 6
    logits = torch.randn(T, B, C, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[1, 2, 2], [3, 4, 0], [5, 0, 0]])  # note the repeated label 2 2
    in_len = torch.tensor([12, 10, 7])
    tgt_len = torch.tensor([3, 2, 1])

    ours = ctc_loss(logits.log_softmax(-1), targets, in_len, tgt_len, reduction=reduction)
    (g_ours,) = torch.autograd.grad(ours.sum(), logits)
    ref = torch.nn.functional.ctc_loss(
        logits.log_softmax(-1), targets, in_len, tgt_len, reduction=reduction
    )
    (g_ref,) = torch.autograd.grad(ref.sum(), logits)
    torch.testing.assert_close(ours, ref)
    torch.testing.assert_close(g_ours, g_ref)


def test_greedy_collapse():
    lp = np.log(np.eye(4)[[1, 1, 0, 1, 2, 2, 0, 0, 3]] * 0.97 + 0.01)
    assert greedy_decode(lp) == [1, 1, 2, 3]


def test_beam_beats_greedy_on_classic_example():
    # p(blank)=0.6, p(a)=0.4 on 2 frames: greedy says "", but P("a") = 0.64 > P("") = 0.36
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert greedy_decode(lp) == []
    best, score = prefix_beam_search(lp, beam_size=4)[0]
    assert best == (1,)
    assert np.exp(score) == pytest.approx(0.64)


def test_beam_with_lm_bias():
    lp = np.log(np.array([[0.1, 0.45, 0.45]]))
    favour_2 = lambda prefix, k: 0.0 if k == 2 else -5.0  # noqa: E731
    assert prefix_beam_search(lp, lm=favour_2, lm_weight=1.0)[0][0] == (2,)
