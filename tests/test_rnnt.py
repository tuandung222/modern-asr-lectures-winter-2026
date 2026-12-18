import pytest
import torch

from modern_asr.losses.rnnt import rnnt_loss_bruteforce, rnnt_loss_single


@pytest.mark.parametrize(("T", "U"), [(1, 0), (1, 2), (3, 2), (4, 3)])
def test_rnnt_dp_equals_bruteforce(T, U):
    torch.manual_seed(T * 10 + U)
    V = 5
    lp = torch.randn(T, U + 1, V, dtype=torch.float64).log_softmax(-1)
    target = torch.randint(1, V, (U,))
    torch.testing.assert_close(rnnt_loss_single(lp, target), rnnt_loss_bruteforce(lp, target))


def test_rnnt_matches_torchaudio_if_available():
    F = pytest.importorskip("torchaudio.functional")
    if not hasattr(F, "rnnt_loss"):
        pytest.skip("torchaudio without rnnt_loss")
    torch.manual_seed(0)
    T, U, V = 6, 3, 7
    logits = torch.randn(1, T, U + 1, V)
    target = torch.randint(1, V, (1, U), dtype=torch.int32)
    ref = F.rnnt_loss(
        logits,
        target,
        torch.tensor([T], dtype=torch.int32),
        torch.tensor([U], dtype=torch.int32),
        blank=0,
        reduction="sum",
    )
    ours = rnnt_loss_single(logits[0].log_softmax(-1), target[0].long())
    torch.testing.assert_close(ours, ref, atol=1e-4, rtol=1e-4)
