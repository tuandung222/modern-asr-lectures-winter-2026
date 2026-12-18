import pytest
import torch

from modern_asr.labs.toy_ctc import train_toy_ctc
from modern_asr.models.conformer import ConformerCTC, chunk_attention_mask
from modern_asr.registry import datasets, load_backend, models, resolve_model


def test_chunk_mask():
    m = chunk_attention_mask(6, chunk=2, left_chunks=0)
    assert not m[3, 2]  # same chunk visible
    assert not m[3, 3]
    assert m[3, 4]  # future chunk blocked
    assert m[3, 1]  # older chunk blocked when left_chunks=0


def test_chunked_model_is_causal_across_chunks():
    torch.manual_seed(0)
    model = ConformerCTC(
        vocab_size=5, n_mels=40, d_model=32, n_layers=2, heads=2, chunk_size=4
    ).eval()
    x = torch.randn(1, 200, 40)
    lengths = torch.tensor([200])
    y1, _ = model(x, lengths)
    x2 = x.clone()
    x2[:, 150:] = torch.randn(1, 50, 40)  # change only the future
    y2, _ = model(x2, lengths)
    # outputs for early chunks must not depend on the future audio
    torch.testing.assert_close(y1[:, :20], y2[:, :20])


@pytest.mark.slow
def test_toy_training_learns_quickly():
    r = train_toy_ctc(steps=60, batch_size=8, log_every=0)
    assert r.final_loss < 1.5


def test_registries_load():
    assert "whisper-large-v3-turbo" in models()
    assert "librispeech-test-clean" in datasets()
    assert resolve_model("hf:openai/whisper-tiny").backend == "hf"
    assert load_backend("dummy").transcribe(torch.zeros(16000).numpy()).audio_seconds == 1.0
