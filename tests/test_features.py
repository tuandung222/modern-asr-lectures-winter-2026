import numpy as np
import pytest
import torch

from modern_asr.audio.features import log_mel, mel_filterbank, power_spectrogram, stft_naive


def test_naive_stft_equals_torch_stft():
    torch.manual_seed(0)
    x = torch.randn(16000, dtype=torch.float64)
    ours = stft_naive(x).abs() ** 2
    torch.testing.assert_close(ours, power_spectrogram(x))


def test_mel_filterbank_matches_transformers():
    audio_utils = pytest.importorskip("transformers.audio_utils")
    ref = audio_utils.mel_filter_bank(
        num_frequency_bins=201,
        num_mel_filters=80,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    )
    np.testing.assert_allclose(mel_filterbank(400, 80).numpy().T, ref, atol=1e-6)


@pytest.mark.slow
def test_whisper_log_mel_matches_feature_extractor():
    transformers = pytest.importorskip("transformers")
    fe = transformers.WhisperFeatureExtractor(feature_size=80)
    rng = np.random.default_rng(0)
    wave = (0.1 * rng.standard_normal(16000 * 3)).astype(np.float32)
    ref = fe(wave, sampling_rate=16000, return_tensors="np").input_features[0]  # padded to 30 s
    padded = np.zeros(fe.n_samples, dtype=np.float32)
    padded[: wave.size] = wave
    ours = log_mel(torch.from_numpy(padded).double(), style="whisper").float().numpy()
    assert ours.shape == ref.shape == (80, 3000)
    np.testing.assert_allclose(ours, ref, atol=2e-3)
