"""Acoustic front-end from scratch: framing -> window -> |FFT|^2 -> mel filterbank -> log.

Every function here has a library twin (torch.stft, torchaudio/librosa mel banks, Whisper's
feature extractor); the tests check that we match them numerically.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

# ----------------------------------------------------------------------------- mel scale


def hz_to_mel(f: torch.Tensor, scale: Literal["slaney", "htk"] = "slaney") -> torch.Tensor:
    """HTK: 2595 log10(1 + f/700). Slaney (librosa/Whisper default): linear < 1 kHz, log above."""
    f = torch.as_tensor(f, dtype=torch.float64)
    if scale == "htk":
        return 2595.0 * torch.log10(1.0 + f / 700.0)
    f_sp, min_log_hz = 200.0 / 3.0, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    mel = f / f_sp
    return torch.where(
        f >= min_log_hz,
        min_log_mel + torch.log(torch.clamp(f, min=1e-10) / min_log_hz) / logstep,
        mel,
    )


def mel_to_hz(m: torch.Tensor, scale: Literal["slaney", "htk"] = "slaney") -> torch.Tensor:
    m = torch.as_tensor(m, dtype=torch.float64)
    if scale == "htk":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    f_sp, min_log_hz = 200.0 / 3.0, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    return torch.where(
        m >= min_log_mel, min_log_hz * torch.exp(logstep * (m - min_log_mel)), f_sp * m
    )


def mel_filterbank(
    n_fft: int,
    n_mels: int,
    sample_rate: int = 16_000,
    f_min: float = 0.0,
    f_max: float | None = None,
    scale: Literal["slaney", "htk"] = "slaney",
    norm: Literal["slaney"] | None = "slaney",
) -> torch.Tensor:
    """Triangular filters, shape (n_mels, n_fft // 2 + 1). Matches librosa.filters.mel."""
    f_max = f_max if f_max is not None else sample_rate / 2
    fft_freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1, dtype=torch.float64)
    m_lo, m_hi = float(hz_to_mel(f_min, scale)), float(hz_to_mel(f_max, scale))
    mels = torch.linspace(m_lo, m_hi, n_mels + 2, dtype=torch.float64)
    mel_f = mel_to_hz(mels, scale)
    fdiff = torch.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = torch.clamp(torch.minimum(lower, upper), min=0.0)
    if norm == "slaney":  # equal-area triangles
        weights *= (2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.float()


# ----------------------------------------------------------------------------- STFT


def stft_naive(wave: torch.Tensor, n_fft: int = 400, hop: int = 160) -> torch.Tensor:
    """Didactic STFT: reflect-pad, slice frames, Hann window, rFFT. Returns complex (freq, frames)."""
    pad = n_fft // 2
    x = torch.nn.functional.pad(wave[None, None], (pad, pad), mode="reflect")[0, 0]
    frames = x.unfold(0, n_fft, hop)  # (n_frames, n_fft)
    window = torch.hann_window(n_fft, periodic=True, dtype=wave.dtype)
    return torch.fft.rfft(frames * window, dim=-1).T


def power_spectrogram(wave: torch.Tensor, n_fft: int = 400, hop: int = 160) -> torch.Tensor:
    """|STFT|^2 using the optimized torch.stft (same numbers as stft_naive)."""
    window = torch.hann_window(n_fft, periodic=True, dtype=wave.dtype, device=wave.device)
    spec = torch.stft(
        wave, n_fft, hop, window=window, center=True, pad_mode="reflect", return_complex=True
    )
    return spec.abs() ** 2


def log_mel(
    wave: torch.Tensor,
    sample_rate: int = 16_000,
    n_fft: int = 400,
    hop: int = 160,
    n_mels: int = 80,
    style: Literal["kaldi_like", "whisper"] = "kaldi_like",
) -> torch.Tensor:
    """Log-mel features, shape (n_mels, frames).

    - ``kaldi_like``: natural log of mel power with a floor (what most CTC/transducer recipes use,
      usually followed by per-utterance or global mean/variance normalization).
    - ``whisper``: Whisper's exact recipe: drop last frame, log10, clamp to (max - 8), (x + 4) / 4.
    """
    fb = mel_filterbank(n_fft, n_mels, sample_rate).to(wave.device, wave.dtype)
    power = power_spectrogram(wave, n_fft, hop)
    mel = fb @ power
    if style == "whisper":
        mel = mel[:, :-1]
        logspec = torch.log10(torch.clamp(mel, min=1e-10))
        logspec = torch.maximum(logspec, logspec.max() - 8.0)
        return (logspec + 4.0) / 4.0
    return torch.log(torch.clamp(mel, min=1e-6))


def spec_augment(
    feats: torch.Tensor,
    n_freq_masks: int = 2,
    freq_width: int = 15,
    n_time_masks: int = 2,
    time_width_ratio: float = 0.05,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """SpecAugment (Park et al., 2019) without time warping. feats: (n_mels, frames)."""
    out = feats.clone()
    n_mels, n_frames = out.shape
    fill = out.mean()
    for _ in range(n_freq_masks):
        w = int(torch.randint(0, freq_width + 1, (1,), generator=generator))
        f0 = int(torch.randint(0, max(1, n_mels - w), (1,), generator=generator))
        out[f0 : f0 + w, :] = fill
    max_t = max(1, int(time_width_ratio * n_frames))
    for _ in range(n_time_masks):
        w = int(torch.randint(0, max_t + 1, (1,), generator=generator))
        t0 = int(torch.randint(0, max(1, n_frames - w), (1,), generator=generator))
        out[:, t0 : t0 + w] = fill
    return out
