# %% [markdown]
# # Lecture 01 · Audio & acoustic features: lab
#
# Build the ASR front-end by hand and check every step against a library twin: sampling and
# aliasing, framing and the STFT (`stft_naive` vs `torch.stft`), the mel scale and filterbank
# (vs `transformers`), log compression, Whisper's exact log-mel recipe (vs `WhisperFeatureExtractor`),
# CMVN and SpecAugment. CPU only, ~1-2 minutes; downloads one LibriSpeech utterance (a few MB) and
# the Whisper feature-extractor config (a few kB).
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/01_audio_features/README.md)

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
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from modern_asr.audio import (
    load_audio,
    log_mel,
    mel_filterbank,
    resample,
    spec_augment,
    stft_naive,
    to_wav_bytes,
)
from modern_asr.audio.features import hz_to_mel, mel_to_hz, power_spectrogram

torch.set_num_threads(min(8, os.cpu_count() or 1))
SR = 16_000
N_FFT, HOP = 400, 160  # 25 ms window, 10 ms hop at 16 kHz


def show_spec(ax, spec_db, title, sr=SR, hop=HOP, ylabel="frequency (Hz)", dyn_range=80.0):
    """Plot a (freq, frames) dB matrix with seconds / Hz axes, showing the top `dyn_range` dB."""
    n_bins, n_frames = spec_db.shape
    extent = [0, n_frames * hop / sr, 0, sr / 2]
    vmax = float(spec_db.max())
    im = ax.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=vmax - dyn_range,
        vmax=vmax,
    )
    ax.set(title=title, xlabel="time (s)", ylabel=ylabel)
    return im


def db(power, floor=1e-10):
    return 10 * torch.log10(torch.clamp(power, min=floor))


# %% [markdown]
# ## 1. A synthetic signal: chirp + harmonic "vowel"
#
# A linear chirp sweeps 100 Hz → 7.5 kHz in 2 s; then 1 s of a 150 Hz harmonic tone with a crude
# formant-like envelope (energy concentrated around 700 Hz and 1.2 kHz, like an /a/).

# %%
t = np.arange(2 * SR) / SR
f0, f1 = 100.0, 7_500.0
chirp = 0.5 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) / (2 * 2.0) * t**2))

tv = np.arange(SR) / SR
vowel = np.zeros_like(tv)
for k in range(1, 40):  # harmonics of 150 Hz, shaped by two "formants"
    fk = 150 * k
    gain = np.exp(-(((fk - 700) / 200) ** 2)) + 0.6 * np.exp(-(((fk - 1200) / 250) ** 2)) + 0.02
    vowel += gain * np.sin(2 * np.pi * fk * tv)
vowel = 0.5 * vowel / np.abs(vowel).max()
synth = np.concatenate([chirp, vowel]).astype(np.float32)

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
axes[0].plot(np.arange(synth.size) / SR, synth, lw=0.4)
axes[0].set(title="waveform", xlabel="time (s)")
show_spec(
    axes[1], db(power_spectrogram(torch.from_numpy(synth))), "power spectrogram (dB), 25 ms / 10 ms"
)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Sampling and aliasing: naive decimation vs polyphase resampling
#
# Make a 48 kHz chirp that sweeps 100 Hz → 20 kHz, then convert it to 16 kHz in two ways:
# (a) keep every 3rd sample, (b) `resample` (polyphase filter with an anti-aliasing low-pass).
# Everything above the new Nyquist frequency (8 kHz) must be removed *before* decimating;
# otherwise it folds back into the band as a fake, descending chirp.

# %%
SR_HI = 48_000
th = np.arange(2 * SR_HI) / SR_HI
chirp_hi = (0.5 * np.sin(2 * np.pi * (100 * th + (20_000 - 100) / (2 * 2.0) * th**2))).astype(
    np.float32
)

naive = chirp_hi[::3]  # aliasing!
proper = resample(chirp_hi, SR_HI, SR)  # up 1, down 3 with an anti-aliasing filter

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
show_spec(axes[0], db(power_spectrogram(torch.from_numpy(naive.copy()))), "naive x[::3]: aliasing")
show_spec(axes[1], db(power_spectrogram(torch.from_numpy(proper))), "resample(): alias suppressed")
plt.tight_layout()
plt.show()

# From t = 1 s on, the true chirp is above 8 kHz: ideally nothing should be left.
start = int(1.0 * SR)
e_naive, e_proper = np.mean(naive[start:] ** 2), np.mean(proper[start:] ** 2)
print(f"energy after t=1 s, naive   : {e_naive:.4f}")
print(f"energy after t=1 s, resample: {e_proper:.2e}  ({10 * np.log10(e_proper / e_naive):.0f} dB)")

# %% [markdown]
# **What to notice**: the naive version shows a "V": once the true frequency passes 8 kHz it
# reflects to 16 kHz − f. Those components are indistinguishable from real in-band sound. The
# resampled version keeps only a faint ghost of the alias, tens of dB down (a real filter has a finite
# transition band and stop-band attenuation; the plots show an 80 dB range).

# %% [markdown]
# ## 3. One real utterance, and the I/O path
#
# Stream one LibriSpeech test-clean utterance. If the Hub is unreachable, fall back to the synthetic
# signal so the rest of the lab still runs. Then round-trip it through 16-bit WAV bytes and
# `load_audio`, and simulate a telephone channel (16 kHz → 8 kHz → 16 kHz).

# %%
try:
    from modern_asr.bench.runner import iter_dataset
    from modern_asr.registry import datasets

    utt = next(iter_dataset(datasets()["librispeech-test-clean"], limit=1))
    speech, transcript = utt.audio[: 8 * SR], utt.text  # first 8 s are plenty
    print("utterance", utt.id, "| text:", transcript[:100], "...")
except Exception as err:
    print(f"could not stream LibriSpeech ({type(err).__name__}: {err}); using the synthetic signal")
    speech, transcript = synth, "(synthetic)"

print(
    f"{speech.size} samples = {speech.size / SR:.2f} s, dtype {speech.dtype}, "
    f"range [{speech.min():.3f}, {speech.max():.3f}]"
)

wav_bytes = to_wav_bytes(speech)  # float32 -> int16 PCM WAV in memory
back = load_audio(wav_bytes)  # -> mono float32 at 16 kHz
print(
    "WAV round trip max error, speech:",
    float(np.abs(back - speech).max()),
    "(LibriSpeech is already 16-bit, so it is exact)",
)
synth_back = load_audio(to_wav_bytes(synth))
print(
    "WAV round trip max error, synth :",
    float(np.abs(synth_back - synth).max()),
    "(16-bit quantization step is 1/32768 ≈ 3e-5)",
)

phone = resample(resample(speech, SR, 8_000), 8_000, SR)  # telephone bandwidth
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
show_spec(axes[0], db(power_spectrogram(torch.from_numpy(speech))), "16 kHz speech")
show_spec(
    axes[1],
    db(power_spectrogram(torch.from_numpy(phone))),
    "after 8 kHz round trip: band > 4 kHz gone",
)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice**: fricatives (/s/, /f/) put much of their energy above 4 kHz; the telephone
# version has nothing there. Upsampling back to 16 kHz does **not** restore it. A 16 kHz model fed
# 8 kHz-sourced audio sees an empty upper band it never saw in training.

# %% [markdown]
# ## 4. Framing and the STFT: `stft_naive` == `torch.stft`
#
# With `center=True`, a signal of N samples gives `1 + N // hop` frames.

# %%
x64 = torch.from_numpy(speech).double()
ours = stft_naive(x64, N_FFT, HOP)
ref = torch.stft(
    x64,
    N_FFT,
    HOP,
    window=torch.hann_window(N_FFT, dtype=torch.float64),
    center=True,
    pad_mode="reflect",
    return_complex=True,
)
print(
    "shape ours",
    tuple(ours.shape),
    "| torch",
    tuple(ref.shape),
    "| expected frames:",
    1 + speech.size // HOP,
    "| bins:",
    N_FFT // 2 + 1,
)
print("max |difference| (complex):", float((ours - ref).abs().max()))
torch.testing.assert_close(ours, ref)
torch.testing.assert_close(ours.abs() ** 2, power_spectrogram(x64, N_FFT, HOP))
print("stft_naive matches torch.stft ✓")

# %% [markdown]
# Window length trades time resolution against frequency resolution. Compare 5 ms, 25 ms and 64 ms
# windows on the first 2 s of the utterance, and look at why we taper frames with a Hann window.

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 7))
n = np.arange(N_FFT)
axes[0, 0].plot(n, torch.hann_window(N_FFT).numpy(), label="hann (periodic)")
axes[0, 0].plot(n, np.ones(N_FFT), label="rectangular")
axes[0, 0].set(title="windows, 400 samples", xlabel="sample")
axes[0, 0].legend()
seg = torch.from_numpy(speech[: 2 * SR])
for ax, n_fft, title in [
    (axes[0, 1], 80, "5 ms: sharp in time, blurry in frequency"),
    (axes[1, 0], 400, "25 ms (ASR default)"),
    (axes[1, 1], 1024, "64 ms: harmonics sharp, onsets smeared"),
]:
    show_spec(ax, db(power_spectrogram(seg, n_fft, 160)), title)
    ax.set_ylim(0, 4000)
plt.tight_layout()
plt.show()

# Leakage: a strong 1020 Hz tone (between two FFT bins) + a 40 dB weaker 1400 Hz tone, one frame.
tt = np.arange(N_FFT) / SR
pair = np.sin(2 * np.pi * 1020 * tt) + 0.01 * np.sin(2 * np.pi * 1400 * tt)
bins = np.fft.rfftfreq(N_FFT, 1 / SR)  # 40 Hz spacing
plt.figure(figsize=(8, 3))
for name, w in [("rectangular", np.ones(N_FFT)), ("hann", torch.hann_window(N_FFT).numpy())]:
    mag = 20 * np.log10(np.abs(np.fft.rfft(pair * w)) + 1e-12)
    mag -= mag.max()
    plt.plot(bins, mag, label=name)
    print(
        f"{name:<12} level at 1400 Hz: {mag[bins == 1400][0]:6.1f} dB | "
        f"at 3000 Hz (no tone): {mag[bins == 3000][0]:6.1f} dB"
    )
plt.axvline(1400, color="gray", ls=":")
plt.xlim(0, 4000)
plt.ylim(-120, 5)
plt.title("one 25 ms frame: 1020 Hz (0 dB) + 1400 Hz (-40 dB)")
plt.xlabel("Hz")
plt.ylabel("dB")
plt.legend()
plt.show()

# %% [markdown]
# **What to notice**: the 5 ms window shows individual glottal pulses as vertical lines; the 64 ms
# window resolves the pitch harmonics as horizontal stripes but smears onsets. 25 ms is the
# compromise: formants (vocal-tract resonances, which carry the phonetic identity) are clear and
# 10 ms events are still separable. For a high-pitched voice, harmonics may already show at 25 ms.
# With a rectangular window, leakage from the strong tone can bury the weak one; the Hann window
# trades a wider main lobe for much lower side lobes.

# %% [markdown]
# ## 5. The mel scale: Slaney vs HTK

# %%
f = torch.linspace(0, 8000, 801)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(f, hz_to_mel(f, "htk"), label="HTK: 2595 log10(1 + f/700)")
axes[0].plot(
    f,
    hz_to_mel(f, "slaney") * (hz_to_mel(8000.0, "htk") / hz_to_mel(8000.0, "slaney")),
    label="Slaney (rescaled to the same max)",
)
axes[0].axvline(1000, color="gray", ls=":")
axes[0].set(title="mel scales", xlabel="Hz", ylabel="mel")
axes[0].legend()

fb = mel_filterbank(N_FFT, 80, SR)  # (80, 201), Slaney scale + Slaney (equal-area) norm
freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
for m in range(0, 80, 3):
    axes[1].plot(freqs, fb[m].numpy(), lw=0.8)
axes[1].set(title="80 Slaney mel filters (every 3rd)", xlabel="Hz", ylabel="weight")
plt.tight_layout()
plt.show()

print(
    "1000 Hz ->",
    float(hz_to_mel(1000.0)),
    "Slaney mel;",
    float(hz_to_mel(1000.0, "htk")),
    "HTK mel",
)
print("round trip error:", float((mel_to_hz(hz_to_mel(f)) - f).abs().max()), "Hz")
centers = mel_to_hz(torch.linspace(hz_to_mel(0.0), hz_to_mel(8000.0), 82))[1:-1]
print("first 5 centre freqs (Hz):", [round(float(c)) for c in centers[:5]])
print("last 3 centre freqs (Hz):", [round(float(c)) for c in centers[-3:]])

# %% [markdown]
# Parity with the `transformers` implementation (the one Whisper's feature extractor uses):

# %%
try:
    from transformers.audio_utils import mel_filter_bank

    ref_fb = mel_filter_bank(
        num_frequency_bins=201,
        num_mel_filters=80,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm="slaney",
        mel_scale="slaney",
    )  # (201, 80)
    print("max |ours - transformers|:", float(np.abs(fb.numpy().T - ref_fb).max()))
    np.testing.assert_allclose(fb.numpy().T, ref_fb, atol=1e-6)
    print("mel_filterbank matches transformers.audio_utils.mel_filter_bank ✓")
except ImportError:
    print("transformers not installed: pip install 'modern-asr[hf]' to run this check")

# %% [markdown]
# **What to notice**: below 1 kHz the Slaney filters are equally spaced (every ~67 Hz); above,
# they widen geometrically. With Slaney normalization each triangle has the same *area*, so wide
# high-frequency filters are shorter.

# %% [markdown]
# ## 6. Log compression: two recipes

# %%
wave = torch.from_numpy(speech)
kaldi = log_mel(wave, style="kaldi_like")  # ln(mel + floor), shape (80, frames)
whisp = log_mel(wave, style="whisper")  # log10, clamp(max - 8), (x + 4) / 4
print("kaldi_like:", tuple(kaldi.shape), f"range [{kaldi.min():.1f}, {kaldi.max():.1f}]")
print(
    "whisper   :",
    tuple(whisp.shape),
    f"range [{whisp.min():.2f}, {whisp.max():.2f}]",
    "(one frame fewer: Whisper drops the last STFT frame)",
)

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
for ax, feats, title in [
    (axes[0], kaldi, "kaldi_like log-mel (natural log)"),
    (axes[1], whisp, "whisper log-mel (log10, dynamic range 8, scaled)"),
]:
    im = ax.imshow(
        feats.numpy(),
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, feats.shape[1] * HOP / SR, 0, 80],
    )
    ax.set(title=title, xlabel="time (s)", ylabel="mel bin")
    fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Whisper parity: `log_mel(style="whisper")` == `WhisperFeatureExtractor`
#
# Whisper always sees 30 s: the extractor pads the audio with zeros to 480,000 samples and returns
# (80, 3000). We pad the same way, compute in float64, and compare.

# %%
try:
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor(feature_size=80)  # default config = whisper-tiny ... large-v2
    clip = speech[: 30 * SR]
    ref_feats = fe(clip, sampling_rate=16000, return_tensors="np").input_features[0]
    padded = np.zeros(fe.n_samples, dtype=np.float32)
    padded[: clip.size] = clip
    ours_feats = log_mel(torch.from_numpy(padded).double(), style="whisper").float().numpy()
    diff = np.abs(ours_feats - ref_feats)
    print("shapes:", ours_feats.shape, ref_feats.shape)
    print(f"max |diff| = {diff.max():.2e}, mean |diff| = {diff.mean():.2e}")
    np.testing.assert_allclose(ours_feats, ref_feats, atol=2e-3)
    print("log_mel(style='whisper') matches WhisperFeatureExtractor ✓")

    # Pitfall: computing on the un-padded clip changes the shape *and* the last frames.
    unpadded = log_mel(torch.from_numpy(clip).double(), style="whisper").float().numpy()
    k = unpadded.shape[1]
    print(
        f"un-padded: shape {unpadded.shape}; first {k - 2} frames max |diff| vs padded:",
        f"{np.abs(unpadded[:, : k - 2] - ours_feats[:, : k - 2]).max():.2e}",
    )
except ImportError:
    print("transformers not installed: pip install 'modern-asr[hf]' to run this check")

# %% [markdown]
# **What to notice**: agreement is at float32 rounding level (the test suite uses `atol=2e-3`).
# The clamp is relative to the *loudest* frame of the 30 s window, so features depend on the whole
# window, not just on the local frame; padding with zeros does not move the max.

# %% [markdown]
# ## 8. CMVN: cepstral mean and variance normalization
#
# The toy dataset of Lecture 02 normalizes each utterance's features per mel bin
# (`(f - f.mean(0)) / (f.std(0) + 1e-5)`). See what it does to a loudness change.


# %%
def cmvn(feats_t_by_f: torch.Tensor) -> torch.Tensor:
    return (feats_t_by_f - feats_t_by_f.mean(0)) / (feats_t_by_f.std(0) + 1e-5)


fb80 = mel_filterbank(N_FFT, 80, SR)


def log_mel_tiny_floor(w: torch.Tensor) -> torch.Tensor:  # same as kaldi_like but floor 1e-12
    return torch.log(torch.clamp(fb80 @ power_spectrogram(w), min=1e-12)).T  # (frames, 80)


quiet, loud = log_mel_tiny_floor(wave), log_mel_tiny_floor(4.0 * wave)  # x4 amplitude = +12 dB
print(
    "tiny floor : mean |loud - quiet| raw =",
    f"{float((loud - quiet).abs().mean()):.4f}",
    "(ln 16 = 2.7726) | after CMVN max =",
    f"{float((cmvn(loud) - cmvn(quiet)).abs().max()):.1e}",
)

quiet, loud = log_mel(wave).T, log_mel(4.0 * wave).T  # kaldi_like: floor 1e-6 on mel power
floored = float((quiet <= np.log(1e-6) + 1e-6).float().mean())
print(
    "floor 1e-6 : mean |loud - quiet| raw =",
    f"{float((loud - quiet).abs().mean()):.4f}",
    "| after CMVN max =",
    f"{float((cmvn(loud) - cmvn(quiet)).abs().max()):.2f}",
    f"| {floored:.0%} of cells sit on the floor",
)

# %% [markdown]
# **What to notice**: a gain is an additive constant in the log domain (×4 in amplitude = ×16 in
# power = +ln 16), and per-utterance mean subtraction removes it exactly. A fixed channel filter
# (a microphone's colouring) is also an additive per-bin constant in the log domain and is removed
# the same way. The floor breaks the exactness: cells clamped at ln(1e-6) do not move with the
# gain, which is one reason Whisper uses a *relative* floor (max − 8) instead.

# %% [markdown]
# ## 9. SpecAugment

# %%
g = torch.Generator().manual_seed(0)
aug = spec_augment(
    kaldi, n_freq_masks=2, freq_width=15, n_time_masks=2, time_width_ratio=0.05, generator=g
)
fig, axes = plt.subplots(2, 1, figsize=(10, 6))
for ax, feats, title in [
    (axes[0], kaldi, "original"),
    (axes[1], aug, "SpecAugment: 2 freq + 2 time masks"),
]:
    ax.imshow(feats.numpy(), origin="lower", aspect="auto", cmap="magma")
    ax.set(title=title, xlabel="frame", ylabel="mel bin")
plt.tight_layout()
plt.show()
masked = (aug != kaldi).float().mean()
print(
    f"fraction of cells masked: {masked:.1%}  (masks are filled with the mean, {float(kaldi.mean()):.2f})"
)

# %% [markdown]
# **What to notice**: masks are applied to features, on the fly, during training only. The
# number and size of masks are random per call; pass a `torch.Generator` for reproducibility.

# %% [markdown]
# ## 10. Why 25 ms / 10 ms? Frame-rate arithmetic

# %%
for hop_ms in [10, 20, 40]:
    hop = SR * hop_ms // 1000
    frames = 1 + speech.size // hop
    print(
        f"hop {hop_ms:>2} ms -> {1000 // hop_ms:>3} frames/s -> {frames} frames for {speech.size / SR:.1f} s"
    )
print(
    "\nAt 10 ms, 1 s of fast speech (~15 characters) fits easily; at 40 ms you have 25 frames/s,",
    "\nclose to the character rate: this is the T >= U constraint you will meet in Lecture 02.",
)

# %% [markdown]
# ## Exercises
#
# See [Lecture 01 · Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/01_audio_features/README.md#11-exercises):
# plot the filters on a mel axis, change the hop and count frames, implement time warping,
# and compute MFCCs with a DCT.
