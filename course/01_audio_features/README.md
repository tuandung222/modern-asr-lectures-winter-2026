# Lecture 01 · Audio & acoustic features 🧪

> **Level** beginner · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 00, the discrete Fourier transform at the level of "a sum of complex exponentials" ·
> **Runtime** CPU · _Last updated: 2026-12-18 23:16 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/01_audio_features.ipynb)

**Code:** [`src/modern_asr/audio/features.py`](../../src/modern_asr/audio/features.py),
[`audio/io.py`](../../src/modern_asr/audio/io.py) · **Tests:** [`tests/test_features.py`](../../tests/test_features.py)

## Learning objectives
- **Explain** sampling, the Nyquist frequency and aliasing, and **resample** audio without aliasing.
- **Derive** the short-time Fourier transform from framing + windowing + FFT, and **verify** a
  from-scratch STFT against `torch.stft`.
- **Construct** a mel filterbank from the Slaney or HTK mel scale and **match** the reference
  implementation numerically.
- **Reproduce** Whisper's log-mel recipe exactly and justify every constant (16 kHz, 400, 160, 80,
  `max − 8`, `(x + 4) / 4`).
- **Apply** CMVN and SpecAugment and **predict** their effect on a spectrogram.

## 1. Motivation

A microphone gives you 16,000 numbers per second. Speech content (which phone, which word) lives in
how the *spectrum* of that signal changes over time: where the vocal-tract resonances (formants)
are, whether there is broadband noise from a fricative, whether the signal is voiced. Almost every
supervised ASR model in 2026, from Whisper to Parakeet to Qwen3-ASR's audio encoder, starts by
turning the waveform into a **log-mel spectrogram**: about 100 vectors per second, 80 or 128
numbers each.

This lecture builds that front-end from scratch:

```mermaid
flowchart LR
    A["waveform<br/>16 kHz float32"] --> B["frames<br/>25 ms every 10 ms"]
    B --> C["× Hann window"]
    C --> D["|rFFT|²<br/>201 bins"]
    D --> E["mel filterbank<br/>80 × 201"]
    E --> F["log"]
    F --> G["normalize<br/>CMVN or Whisper scaling"]
    G --> H["SpecAugment<br/>(training only)"]
    H --> I["encoder"]
```

Every function in `features.py` has a library twin, and the tests check that we match it. A
mismatch here does not crash anything: it silently costs WER, which is why it is worth getting
every constant right once.

## 2. Sampling, Nyquist and resampling

### 2.1 The sampling theorem
Sampling a continuous signal $x(t)$ every $1/f_s$ seconds keeps all its information if it contains
no energy at or above the **Nyquist frequency** $f_s/2$. Anything above it is not lost silently: it
**aliases**, i.e. reappears at a wrong in-band frequency. A component at frequency $f$ shows up at

$$f_\text{alias} = \left| f - k f_s \right| \quad\text{for the integer } k \text{ that puts it in } [0, f_s/2].$$

At $f_s = 16$ kHz a 10 kHz tone becomes a 6 kHz tone, indistinguishable from a real 6 kHz tone.

**Why 16 kHz?** Telephone speech is sampled at 8 kHz and keeps roughly 300-3400 Hz; it is
intelligible, but fricatives such as /s/ and /f/ put much of their energy above 4 kHz. Sampling at
16 kHz keeps everything up to 8 kHz, which covers the cues that matter for recognition at half the
cost of 32 kHz. LibriSpeech, FLEURS (as used here) and the model families in this course all work at
16 kHz mono, so it is the lingua franca: `DEFAULT_SR = 16_000` in `audio/io.py`.

### 2.2 Resampling correctly
To change the rate by a rational factor $L/M$: upsample by $L$ (insert zeros), low-pass filter at
the lower of the two Nyquist frequencies, downsample by $M$ (keep every $M$-th sample). The
low-pass is the important part. **Dropping samples without filtering first aliases everything
between the new and the old Nyquist frequency into the band.** A polyphase implementation does the
same computation without ever materializing the zero-stuffed signal.

#### Code walkthrough: `resample` and `load_audio`
`src/modern_asr/audio/io.py`:

```python
def resample(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling (anti-aliased), e.g. 44.1k -> 16k = up 160 / down 441."""
    if orig_sr == target_sr:
        return x.astype(np.float32, copy=False)
    g = gcd(orig_sr, target_sr)
    return resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)
```

- 44,100 → 16,000: $\gcd = 100$, so up 160, down 441. 48,000 → 16,000 is up 1, down 3.
- `scipy.signal.resample_poly` designs the anti-aliasing FIR filter itself (a Kaiser-windowed
  low-pass by default) and applies it in polyphase form.

```python
def load_audio(source: AudioSource, sample_rate: int = DEFAULT_SR) -> np.ndarray:
    """Load a file path or raw bytes into mono float32 at ``sample_rate``."""
    try:
        handle = io.BytesIO(bytes(source)) if isinstance(source, bytes | bytearray) else source
        data, sr = sf.read(handle, dtype="float32", always_2d=True)
    except Exception:  # libsndfile cannot read it (mp3 on old builds, m4a, webm...) -> ffmpeg
        return ffmpeg_decode(source, sample_rate)
    return resample(data.mean(axis=1), sr, sample_rate)
```

- `dtype="float32"` makes soundfile scale integer PCM into [-1, 1]; `always_2d=True` gives
  `(samples, channels)` even for mono, so `mean(axis=1)` is the stereo → mono downmix.
- Anything libsndfile cannot read falls back to `ffmpeg -ac 1 -ar 16000 -f f32le`, which does the
  same three things (decode, downmix, resample) in one process.

## 3. Framing, windows and the STFT

### 3.1 Why short frames
Speech is not stationary, but the vocal tract moves slowly compared with the waveform: over
roughly 10-30 ms its shape, and hence the spectrum, is approximately constant. So we cut the signal
into short overlapping **frames** and take a spectrum of each. ASR uses a **25 ms** window
($N = 400$ samples at 16 kHz) advanced by a **10 ms** hop ($H = 160$), i.e. **100 frames per
second**.

### 3.2 The short-time Fourier transform
With `center=True`, frame $t$ is centred on sample $tH$ (the signal is reflect-padded by $N/2$ on
both sides). With a window $w$:

$$X_t[k] = \sum_{n=0}^{N-1} w[n]\, x[tH + n - N/2]\, e^{-j 2\pi k n / N},
\qquad k = 0, \dots, N/2.$$

- A real signal has a conjugate-symmetric spectrum, so only $N/2 + 1 = 201$ bins are kept (`rfft`).
- Bin spacing is $f_s / N = 40$ Hz; bin $k$ is at $40k$ Hz, up to 8000 Hz.
- A signal of $S$ samples gives $1 + \lfloor S / H \rfloor$ frames (e.g. 1 s → 101 frames).
- The **power spectrogram** is $P_t[k] = |X_t[k]|^2$.

### 3.3 Windows and leakage
Cutting a frame out with a rectangle multiplies the signal by a box, which convolves its spectrum
with a sinc: energy from a strong component **leaks** into distant bins through high side lobes. A
tapered window trades a wider main lobe for much lower side lobes. ASR front-ends use the **Hann**
window (Kaldi defaults to the closely related "Povey" window):

$$w[n] = \tfrac12 - \tfrac12 \cos\!\left(\frac{2\pi n}{N}\right), \quad n = 0, \dots, N-1$$

(the "periodic" form, which is what `torch.hann_window(N, periodic=True)` returns).

Window length sets the time/frequency trade-off: 5 ms shows individual glottal pulses but blurs
frequency; 64 ms resolves individual pitch harmonics but smears onsets. 25 ms resolves the formant
structure, which carries phonetic identity, and still separates events 10 ms apart. The notebook
shows all three.

#### Code walkthrough: `stft_naive` and `power_spectrogram`
`src/modern_asr/audio/features.py`:

```python
def stft_naive(wave: torch.Tensor, n_fft: int = 400, hop: int = 160) -> torch.Tensor:
    """Didactic STFT: reflect-pad, slice frames, Hann window, rFFT. Returns complex (freq, frames)."""
    pad = n_fft // 2
    x = torch.nn.functional.pad(wave[None, None], (pad, pad), mode="reflect")[0, 0]
    frames = x.unfold(0, n_fft, hop)  # (n_frames, n_fft)
    window = torch.hann_window(n_fft, periodic=True, dtype=wave.dtype)
    return torch.fft.rfft(frames * window, dim=-1).T
```

- `F.pad(..., mode="reflect")` needs a batch and channel dimension, hence `wave[None, None]` and
  `[0, 0]`. Reflect padding is the `center=True` convention of `torch.stft` and Whisper.
- `unfold(0, n_fft, hop)` is the framing step as a strided view: no copy, shape `(frames, 400)`.
- `rfft` over the last axis gives `(frames, 201)`; `.T` returns the `(freq, frames)` layout that
  `torch.stft` uses.

```python
def power_spectrogram(wave: torch.Tensor, n_fft: int = 400, hop: int = 160) -> torch.Tensor:
    """|STFT|^2 using the optimized torch.stft (same numbers as stft_naive)."""
    window = torch.hann_window(n_fft, periodic=True, dtype=wave.dtype, device=wave.device)
    spec = torch.stft(
        wave, n_fft, hop, window=window, center=True, pad_mode="reflect", return_complex=True
    )
    return spec.abs() ** 2
```

The test `test_naive_stft_equals_torch_stft` asserts the two agree to float64 precision; in the
notebook they agree to the last bit on a real utterance.

## 4. The mel scale and the filterbank

### 4.1 Two mel scales
Human pitch perception is roughly linear at low frequencies and logarithmic at high ones. The
**mel** scale (Stevens, Volkmann & Newman, 1937) models this, and two formulas are in common use:

| Scale | Formula | Used by |
|---|---|---|
| **HTK** | $m = 2595 \log_{10}(1 + f/700)$ | HTK, Kaldi (as $1127 \ln(1 + f/700)$, the same curve), `torchaudio` defaults |
| **Slaney** | $m = \dfrac{f}{200/3}$ for $f < 1000$; $\;m = 15 + \dfrac{\ln(f/1000)}{\ln(6.4)/27}$ for $f \ge 1000$ | Slaney's Auditory Toolbox, `librosa` default, **Whisper** |

The Slaney scale is exactly linear below 1 kHz (1000 Hz = 15 mel) and exactly logarithmic above;
HTK is a smooth curve with the knee near 700 Hz. They give different filter positions, so features
computed with one are **not** interchangeable with the other.

### 4.2 Triangular filters
Pick $M$ filters (80 is the common default; Whisper large-v3 uses 128). Space $M + 2$ points evenly
on the mel scale between $f_\text{min}$ and $f_\text{max}$, convert them back to Hz:
$f_0 < f_1 < \dots < f_{M+1}$. Filter $m$ is a triangle that rises from $f_{m-1}$ to a peak at $f_m$
and falls to $f_{m+1}$:

$$H_m(f) = \max\!\left(0,\; \min\!\left(\frac{f - f_{m-1}}{f_m - f_{m-1}},\; \frac{f_{m+1} - f}{f_{m+1} - f_m}\right)\right).$$

With **Slaney normalization** each triangle is scaled by $2 / (f_{m+1} - f_{m-1})$ so all filters
have the same area: wide high-frequency filters are correspondingly lower. The mel energies are a
matrix product, $\mathbf{M} = \mathbf{H}\,\mathbf{P}$ with $\mathbf{H} \in \mathbb{R}^{80 \times 201}$.

At 16 kHz with 80 Slaney filters, the first centres sit about 37 Hz apart (37, 74, 112, 149… Hz),
while the last three are at about 7129, 7409 and 7699 Hz (computed in the notebook). Low
frequencies, where formants F1 and F2 live, get fine resolution.

#### Code walkthrough: `hz_to_mel` and `mel_filterbank`
`src/modern_asr/audio/features.py`:

```python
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
```

`f_sp = 200/3` Hz per mel below 1 kHz; above, each mel step is a constant ratio
$6.4^{1/27} \approx 1.071$ in frequency. The `clamp` only protects `log(0)` in the branch that
`torch.where` discards.

```python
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
```

- `mel_f` holds the $M + 2$ edge frequencies $f_0 \dots f_{M+1}$.
- `ramps[i, k]` is $f_i$ minus the frequency of FFT bin $k$. `lower` is the rising edge $(\text{bin} - f_{m-1}) / (f_m - f_{m-1})$
  and `upper` the falling edge; their minimum, clamped at 0, is exactly $H_m$ above. This is the
  same vectorized construction as `librosa.filters.mel`.
- Everything is computed in float64 and cast to float32 at the end; the test checks the result
  against `transformers.audio_utils.mel_filter_bank` with `atol=1e-6`.

## 5. Log compression, and Whisper's exact recipe

### 5.1 Why a log
Loudness perception is roughly logarithmic, and the log turns multiplicative effects into additive
ones: an overall gain $g$ becomes $+\ln g^2$ on every mel bin, and a fixed channel response
(microphone colouring) becomes a per-bin constant. Both can then be removed by subtracting a mean
(Section 6). The log also compresses a dynamic range of many orders of magnitude into something a
network can digest.

A floor is needed because silent bins can be exactly 0. Kaldi adds dither noise; our `kaldi_like`
style clamps at $10^{-6}$:

$$F = \ln\big(\max(\mathbf{M}, 10^{-6})\big)$$

(Only the log matches Kaldi: real Kaldi `fbank` also applies pre-emphasis 0.97, DC removal, a Povey
window and a 512-point FFT by default. Lecture 03's models do not need those.)

### 5.2 Whisper's recipe
Whisper's front-end (Radford et al., 2023) is: 16 kHz audio, padded or trimmed to **30 s**
(480,000 samples); 25 ms Hann window, 10 ms hop; power spectrum; 80 Slaney mel filters (128 for
large-v3); then

$$L = \log_{10}\big(\max(\mathbf{M}, 10^{-10})\big), \qquad L \leftarrow \max\big(L,\ \max(L) - 8\big), \qquad \text{features} = \frac{L + 4}{4}.$$

Every constant has a reason:

| Constant | Meaning |
|---|---|
| drop the last STFT frame | 480,000 / 160 + 1 = 3001 frames → exactly **3000** (the encoder expects 3000 frames) |
| `log10`, floor `1e-10` | log in "bels"; floor = −100 dB |
| `max − 8` | keep a **relative** dynamic range of 8 bels = 80 dB below the loudest bin of the 30 s window |
| `(x + 4) / 4` | rough global scaling to about [−1, 1] (the paper says the input is scaled "to be between -1 and 1 with approximately zero mean") |

Because the floor is relative to the loudest bin, Whisper features do not depend on the absolute
recording level at the bottom of the range, unlike a fixed floor.

#### Code walkthrough: `log_mel`
`src/modern_asr/audio/features.py`:

```python
    fb = mel_filterbank(n_fft, n_mels, sample_rate).to(wave.device, wave.dtype)
    power = power_spectrogram(wave, n_fft, hop)
    mel = fb @ power
    if style == "whisper":
        mel = mel[:, :-1]
        logspec = torch.log10(torch.clamp(mel, min=1e-10))
        logspec = torch.maximum(logspec, logspec.max() - 8.0)
        return (logspec + 4.0) / 4.0
    return torch.log(torch.clamp(mel, min=1e-6))
```

- `fb @ power`: `(80, 201) @ (201, frames)` → `(80, frames)`.
- `mel[:, :-1]` is Whisper's dropped last frame.
- `logspec.max()` is a single scalar over the whole input, so the output depends on the *whole*
  window. The slow test `test_whisper_log_mel_matches_feature_extractor` pads 3 s of noise to 30 s
  and matches `transformers.WhisperFeatureExtractor` within `atol=2e-3`; on a real utterance the
  notebook measures a max difference around 3e-5.

## 6. Normalization: CMVN

Cepstral mean and variance normalization (the name comes from MFCCs, but it is applied to log-mels
too) standardizes each feature dimension $d$:

$$\hat F_{t,d} = \frac{F_{t,d} - \mu_d}{\sigma_d + \epsilon}.$$

- **Per-utterance** statistics remove gain and channel effects of that recording exactly (they are
  additive constants in the log domain), at the cost of needing the whole utterance (or a running
  estimate when streaming).
- **Global** statistics, computed once on the training set, keep absolute level information and work
  frame by frame; this suits streaming.
- Whisper does neither: its fixed `(x + 4) / 4` scaling plus the relative floor play that role.

The toy dataset of Lecture 02 uses per-utterance CMVN, one line in `src/modern_asr/data/toy.py`:

```python
            f = log_mel(torch.from_numpy(wave), self.sample_rate, n_mels=n_mels).T  # (T, n_mels)
            feats.append((f - f.mean(0)) / (f.std(0) + 1e-5))  # per-utterance CMVN
```

The notebook checks the claim: amplifying a LibriSpeech utterance by ×4 shifts every raw log-mel
cell by exactly $\ln 16 \approx 2.77$, and CMVN removes it to ~1e-6, **if** the floor is negligible.
With the `kaldi_like` floor of $10^{-6}$, 14 % of the cells of that utterance sit on the floor, do
not move with the gain, and CMVN no longer cancels it exactly.

## 7. SpecAugment

SpecAugment (Park et al., 2019) augments the **features**, not the audio, on the fly during
training:

- **frequency masking**: set $f \sim U[0, F]$ consecutive mel bins to a constant, $m_F$ times;
- **time masking**: set $t \sim U[0, T]$ consecutive frames to a constant, $m_T$ times;
- **time warping**: stretch the spectrogram around a random point (the paper found it the least
  important of the three).

It forces the model to use redundant cues (a masked formant can be inferred from the others, a
masked 50 ms from context). With it, the paper reports state-of-the-art LibriSpeech and
Switchboard results for an attention-based end-to-end model at the time, with no change to the
model itself. For large datasets, Park et al. (2020) made the time-mask size
proportional to utterance length ("adaptive" masking).

#### Code walkthrough: `spec_augment`
`src/modern_asr/audio/features.py`:

```python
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
```

- Masks are filled with the utterance mean. On CMVN-normalized features that mean is ≈ 0, the value
  the original paper uses.
- Time-mask width is a fraction of the utterance (`time_width_ratio=0.05`), the adaptive variant;
  frequency width is absolute (`freq_width=15` bins).
- A mask can have width 0, and masks may overlap, so the masked fraction varies per call (about 26 %
  of cells in the notebook's example). Pass a `torch.Generator` for reproducible plots.
- Time warping is not implemented: it is Exercise 3.

## 8. Design choices in one place

| Choice | Value | Why |
|---|---|---|
| Sample rate | 16 kHz | keeps 0-8 kHz (fricatives), the standard of training corpora; 8 kHz loses > 4 kHz |
| Window | 25 ms (400) | vocal tract ≈ stationary; resolves formants; a few pitch periods per frame |
| Hop | 10 ms (160) | 100 frames/s; follows fast transitions (bursts, onsets); models subsample 4-8× later |
| Window shape | Hann | low side lobes → little leakage between formants |
| Filters | 80 mel (128 for Whisper large-v3) | perceptual spacing; fine at low frequencies where F1/F2 live |
| Compression | log | gain and channel become additive; huge dynamic range compressed |
| Normalization | CMVN or Whisper scaling | removes recording-level effects; stabilizes optimization |
| Augmentation | SpecAugment | cheap, strong regularizer on features |

**Why not MFCCs?** MFCCs (Davis & Mermelstein, 1980) apply a DCT to the log-mels and keep about 13
coefficients, decorrelating them for diagonal-covariance Gaussian models. Neural networks do not need
decorrelated inputs and benefit from the extra detail, so "fbank" (log-mel) features replaced MFCCs.

**Why not raw waveform?** Self-supervised models such as wav2vec 2.0 (Baevski et al., 2020) learn
their front-end: a convolutional encoder with a receptive field of 400 samples (25 ms) and a stride
of 320 (20 ms), which is the same framing idea, learned (Lecture 07). Log-mels remain the default for
supervised models because they are cheap, robust and well understood.

**Frame rate and CTC.** CTC (Lecture 02) needs at least as many output frames as output tokens
(plus one per repeated label). 100 frames/s leaves room for 4× or 8× subsampling in the encoder
(25 or 12.5 frames/s) while staying above the rate of characters or subword tokens in speech.

## 9. Lab

Notebook: [`notebooks/01_audio_features.ipynb`](../../notebooks/01_audio_features.ipynb) (source
[`notebooks/py/01_audio_features.py`](../../notebooks/py/01_audio_features.py)). CPU, 1-2 minutes;
streams one LibriSpeech utterance (falls back to a synthetic signal if offline) and fetches nothing
else large.

1. **Synthetic signal**: a 100 Hz → 7.5 kHz chirp plus a harmonic "vowel"; waveform and spectrogram.
2. **Aliasing**: a 48 kHz chirp to 20 kHz, converted to 16 kHz by `x[::3]` (a "V"-shaped alias) and
   by `resample` (the alias suppressed; our run: −68 dB residual energy).
3. **I/O**: one real utterance, a round trip through 16-bit WAV bytes and `load_audio` (exact for
   LibriSpeech, which is already 16-bit; ≈ 3e-5 for the float synthetic signal), and a simulated
   telephone channel (the band above 4 kHz disappears).
4. **STFT parity**: `stft_naive` vs `torch.stft` (`assert_close` passes; max difference 0.0 in our
   run), frame-count formula, window lengths 5/25/64 ms, and spectral leakage of rectangular vs Hann
   windows.
5. **Mel scale**: HTK vs Slaney curves, the 80 filters, centre frequencies, parity with
   `transformers.audio_utils.mel_filter_bank` (max difference ~1e-9).
6. **Log compression**: `kaldi_like` vs `whisper` log-mels side by side.
7. **Whisper parity**: `log_mel(style="whisper")` vs `WhisperFeatureExtractor` on the padded 30 s
   window, plus what changes when you forget the padding (the shape, and the last frames).
8. **CMVN**: gain invariance, with and without the floor problem.
9. **SpecAugment**: before/after plot.
10. **Frame-rate arithmetic**: hops of 10/20/40 ms and what they mean for $T \ge U$.

Equivalent commands:

```bash
uv run pytest tests/test_features.py              # STFT + filterbank parity (filterbank test needs [hf])
uv run pytest tests/test_features.py -m slow      # + Whisper feature-extractor parity
```

## 10. Common pitfalls
- **Naive decimation.** `x[::3]` or `x[::2]` aliases. Always resample with a filter (`resample`,
  `torchaudio.functional.resample`, ffmpeg). Detect it: a spectrogram with mirror-image structure, or
  high-pitched content folded into the low band.
- **Library defaults that silently resample.** `librosa.load` resamples to 22,050 Hz unless you pass
  `sr=None` or `sr=16000`. Check `len(audio) / sr` against the real duration.
- **HTK vs Slaney mismatch.** `torchaudio.transforms.MelSpectrogram` defaults to the HTK scale and no
  normalization; `librosa` and Whisper use Slaney with Slaney normalization. Features from one do not
  match a model trained on the other. Compare the filterbank matrices, not just their shapes.
- **Power vs magnitude, ln vs log10.** Squared magnitude vs magnitude is a factor of 2 in the log
  domain; ln vs log10 a factor of 2.303. Both change feature scale without any error message.
- **`center=True` vs `center=False`.** Changes the frame count and shifts every frame by half a
  window. Timestamps computed with the wrong convention are off by 12.5 ms.
- **Un-padded Whisper features.** The Whisper encoder expects exactly 3000 frames (30 s); computing
  features on the bare clip gives a different shape, and the last frames differ because reflect
  padding sees the end of the clip instead of zeros.
- **SpecAugment at inference.** Augmentation must be off in evaluation (`model.eval()` does not
  disable a function you call in your data pipeline).
- **float64 vs float32.** Parity tests should run in float64; in float32 expect differences around
  1e-5 to 1e-4 in log-mel values. Do not tighten tolerances below that.
- **8 kHz audio upsampled to 16 kHz.** The format is right but the upper band is empty; WER can drop
  sharply on telephone audio. Consider models or fine-tuning for narrowband speech.

## 11. Exercises
1. ★ Plot the 80 mel triangles against a mel-scaled x-axis instead of Hz. What do they look like
   now? Why are the high-frequency ones wider in Hz and lower in height?
   <details><summary>Hint</summary>On the mel axis they are identical, evenly spaced triangles. In Hz
   the spacing grows geometrically above 1 kHz; Slaney normalization keeps the area constant, so
   wider means lower.</details>
2. ★ Change `hop` to 320 (20 ms). How many frames does a 5 s utterance give? The toy model of
   Lecture 02 subsamples 4×: what is its output frame rate now, and what happens to an utterance
   with 6 symbols including two repeats in 0.3 s?
   <details><summary>Hint</summary>1 + 80000 // 320 = 251 frames; 4× subsampling → 80 ms per
   output frame, 12.5 per second. CTC needs T ≥ U + repeats; 0.3 s gives only about 3-4 output
   frames, fewer than the 8 required.</details>
3. ★★ Implement time warping (the third SpecAugment policy): pick a centre frame $t_0$ and a
   shift $w$, then resample the time axis so that $t_0$ moves to $t_0 + w$
   (`torch.nn.functional.interpolate` on each side). Add it to the toy training loop of Lecture 02
   and compare the symbol error rate after 300 steps.
4. ★★ Compute 13 MFCCs from the `kaldi_like` log-mels with `scipy.fft.dct(feats, type=2, axis=0,
   norm="ortho")[:13]`. Invert with the inverse DCT (zero-padding to 80) and plot the reconstruction.
   What detail is lost?
   <details><summary>Hint</summary>Truncating the DCT keeps the smooth spectral envelope (formants)
   and drops fine structure across mel bins, including residual pitch harmonics.</details>
5. ★★ Add pre-emphasis $y[n] = x[n] - 0.97\,x[n-1]$ before `log_mel`. How does the spectrogram's
   tilt change, and by how much at 4 kHz?
   <details><summary>Hint</summary>The filter's gain is $|1 - 0.97 e^{-j\omega}|$; evaluate it at
   $\omega = 2\pi \cdot 4000 / 16000$.</details>
6. ★★★ Whisper large-v3 uses 128 mel bins. Compare `log_mel(..., n_mels=128, style="whisper")` with
   `WhisperFeatureExtractor(feature_size=128)` on the notebook's utterance. Then feed 80-bin features
   to a 128-bin model on paper: what breaks, and where would the error surface?

## 12. Check your understanding
1. A 6 kHz tone sampled at 8 kHz without filtering: at what frequency does it appear?
2. How many frames and frequency bins does `stft_naive` return for 2 s of 16 kHz audio with the
   default parameters?
3. What is the frequency of Slaney mel 15? Of HTK mel 1000 (roughly)?
4. Why does Whisper drop the last STFT frame?
5. Why does per-utterance CMVN make features invariant to the recording gain, and when does it fail?
6. Why is SpecAugment applied to features rather than to the waveform?

<details><summary>Answers</summary>

1. At $|6000 - 8000| = 2$ kHz.
2. $1 + 32000 // 160 = 201$ frames and $400 / 2 + 1 = 201$ bins: a `(201, 201)` complex tensor.
3. Slaney mel 15 is exactly 1000 Hz (the knee). HTK mel 1000 is also about 1000 Hz
   ($2595 \log_{10}(1 + 1000/700) \approx 1000$); the scales agree there by construction and differ
   elsewhere.
4. 30 s = 480,000 samples gives 3001 centred frames; dropping one gives 3000, which halves to the
   1500 positions of the encoder after its stride-2 convolution (Lecture 04).
5. A gain multiplies power by $g^2$, i.e. adds $\ln g^2$ to every log-mel cell; subtracting the
   per-bin mean removes any constant. It fails where a floor clamps cells (they do not shift) and
   for very short utterances, where the mean is a noisy estimate.
6. It is cheap (no audio processing), and masking structured regions of the time-frequency plane
   (whole bands, whole time spans) is exactly the kind of missing information the model should learn
   to be robust to.

</details>

## 13. Further reading
- ⭐ Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., Le, Q. V. (2019).
  *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*. Interspeech 2019.
  [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
- Park, D. S., Zhang, Y., Chiu, C.-C., Chen, Y., Li, B., Chan, W., Le, Q. V., Wu, Y. (2020).
  *SpecAugment on Large Scale Datasets*. ICASSP 2020. [arXiv:1912.05533](https://arxiv.org/abs/1912.05533).
- ⭐ Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2023). *Robust Speech
  Recognition via Large-Scale Weak Supervision*. ICML 2023. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
  (Section 2.2 on the input representation; the reference code is `whisper/audio.py` in
  [openai/whisper](https://github.com/openai/whisper)).
- Davis, S., Mermelstein, P. (1980). *Comparison of Parametric Representations for Monosyllabic Word
  Recognition in Continuously Spoken Sentences*. IEEE Transactions on Acoustics, Speech, and Signal
  Processing 28(4). [DOI:10.1109/TASSP.1980.1163420](https://doi.org/10.1109/TASSP.1980.1163420).
- Stevens, S. S., Volkmann, J., Newman, E. B. (1937). *A Scale for the Measurement of the
  Psychological Magnitude Pitch*. Journal of the Acoustical Society of America 8(3).
- Harris, F. J. (1978). *On the Use of Windows for Harmonic Analysis with the Discrete Fourier
  Transform*. Proceedings of the IEEE 66(1). [DOI:10.1109/PROC.1978.10837](https://doi.org/10.1109/PROC.1978.10837).
- Povey, D., et al. (2011). *The Kaldi Speech Recognition Toolkit*. IEEE ASRU 2011. (Feature
  conventions: `compute-fbank-feats`.)
- Baevski, A., Zhou, H., Mohamed, A., Auli, M. (2020). *wav2vec 2.0: A Framework for Self-Supervised
  Learning of Speech Representations*. NeurIPS 2020. [arXiv:2006.11477](https://arxiv.org/abs/2006.11477).

## Vietnamese corner
- **Tones and the front-end.** Vietnamese has six tones that differ in pitch (F0) contour and, for
  some, voice quality (creak, glottalization). Does a log-mel keep pitch? Partly. Below 1 kHz the 80
  Slaney filters are only about 37 Hz apart, narrower than the harmonic spacing of most voices (F0
  roughly 80-300 Hz), so the low mel bins still show individual harmonics as stripes (look at the
  log-mel plots in the notebook). Above 1 kHz the filters are wider and the harmonics blur into the
  formant envelope. The encoder can therefore read F0 contours from the low bins plus context, which
  is why log-mel models learn Vietnamese tones; historically, explicit pitch features were appended
  for tonal languages. Tone confusions in your error analysis are real acoustic confusions, not a
  normalization artefact.
- **Do not cut the low end.** A high `f_min` (some recipes use 20-100 Hz or more) spends no filters
  where the first harmonics of low voices are; keep `f_min = 0` (the default here) unless you have a
  reason, and never change it between training and inference.
- **Narrowband data.** Much Vietnamese call-centre audio is 8 kHz. Upsample it with `resample`, but
  expect an empty band above 4 kHz and a WER hit for 16 kHz models; consider mixing upsampled 8 kHz
  data into fine-tuning (Lecture 12).
- More on data and normalization: [`docs/vietnamese.md`](../../docs/vietnamese.md).

← [Lecture 00](../00_setup/README.md) · [Course index](../README.md) · [Lecture 02](../02_ctc/README.md) →
