"""A small, readable Conformer-CTC (Gulati et al., 2020) with optional chunked (streaming) attention.

Block = 1/2 FFN -> MHSA -> Conv module -> 1/2 FFN -> LayerNorm ("macaron" sandwich).
Simplifications vs. production encoders (FastConformer, Zipformer):
  - absolute sinusoidal positions instead of relative positional encoding,
  - 4x subsampling (FastConformer uses 8x, Zipformer a multi-rate U-Net),
  - no cache: streaming here is *simulated* with an attention mask + causal convolution, which is
    exactly the training-time trick behind chunked/cache-aware streaming models (course/09).
"""

from __future__ import annotations

import math

import torch
from torch import nn


def chunk_attention_mask(T: int, chunk: int, left_chunks: int = -1, device=None) -> torch.Tensor:
    """Boolean mask (T, T), True = *blocked*. Frame i sees its own chunk and `left_chunks` previous
    chunks (-1 = unlimited history). Latency is bounded by the chunk size, not the utterance length."""
    idx = torch.arange(T, device=device) // chunk
    q, k = idx[:, None], idx[None, :]
    allowed = k <= q
    if left_chunks >= 0:
        allowed &= k >= q - left_chunks
    return ~allowed


class Subsampling4x(nn.Module):
    """Two stride-2 Conv2d layers: 10 ms frames -> 40 ms frames. Lengths: L -> ((L-3)//2+1 -3)//2+1."""

    def __init__(self, n_mels: int, d_model: int, channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=2), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.SiLU(),
        )  # fmt: skip
        f = ((n_mels - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(channels * f, d_model)

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            lengths = torch.div(lengths - 3, 2, rounding_mode="floor") + 1
        return lengths

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x.unsqueeze(1))  # (B, C, T', F')
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f)), self.out_lengths(lengths)


def sinusoidal_positions(T: int, d: int, device=None) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d)
    )
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, mult * d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(mult * d, d), nn.Dropout(dropout),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvModule(nn.Module):
    """Pointwise -> GLU -> depthwise (causal if streaming) -> norm -> SiLU -> pointwise."""

    def __init__(self, d: int, kernel: int = 15, causal: bool = False, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.pad = (kernel - 1, 0) if causal else ((kernel - 1) // 2, (kernel - 1) // 2)
        self.dw = nn.Conv1d(d, d, kernel, groups=d)
        self.dw_norm = nn.LayerNorm(
            d
        )  # LayerNorm, not BatchNorm: batch-size independent, streaming safe
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        y = self.norm(x)
        if pad_mask is not None:
            y = y.masked_fill(pad_mask[..., None], 0.0)
        y = nn.functional.glu(self.pw1(y.transpose(1, 2)), dim=1)
        y = self.dw(nn.functional.pad(y, self.pad))
        y = nn.functional.silu(self.dw_norm(y.transpose(1, 2))).transpose(1, 2)
        return self.drop(self.pw2(y).transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(
        self, d: int, heads: int, kernel: int = 15, causal: bool = False, dropout: float = 0.1
    ):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(d, dropout=dropout), FeedForward(d, dropout=dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConvModule(d, kernel, causal, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None, attn_mask=None):
        x = x + 0.5 * self.ff1(x)
        y = self.attn_norm(x)
        y, _ = self.attn(
            y, y, y, key_padding_mask=pad_mask, attn_mask=attn_mask, need_weights=False
        )
        x = x + self.attn_drop(y)
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class ConformerCTC(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 80,
        d_model: int = 144,
        n_layers: int = 4,
        heads: int = 4,
        kernel: int = 15,
        dropout: float = 0.1,
        chunk_size: int | None = None,
        left_chunks: int = -1,
    ):
        super().__init__()
        self.subsample = Subsampling4x(n_mels, d_model)
        self.chunk_size, self.left_chunks = chunk_size, left_chunks
        causal = chunk_size is not None
        self.blocks = nn.ModuleList(
            ConformerBlock(d_model, heads, kernel, causal, dropout) for _ in range(n_layers)
        )
        self.head = nn.Linear(d_model, vocab_size)  # vocab includes blank at index 0

    def forward(
        self, feats: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """feats: (B, T, n_mels). Returns log_probs (B, T', V) and output lengths (B,)."""
        x, out_len = self.subsample(feats, lengths)
        T = x.shape[1]
        x = x + sinusoidal_positions(T, x.shape[-1], x.device)
        pad_mask = torch.arange(T, device=x.device)[None, :] >= out_len[:, None]
        attn_mask = (
            chunk_attention_mask(T, self.chunk_size, self.left_chunks, x.device)
            if self.chunk_size
            else None
        )
        for block in self.blocks:
            x = block(x, pad_mask, attn_mask)
        return self.head(x).log_softmax(-1), out_len
