"""Text normalization for scoring (English + Vietnamese)."""

from modern_asr.text.normalize import (
    normalize,
    normalize_en,
    normalize_vi,
    normalize_vi_tone_placement,
)

__all__ = ["normalize", "normalize_en", "normalize_vi", "normalize_vi_tone_placement"]
