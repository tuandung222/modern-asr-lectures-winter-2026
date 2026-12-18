"""Small from-scratch models for the course."""

from modern_asr.models.conformer import ConformerCTC, chunk_attention_mask

__all__ = ["ConformerCTC", "chunk_attention_mask"]
