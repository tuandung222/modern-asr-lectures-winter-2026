"""Model / dataset registries (YAML shipped inside the package) and backend factory.

A model reference can be:
  - a registry key:            "whisper-large-v3-turbo"
  - "<backend>:<model_id>":    "hf:openai/whisper-tiny", "faster_whisper:large-v3-turbo"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files
from typing import Any

import yaml

from modern_asr.backends.base import Transcriber
from modern_asr.backends.engines import ENGINES


@dataclass
class ModelSpec:
    key: str
    backend: str
    model_id: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    family: str = ""
    params: str = ""
    languages: str = ""
    streaming: bool = False
    license: str = ""
    released: str = ""
    notes: str = ""
    verified: bool = False  # True only once this repo's bench has actually run it


@dataclass
class DatasetSpec:
    key: str
    path: str
    split: str
    text: str = "text"
    audio: str = "audio"
    config: str | None = None
    data_dir: str | None = None  # e.g. a language sub-folder of a parquet-converted dataset
    lang: str = "en"
    revision: str | None = None
    notes: str = ""
    verified: bool = False


def _load_yaml(name: str) -> dict[str, dict[str, Any]]:
    return yaml.safe_load(files("modern_asr.configs").joinpath(name).read_text(encoding="utf-8"))


@cache
def models() -> dict[str, ModelSpec]:
    return {k: ModelSpec(key=k, **v) for k, v in _load_yaml("models.yaml").items()}


@cache
def datasets() -> dict[str, DatasetSpec]:
    return {k: DatasetSpec(key=k, **v) for k, v in _load_yaml("datasets.yaml").items()}


def resolve_model(ref: str) -> ModelSpec:
    reg = models()
    if ref in reg:
        return reg[ref]
    backend, sep, model_id = ref.partition(":")
    if sep and backend in ENGINES:
        return ModelSpec(key=ref, backend=backend, model_id=model_id)
    raise KeyError(
        f"unknown model '{ref}'. Use a key from `masr models` or '<backend>:<model_id>' "
        f"with backend in {sorted(ENGINES)}"
    )


def load_backend(ref: str, **overrides: Any) -> Transcriber:
    spec = resolve_model(ref)
    engine = ENGINES[spec.backend]
    return engine(spec.model_id, **{**spec.options, **overrides})
