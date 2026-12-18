"""Benchmark: WER / CER / RTFx of any backend on any registered dataset, streamed from the Hub.

    masr bench --model whisper-tiny --dataset librispeech-test-clean --limit 200

Writes runs/<model>__<dataset>.jsonl (one line per utterance) and a summary line at the end, so
results are diffable and easy to aggregate. Audio is decoded by us (soundfile/ffmpeg), not by
`datasets`, which avoids a torchcodec dependency and keeps disk use near zero.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from modern_asr.audio.io import load_audio
from modern_asr.backends.base import Transcriber
from modern_asr.metrics.wer import ErrorCounts, char_counts, word_counts
from modern_asr.registry import DatasetSpec
from modern_asr.text.normalize import normalize


@dataclass
class Utterance:
    id: str
    audio: np.ndarray
    text: str


@dataclass
class BenchSummary:
    model: str
    dataset: str
    n: int
    wer: float
    cer: float
    audio_seconds: float
    compute_seconds: float
    rtfx: float
    wall_seconds: float


def iter_dataset(spec: DatasetSpec, limit: int | None = None) -> Iterator[Utterance]:
    import datasets

    ds = datasets.load_dataset(
        spec.path,
        spec.config,
        data_dir=spec.data_dir,
        split=spec.split,
        streaming=True,
        revision=spec.revision,
    )
    ds = ds.cast_column(spec.audio, datasets.Audio(decode=False))
    if limit is not None:
        # take() ends the stream cleanly; breaking out of the loop instead can leave the streaming
        # reader's background threads alive and hang the interpreter at exit
        ds = ds.take(limit)
    for i, row in enumerate(ds):
        audio = row[spec.audio]
        src = audio.get("bytes") or audio.get("path")
        yield Utterance(id=str(row.get("id", i)), audio=load_audio(src), text=row[spec.text])


def run_bench(
    backend: Transcriber,
    model_key: str,
    spec: DatasetSpec,
    limit: int | None = None,
    out_dir: Path = Path("runs"),
    log=print,
) -> BenchSummary:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_key.replace('/', '_').replace(':', '_')}__{spec.key}.jsonl"
    words, chars = ErrorCounts(), ErrorCounts()
    audio_s = compute_s = 0.0
    n = 0

    def norm(text: str) -> str:
        return normalize(text, spec.lang)

    t0 = time.perf_counter()
    with out_path.open("w", encoding="utf-8") as f:
        for utt in iter_dataset(spec, limit):
            out = backend.transcribe(utt.audio, language=spec.lang)
            wc = word_counts(utt.text, out.text, norm)
            words += wc
            chars += char_counts(utt.text, out.text, norm)
            audio_s += out.audio_seconds
            compute_s += out.compute_seconds
            n += 1
            f.write(
                json.dumps(
                    {
                        "id": utt.id,
                        "ref": utt.text,
                        "hyp": out.text,
                        "wer": wc.rate,
                        "audio_s": out.audio_seconds,
                        "compute_s": out.compute_seconds,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if n % 25 == 0:
                log(f"{n} utts  WER {words.rate:.2%}  RTFx {audio_s / max(compute_s, 1e-9):.1f}")
        summary = BenchSummary(
            model=model_key, dataset=spec.key, n=n, wer=words.rate, cer=chars.rate,
            audio_seconds=audio_s, compute_seconds=compute_s,
            rtfx=audio_s / compute_s if compute_s else float("inf"),
            wall_seconds=time.perf_counter() - t0,
        )  # fmt: skip
        f.write(json.dumps({"summary": asdict(summary)}) + "\n")
    log(f"wrote {out_path}")
    return summary
