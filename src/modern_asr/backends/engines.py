"""Adapters for real engines. Heavy imports happen inside __init__ so the package stays light.

| backend         | install extra      | good for                                                   |
|-----------------|--------------------|------------------------------------------------------------|
| hf              | [hf]               | Whisper, PhoWhisper, Moonshine, wav2vec2/MMS, many others   |
| faster_whisper  | [faster-whisper]   | Whisper via CTranslate2, int8 / int8_float16 quantization   |
| nemo            | [nemo]             | Parakeet (TDT/CTC), Canary, FastConformer streaming         |
| sherpa          | [sherpa]           | ONNX Zipformer/Paraformer/SenseVoice/Whisper on CPU & edge  |
| remote          | (core)             | any OpenAI-compatible server: vLLM (Qwen3-ASR, Whisper...), |
|                 |                    | our own `masr serve`, hosted APIs                           |
| dummy           | (core)             | tests and server smoke checks                               |
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from modern_asr.audio.io import to_wav_bytes
from modern_asr.backends.base import BaseTranscriber, Segment, Transcript, pick_device


class DummyTranscriber(BaseTranscriber):
    """Returns a fixed text (default: describes the input). No model, no download."""

    name = "dummy"

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        text = self.options.get("text") or f"{audio.size / self.sample_rate:.2f} seconds of audio"
        return Transcript(text=text, language=language)


class HFTranscriber(BaseTranscriber):
    """transformers ASR pipeline. Long audio: set chunk_length_s (chunked) or rely on Whisper's
    sequential long-form decoding (return_timestamps=True)."""

    name = "hf"

    def __init__(self, model_id: str, **options: Any) -> None:
        super().__init__(model_id, **options)
        import torch
        from transformers import pipeline

        device = pick_device(options.pop("device", None))
        dtype = torch.float16 if device == "cuda" else torch.float32
        kwargs: dict[str, Any] = {"model": model_id, "device": device, "dtype": dtype}
        if options.get("trust_remote_code"):
            kwargs["trust_remote_code"] = True
        if options.get("chunk_length_s"):
            kwargs["chunk_length_s"] = options["chunk_length_s"]
        self.pipe = pipeline("automatic-speech-recognition", **kwargs)
        self.is_whisper = "whisper" in self.pipe.model.config.model_type

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        call: dict[str, Any] = {}
        if self.is_whisper:
            gen: dict[str, Any] = {"task": "transcribe"}
            if language:
                gen["language"] = language
            call["generate_kwargs"] = gen
            call["return_timestamps"] = self.options.get(
                "return_timestamps", audio.size > 30 * 16_000
            )
        out = self.pipe({"raw": audio, "sampling_rate": self.sample_rate}, **call)
        segments = [
            Segment(float(c["timestamp"][0] or 0.0), float(c["timestamp"][1] or 0.0), c["text"])
            for c in out.get("chunks", []) or []
        ]
        return Transcript(text=out["text"].strip(), segments=segments, language=language)


class FasterWhisperTranscriber(BaseTranscriber):
    """CTranslate2 Whisper. compute_type: float16 | int8_float16 | int8 (course/13 quantization)."""

    name = "faster_whisper"

    def __init__(self, model_id: str, **options: Any) -> None:
        super().__init__(model_id, **options)
        from faster_whisper import WhisperModel

        device = "cuda" if pick_device(options.get("device")) == "cuda" else "cpu"
        compute_type = options.get("compute_type", "float16" if device == "cuda" else "int8")
        self.model = WhisperModel(model_id, device=device, compute_type=compute_type)

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        segs, info = self.model.transcribe(
            audio,
            language=language,
            beam_size=int(self.options.get("beam_size", 5)),
            vad_filter=bool(self.options.get("vad_filter", False)),
        )
        segments = [Segment(s.start, s.end, s.text.strip()) for s in segs]
        return Transcript(
            text=" ".join(s.text for s in segments).strip(),
            segments=segments,
            language=info.language,
        )


class NeMoTranscriber(BaseTranscriber):
    """NVIDIA NeMo ASRModel (Parakeet TDT/CTC, Canary, FastConformer)."""

    name = "nemo"

    def __init__(self, model_id: str, **options: Any) -> None:
        super().__init__(model_id, **options)
        import nemo.collections.asr as nemo_asr

        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id)
        self.model.eval()
        if pick_device(options.get("device")) == "cuda":
            self.model = self.model.cuda()

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        want_ts = bool(self.options.get("timestamps", False))
        out = self.model.transcribe([audio], batch_size=1, timestamps=want_ts, verbose=False)
        hyp = out[0][0] if isinstance(out, tuple) else out[0]  # API differs across NeMo versions
        text = getattr(hyp, "text", hyp)
        segments = []
        ts = getattr(hyp, "timestamp", None) or {}
        for s in ts.get("segment", []) if isinstance(ts, dict) else []:
            segments.append(Segment(float(s["start"]), float(s["end"]), s["segment"]))
        return Transcript(text=str(text).strip(), segments=segments, language=language)


class SherpaTranscriber(BaseTranscriber):
    """sherpa-onnx offline recognizer. options: factory (e.g. from_transducer, from_whisper,
    from_paraformer, from_sense_voice, from_nemo_ctc) + kwargs (model file paths, num_threads...)."""

    name = "sherpa"

    def __init__(self, model_id: str = "", **options: Any) -> None:
        super().__init__(model_id, **options)
        import sherpa_onnx

        factory = getattr(sherpa_onnx.OfflineRecognizer, options.get("factory", "from_transducer"))
        self.recognizer = factory(**options.get("kwargs", {}))

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, audio)
        self.recognizer.decode_stream(stream)
        return Transcript(text=stream.result.text.strip(), language=language)


class RemoteTranscriber(BaseTranscriber):
    """POST {base_url}/audio/transcriptions (OpenAI-compatible). The API key is read from the env
    var named by ``api_key_env`` at call time; it is never stored in config files or logged."""

    name = "remote"

    def __init__(self, model_id: str, **options: Any) -> None:
        super().__init__(model_id, **options)
        import httpx

        self.base_url = options.get("base_url", "http://127.0.0.1:8000/v1").rstrip("/")
        self.client = httpx.Client(timeout=float(options.get("timeout", 300)))

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        headers = {}
        key_env = self.options.get("api_key_env")
        if key_env and os.environ.get(key_env):
            headers["Authorization"] = f"Bearer {os.environ[key_env]}"
        data = {"model": self.model_id, "response_format": "json"}
        if language:
            data["language"] = language
        r = self.client.post(
            f"{self.base_url}/audio/transcriptions",
            headers=headers,
            data=data,
            files={"file": ("audio.wav", to_wav_bytes(audio, self.sample_rate), "audio/wav")},
        )
        r.raise_for_status()
        return Transcript(text=r.json()["text"].strip(), language=language)


ENGINES: dict[str, type[BaseTranscriber]] = {
    cls.name: cls
    for cls in (
        DummyTranscriber,
        HFTranscriber,
        FasterWhisperTranscriber,
        NeMoTranscriber,
        SherpaTranscriber,
        RemoteTranscriber,
    )
}
