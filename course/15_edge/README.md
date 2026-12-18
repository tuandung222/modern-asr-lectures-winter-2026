# 15 · Edge & on-device

## Options (2026)
- **sherpa-onnx** (k2-fsa): streaming/offline Zipformer, Paraformer, SenseVoice, Whisper, Moonshine,
  NeMo CTC/TDT exports; Android, iOS, Raspberry Pi, WebAssembly; VAD, keyword spotting, diarization.
  Vietnamese Zipformer transducers exist in the community (check licenses).
- **whisper.cpp**: GGUF quantized Whisper on CPU/Metal/Vulkan/CUDA.
- **Moonshine**: English models designed for variable-length input (no 30 s padding) → low latency.
- **Apple silicon**: MLX ports (parakeet-mlx, mlx-whisper), CoreML encoders.
- **NVIDIA Jetson**: Riva / NeMo with TensorRT.

## Lab
1. Download a sherpa-onnx Vietnamese Zipformer, fill the paths in `zipformer-vi-sherpa` in
   `configs/models.yaml`, run `masr bench -m zipformer-vi-sherpa -d fleurs-vi --limit 200` on CPU.
2. Compare with `whisper-large-v3-turbo-ct2-int8` on CPU: WER vs RTFx vs RAM.

## Exercises
1. Measure first-partial latency of streaming Zipformer vs Whisper + LocalAgreement on the same CPU.
2. Build a WebAssembly demo with sherpa-onnx and measure it in a browser.
