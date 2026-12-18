# 13 · Quantization & efficiency

## Concepts
- **What to quantize**: weights (W8, W4), activations (A8, FP8), KV cache. Encoders are usually
  more sensitive than decoders; the first/last layers and the subsampling convs are most sensitive.
- **Formats & engines**
  - CTranslate2 (`faster-whisper`): `float16`, `int8_float16`, `int8`; easy 2-4x on GPU/CPU.
  - ONNX Runtime dynamic int8 (sherpa-onnx exports of Zipformer/Paraformer/Whisper/Moonshine).
  - GGUF (`whisper.cpp`): q8_0, q5_0, q4_0, CPU/Metal/Vulkan.
  - Speech-LLMs on vLLM: FP8 (H100/H200), AWQ/GPTQ W4A16 for the LLM decoder; keep the audio encoder
    in BF16 unless you've measured.
  - NVIDIA TensorRT / TensorRT-LLM (Whisper, Canary), NeMo + CUDA graphs for TDT/CTC.
- **Measure, don't assume**: report WER delta *and* RTFx/latency at the batch size you serve.
  Quantization often costs nothing on LibriSpeech and something on accented/noisy/VI data.
- **Other efficiency levers**: smaller decoders (turbo, distil), TDT frame skipping, 8x subsampling,
  batching by length, CUDA graphs, speculative decoding for AED (draft = small Whisper).

## Lab
```bash
masr bench -m whisper-large-v3-turbo-ct2-int8 -d fleurs-vi --limit 300
masr bench -m faster_whisper:large-v3-turbo -d fleurs-vi --limit 300   # default float16 on GPU
```

## Exercises
1. Table: {float16, int8_float16, int8} × {LibriSpeech clean, FLEURS-vi}: WER, RTFx, VRAM.
2. Serve Qwen3-ASR in vLLM in BF16 vs FP8; measure WER and throughput at 64 concurrent requests.
