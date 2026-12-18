# 00 · Setup

```bash
uv tool install rust-just          # task runner (optional; every recipe is a plain command)
just setup                         # = uv sync --group dev --extra serve
just test                          # fast CPU tests, < 1 min
uv sync --extra hf --extra serve   # add Hugging Face models + streaming datasets
```

Extras: `hf`, `faster-whisper`, `nemo`, `sherpa`, `serve`, `all`. Install only what a chapter needs:
NeMo alone pulls several GB.

**Hardware tiers**
- CPU laptop: chapters 01–03, 05, 06, 09 (toy), 11, 15 run fully.
- One GPU (≥ 16 GB): every inference/benchmark lab; LoRA fine-tuning of ≤ 2B models.
- Multi-GPU / cluster: full fine-tuning, large-scale benchmarking, vLLM serving of speech-LLMs.

**Shared-server etiquette** (see `AGENTS.md`): pick a free GPU (`nvidia-smi`), set
`CUDA_VISIBLE_DEVICES`, keep caches (`HF_HOME`, `UV_CACHE_DIR`) off small local disks,
stream datasets instead of downloading them, never commit audio, weights or tokens.

**Reusing an existing PyTorch env** (saves GBs): `uv venv --system-site-packages --python <env>/bin/python`
then `uv pip install` only the light dependencies.
