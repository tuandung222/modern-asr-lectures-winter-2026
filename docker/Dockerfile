# CPU serving image:  docker build -f docker/Dockerfile -t modern-asr .
#                     docker run -p 8000:8000 -e MASR_MODEL=whisper-tiny modern-asr
# GPU: start from an NVIDIA CUDA runtime image (or vllm/vllm-openai for speech-LLMs) and install the
# default (CUDA) torch wheels instead of --torch-backend=cpu.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/cache/hf

COPY pyproject.toml README.md ./
COPY src ./src
RUN uv venv && uv pip install --torch-backend=cpu torch \
    && uv pip install -e ".[hf,serve]"

ENV PATH="/app/.venv/bin:$PATH" MASR_MODEL=whisper-tiny
EXPOSE 8000
CMD ["sh", "-c", "masr serve --model $MASR_MODEL --host 0.0.0.0 --port 8000"]
