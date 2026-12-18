"""`masr` command line. Run `masr --help`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="modern-asr: learn, bench, serve."
)
console = Console()


@app.command()
def models() -> None:
    """List registered models."""
    from modern_asr.registry import models as reg

    t = Table("key", "backend", "family", "params", "languages", "stream", "license", "verified")
    for k, m in reg().items():
        t.add_row(
            k,
            m.backend,
            m.family,
            m.params,
            m.languages,
            "yes" if m.streaming else "",
            m.license,
            "yes" if m.verified else "",
        )
    console.print(t)


@app.command()
def datasets() -> None:
    """List registered evaluation datasets."""
    from modern_asr.registry import datasets as reg

    t = Table("key", "path", "config", "split", "lang", "verified")
    for k, d in reg().items():
        t.add_row(k, d.path, d.config or "", d.split, d.lang, "yes" if d.verified else "")
    console.print(t)


@app.command()
def transcribe(
    audio: list[Path],
    model: str = typer.Option(
        "whisper-tiny", "--model", "-m", help="registry key or backend:model_id"
    ),
    language: str | None = typer.Option(None, "--language", "-l"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Transcribe audio files (any format ffmpeg reads)."""
    from modern_asr.audio.io import load_audio
    from modern_asr.registry import load_backend

    backend = load_backend(model)
    for path in audio:
        out = backend.transcribe(load_audio(path), language=language)
        if as_json:
            print(
                json.dumps(
                    {
                        "file": str(path),
                        "text": out.text,
                        "rtfx": out.rtfx,
                        "segments": [s.__dict__ for s in out.segments],
                    },
                    ensure_ascii=False,
                )
            )
        else:
            console.print(f"[bold]{path}[/] ({out.audio_seconds:.1f}s audio, RTFx {out.rtfx:.1f})")
            console.print(out.text)


@app.command()
def bench(
    model: str = typer.Option(..., "--model", "-m"),
    dataset: str = typer.Option("librispeech-test-clean", "--dataset", "-d"),
    limit: int | None = typer.Option(100, help="number of utterances (None = full split)"),
    out_dir: Path = typer.Option(Path("runs")),
) -> None:
    """WER / CER / RTFx on a streamed evaluation set."""
    from modern_asr.bench.runner import run_bench
    from modern_asr.registry import datasets as dreg
    from modern_asr.registry import load_backend

    summary = run_bench(
        load_backend(model), model, dreg()[dataset], limit, out_dir, log=console.print
    )
    console.print_json(json.dumps(summary.__dict__))


@app.command("toy-train")
def toy_train(
    steps: int = 400,
    chunk: int | None = typer.Option(
        None, help="chunk size (frames) for streaming-style attention"
    ),
    own_ctc: bool = typer.Option(False, help="use the from-scratch CTC loss"),
    device: str = "cpu",
) -> None:
    """Course lab 02: train a tiny Conformer-CTC on synthetic tone 'speech'."""
    from modern_asr.labs.toy_ctc import train_toy_ctc

    r = train_toy_ctc(
        steps=steps, chunk_size=chunk, own_ctc=own_ctc, device=device, log=console.print
    )
    console.print(f"greedy SER {r.greedy_ser:.2%} | beam SER {r.beam_ser:.2%} | {r.seconds:.0f}s")
    for ref, hyp in r.examples:
        console.print(f"  ref: {ref:<14} hyp: {hyp}")


@app.command()
def serve(
    model: str = typer.Option("whisper-tiny", "--model", "-m"),
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """OpenAI-compatible REST + WebSocket streaming server."""
    import uvicorn

    from modern_asr.serve.app import create_app

    uvicorn.run(create_app(model), host=host, port=port)


@app.command("stream-file")
def stream_file(
    audio: Path,
    url: str = typer.Option("ws://127.0.0.1:8000/v1/stream"),
    language: str | None = typer.Option(None, "--language", "-l"),
    chunk_ms: int = 100,
    realtime: bool = typer.Option(True, help="sleep between chunks to mimic a microphone"),
) -> None:
    """Stream a file to `masr serve` as if it came from a microphone; print partial/final events."""
    import asyncio

    import websockets

    from modern_asr.audio.io import float_to_pcm16, load_audio

    samples = load_audio(audio)
    step = 16_000 * chunk_ms // 1000
    full_url = f"{url}?language={language}" if language else url

    async def run() -> None:
        t0 = time.perf_counter()
        async with websockets.connect(full_url, max_size=None) as ws:

            async def reader() -> None:
                async for msg in ws:
                    ev = json.loads(msg)
                    lag = time.perf_counter() - t0 - ev["audio_end_s"]
                    style = "bold green" if ev["type"] == "final" else "dim"
                    console.print(f"[{style}]{ev['type']:>7} +{lag:.2f}s lag[/] {ev['text']}")

            task = asyncio.create_task(reader())
            for i in range(0, samples.size, step):
                await ws.send(float_to_pcm16(samples[i : i + step]))
                if realtime:
                    await asyncio.sleep(chunk_ms / 1000)
            await ws.send(json.dumps({"type": "stop"}))
            await task

    asyncio.run(run())


if __name__ == "__main__":
    app()
