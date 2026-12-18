"""Lab: train a tiny Conformer-CTC on ToneSpeech, then decode with greedy and prefix beam search.

masr toy-train --steps 400              # ~1-2 min on CPU
masr toy-train --steps 400 --chunk 4    # streaming-style chunked attention, compare accuracy
masr toy-train --own-ctc                # use our from-scratch CTC loss instead of PyTorch's
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from modern_asr.data.toy import ToneSpeech, ids_to_text
from modern_asr.decoding.ctc import greedy_decode, prefix_beam_search
from modern_asr.losses.ctc import ctc_loss
from modern_asr.metrics.wer import wer
from modern_asr.models.conformer import ConformerCTC


@dataclass
class ToyResult:
    final_loss: float
    greedy_ser: float  # symbol error rate (= WER over symbols)
    beam_ser: float
    seconds: float
    examples: list[tuple[str, str]]


def train_toy_ctc(
    steps: int = 400,
    batch_size: int = 16,
    lr: float = 2e-3,
    chunk_size: int | None = None,
    own_ctc: bool = False,
    device: str = "cpu",
    seed: int = 0,
    log_every: int = 50,
    log=print,
) -> ToyResult:
    torch.manual_seed(seed)
    data = ToneSpeech(seed=seed)
    model = ConformerCTC(
        data.vocab_size, n_mels=40, d_model=96, n_layers=2, heads=4, chunk_size=chunk_size
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    loss_fn = ctc_loss if own_ctc else torch.nn.functional.ctc_loss

    t0, loss_val = time.perf_counter(), float("nan")
    model.train()
    for step in range(1, steps + 1):
        b = {k: v.to(device) for k, v in data.batch(batch_size).items()}
        log_probs, out_len = model(b["feats"], b["lengths"])
        loss = loss_fn(
            log_probs.transpose(0, 1), b["targets"], out_len, b["target_lengths"], blank=0
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_val = loss.item()
        if log_every and step % log_every == 0:
            log(f"step {step:4d}  ctc_loss {loss_val:.3f}")

    model.eval()
    eval_data = ToneSpeech(seed=seed + 1000)
    refs, greedy_hyps, beam_hyps = [], [], []
    with torch.no_grad():
        b = eval_data.batch(64)
        log_probs, out_len = model(b["feats"].to(device), b["lengths"].to(device))
        for i in range(log_probs.shape[0]):
            lp = log_probs[i, : out_len[i]].cpu().numpy()
            ref = ids_to_text(b["targets"][i, : b["target_lengths"][i]].tolist())
            refs.append(" ".join(ref))
            greedy_hyps.append(" ".join(ids_to_text(greedy_decode(lp))))
            beam_hyps.append(" ".join(ids_to_text(list(prefix_beam_search(lp, beam_size=8)[0][0]))))
    return ToyResult(
        final_loss=loss_val,
        greedy_ser=wer(refs, greedy_hyps),
        beam_ser=wer(refs, beam_hyps),
        seconds=time.perf_counter() - t0,
        examples=list(zip(refs[:5], greedy_hyps[:5], strict=True)),
    )
