import numpy as np

from modern_asr.backends.base import BaseTranscriber, Transcript
from modern_asr.streaming import LocalAgreement, StreamingConfig, StreamingSession


def test_local_agreement_commits_only_stable_prefix():
    la = LocalAgreement(n=2)
    assert la.update("the cat".split()) == []
    assert la.update("the cat sat".split()) == ["the", "cat"]
    assert la.update("the cat sits on".split()) == []  # "sat" vs "sits": no agreement
    assert la.update("the cat sits on the".split()) == ["sits", "on"]
    assert la.partial() == ["the"]


class CountingFake(BaseTranscriber):
    """Pretends each 0.5 s of *loud* audio is one word."""

    name = "fake"

    def _run(self, audio, language):
        loud = np.abs(audio) > 0.05
        n_words = int(loud.sum() / (0.5 * self.sample_rate))
        return Transcript(" ".join(f"w{i}" for i in range(n_words)))


def test_session_emits_partials_then_final_on_silence():
    sr = 16_000
    speech = 0.3 * np.sin(2 * np.pi * 220 * np.arange(3 * sr) / sr).astype(np.float32)
    audio = np.concatenate([np.zeros(sr // 2, np.float32), speech, np.zeros(sr, np.float32)])
    s = StreamingSession(CountingFake(), config=StreamingConfig(step_s=0.5, endpoint_silence_s=0.5))
    events = []
    for i in range(0, audio.size, 1600):
        events += s.push(audio[i : i + 1600])
    events += s.flush()
    kinds = [e.type for e in events]
    assert "partial" in kinds
    assert kinds.count("final") == 1
    assert events[-1].type == "final"
    # the final hypothesis covers the whole utterance (nothing cut by the endpointer)
    assert events[-1].text == CountingFake().transcribe(speech).text
