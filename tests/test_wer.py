import pytest

from modern_asr.metrics.wer import align, cer, wer


def test_align_error_types():
    assert align(["a", "b"], ["a", "x"]).substitutions == 1
    assert align(["a", "b", "c"], ["a", "c"]).deletions == 1
    assert align(["a", "c"], ["a", "b", "c"]).insertions == 1


def test_align_total_errors():
    # several alignments tie at 3 edits; only the total (and ref_len) is well defined
    c = align("the cat sat on the mat".split(), "the cat sit on mat now".split())
    assert c.errors == 3
    assert c.ref_len == 6


def test_wer_corpus_level_is_not_mean_of_utterances():
    refs, hyps = ["a b c d", "e"], ["a b c d", "x"]
    assert wer(refs, hyps) == pytest.approx(1 / 5)  # mean of per-utt WER would be 0.5


def test_wer_can_exceed_one():
    assert wer("a", "x y z") == pytest.approx(3.0)


def test_empty():
    assert wer("", "") == 0.0
    assert cer("abc", "abc") == 0.0


@pytest.mark.parametrize(
    ("ref", "hyp"),
    [("hello world", "hello there world"), ("một hai ba", "một ba bốn năm"), ("a b c", "")],
)
def test_matches_jiwer(ref, hyp):
    jiwer = pytest.importorskip("jiwer")
    if not hyp:
        pytest.skip("jiwer rejects empty hypotheses in some versions")
    assert wer(ref, hyp) == pytest.approx(jiwer.wer(ref, hyp))
    assert cer(ref, hyp) == pytest.approx(jiwer.cer(ref, hyp))
