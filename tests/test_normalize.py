import unicodedata

import pytest

from modern_asr.text.normalize import normalize_en, normalize_vi


def test_en_basic():
    assert normalize_en("Hello, World! It's “fine”.") == "hello world it's fine"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hoà bình", "hòa bình"),
        ("thuỷ điện", "thủy điện"),
        ("khoẻ không?", "khỏe không"),
        ("hoàng", "hoàng"),  # closed syllable: tone stays on 'a' in both styles
        ("quý", "quý"),  # 'qu' cluster: unchanged
        ("hòa", "hòa"),  # already old style
    ],
)
def test_vi_tone_placement(text, expected):
    assert normalize_vi(text) == expected


def test_vi_unicode_composition():
    nfd = unicodedata.normalize("NFD", "Tiếng Việt")
    assert normalize_vi(nfd) == "tiếng việt"
    assert normalize_vi(nfd) == normalize_vi("Tiếng Việt")


def test_vi_new_style_round_trip():
    assert normalize_vi("hòa thủy khỏe", tone_style="new") == "hoà thuỷ khoẻ"
