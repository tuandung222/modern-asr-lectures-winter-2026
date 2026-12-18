"""Text normalization for scoring. WER is only meaningful after both sides are normalized the same way.

English: lowercase, strip punctuation, unify apostrophes (a light version of Whisper's
EnglishTextNormalizer, which the Open ASR Leaderboard uses; see course/11_evaluation).

Vietnamese has two traps that inflate WER for no acoustic reason:
1. Unicode composition: "ệ" can be 1 code point (NFC) or e + combining marks (NFD).
2. Tone-mark placement: old style "hòa, thủy, khỏe" vs new style "hoà, thuỷ, khoẻ".
   Both are correct Vietnamese; references and models disagree, so we map to one style.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

_WS = re.compile(r"\s+")
# keep letters, digits, whitespace, apostrophes; drop everything else (punctuation, symbols)
_NON_WORD = re.compile(r"[^\w\s']|_")

_TONED_A = "àáảãạ"
_TONED_E = "èéẻẽẹ"
_TONED_Y = "ỳýỷỹỵ"
_TONED_O = "òóỏõọ"
_TONED_U = "ùúủũụ"

# new style (tone on 2nd vowel) -> old style (tone on 1st vowel), only in open syllables (word end)
_NEW_TO_OLD: dict[str, str] = {}
for i in range(5):
    _NEW_TO_OLD["o" + _TONED_A[i]] = _TONED_O[i] + "a"  # oà -> òa
    _NEW_TO_OLD["o" + _TONED_E[i]] = _TONED_O[i] + "e"  # oè -> òe
    _NEW_TO_OLD["u" + _TONED_Y[i]] = _TONED_U[i] + "y"  # uỳ -> ùy
_OLD_TO_NEW = {v: k for k, v in _NEW_TO_OLD.items()}


def _tone_regex(table: dict[str, str]) -> re.Pattern[str]:
    # (?<!q): "quý" keeps its tone on y in both styles ("qu" is a consonant cluster)
    return re.compile(r"(?<!q)(" + "|".join(table) + r")(?=\s|$)")


_NEW_TO_OLD_RE = _tone_regex(_NEW_TO_OLD)
_OLD_TO_NEW_RE = _tone_regex(_OLD_TO_NEW)


def normalize_vi_tone_placement(text: str, style: Literal["old", "new"] = "old") -> str:
    """Map every open-syllable oa/oe/uy to one tone-placement convention. Input must be lowercase NFC."""
    if style == "old":
        return _NEW_TO_OLD_RE.sub(lambda m: _NEW_TO_OLD[m.group(1)], text)
    return _OLD_TO_NEW_RE.sub(lambda m: _OLD_TO_NEW[m.group(1)], text)


def _basic(text: str, form: Literal["NFC", "NFKC"]) -> str:
    text = unicodedata.normalize(form, text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = _NON_WORD.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # quotes, not in-word apostrophes (don't, it's)
    return _WS.sub(" ", text).strip()


def normalize_en(text: str) -> str:
    return _basic(text, "NFKC")


def normalize_vi(text: str, tone_style: Literal["old", "new"] = "old") -> str:
    # NFC (not NFKC) keeps Vietnamese letters intact; then unify tone placement.
    return normalize_vi_tone_placement(_basic(text, "NFC"), tone_style)


def normalize(text: str, lang: str | None = "en") -> str:
    if lang and lang.lower().startswith("vi"):
        return normalize_vi(text)
    return normalize_en(text)
