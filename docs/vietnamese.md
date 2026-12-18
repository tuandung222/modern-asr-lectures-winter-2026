# Vietnamese ASR notes

_Last updated: 2026-12-18 22:30 (GMT+7)_

## Why Vietnamese is its own track
- **Tonal, monosyllabic, written with diacritics.** Six tones and vowel modifiers carry meaning
  ("ma, má, mà, mả, mã, mạ"). Dropping a diacritic is a real error, so we never strip them.
- **Syllables ≈ words separated by spaces**, but lexical words span several syllables
  ("Việt Nam", "điện thoại"). WER is computed on syllables; CER is a useful companion.
- **Two Unicode forms** (NFC precomposed vs NFD combining): normalize to NFC.
- **Two tone-placement conventions** ("hòa/hoà", "thủy/thuỷ", "khỏe/khoẻ"): `normalize_vi` maps to one.
- **Dialects**: Northern, Central and Southern accents differ in tones and consonants (e.g. tr/ch,
  s/x, r/d/gi merge in some regions). Report WER per region if you can.
- **Code-switching** with English (tech, business) and numbers/dates/currency ("15/3", "2,5 triệu")
  need TN/ITN decisions.

## Data (verify licenses before use)
| Set | Notes |
|---|---|
| FLEURS vi_vn | read speech, ~10 h, Wikipedia sentences; good sanity check, not your domain |
| Common Voice vi | crowd-sourced read speech, CC0 |
| VIVOS | ~15 h read speech, research use |
| VLSP ASR challenge sets | competition data, research agreements |
| PhoASR / "Vietnamese ASR: A Revisit" (Qualcomm, EACL 2026 Findings) | cleaned, unified ~500 h set |
| Your own domain audio | the only data that tells you what your users will see |

## Models to try
PhoWhisper (tiny→large), Whisper large-v3 / turbo, Qwen3-ASR (VI listed on its card), community
Whisper fine-tunes (self-reported numbers), VietASR (SSL, code/models announced), Zipformer
transducers for sherpa-onnx (CPU/edge).

## Checklist for a fair VI benchmark
1. Same normalizer on both sides (`normalize_vi`, NFC + tone placement).
2. Decide written vs spoken numbers and apply it to references and hypotheses.
3. Report WER and CER, n utterances, hours, and the RTFx with batch size and GPU.
4. Keep per-utterance outputs (`runs/*.jsonl`) to inspect errors by dialect / domain.
