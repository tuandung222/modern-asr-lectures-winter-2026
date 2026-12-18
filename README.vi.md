# modern-asr · bài giảng mùa đông 2026 (tiếng Việt)

_Cập nhật: 2026-12-18 22:30 (GMT+7)_

Repo để **hiểu trọn ASR hiện đại**: tự viết các phần cốt lõi (log-mel, CTC, RNN-T, Conformer,
beam search, WER), chạy các model SOTA 2026 (Whisper, PhoWhisper, Parakeet, Qwen3-ASR, Granite
Speech...) qua cùng một giao diện, đo WER/CER/RTFx, chạy streaming và dựng server tương thích API
OpenAI. Có nhánh riêng cho tiếng Việt.

## Bắt đầu
```bash
uv sync --group dev --extra serve
uv run pytest -m "not slow"          # test nhanh trên CPU
uv run masr toy-train                # train Conformer-CTC trên dữ liệu tổng hợp, chạy CPU
uv sync --extra hf
uv run masr bench -m phowhisper-large -d fleurs-vi --limit 200
uv run masr serve -m whisper-large-v3-turbo
```

## Lộ trình học
Xem [course/README.md](course/README.md). Ba lộ trình gợi ý:
- **Hiểu bản chất**: 01 → 02 → 03 → 05 → 06 → 09 → 11.
- **Cần dịch vụ ASR tiếng Việt nhanh**: 11 → 04 → 08 → 12 → 13 → 14.
- **Độ trễ thấp / voice agent**: 09 → 05 → 14 → 15 → 16.

## Những điểm riêng của tiếng Việt
- Chuẩn hóa Unicode NFC và **vị trí dấu thanh** (`hòa`/`hoà`, `thủy`/`thuỷ`) trước khi tính WER.
  Nếu bỏ qua bước này, WER có thể tăng vài điểm mà không phải do mô hình nghe sai.
- Không bao giờ bỏ dấu. WER tính theo âm tiết, nên báo cáo thêm CER.
- Cần quyết định số và ngày ở dạng viết hay dạng nói (TN/ITN) và áp dụng cho cả hai phía.

Chi tiết xem [docs/vietnamese.md](docs/vietnamese.md).
