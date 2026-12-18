<div align="center">

# Modern ASR · Bài giảng mùa đông 2026

**Học nhận dạng tiếng nói hiện đại bằng cách tự xây, tự đo và tự triển khai.**

Từ phổ log-mel và hàm mất mát CTC tự viết tay, đến speech-LLM năm 2026, streaming, lượng tử hóa
và server tương thích API OpenAI. 17 bài giảng, 17 notebook Colab chạy được, một thư viện nhỏ có
kiểm thử. Tiếng Anh + tiếng Việt.

[English](README.md) · [Danh sách bài giảng](#danh-sách-bài-giảng) · [Bắt đầu nhanh](#bắt-đầu-nhanh)

</div>

---

## Vì sao có khóa học này

Tài liệu ASR thường rơi vào một trong hai cực: bài báo đọc được nhưng không chạy được, hoặc thư
viện chạy được nhưng không thấy bên trong. Khóa học này làm cả hai, song song:

- **Hiểu.** Tự cài đặt các ý tưởng cốt lõi (đặc trưng âm thanh, CTC, RNN-T, Conformer, beam search,
  WER) rồi đối chiếu số liệu với PyTorch và 🤗 Transformers. Mỗi phần tự viết đều có test chứng minh
  kết quả khớp với bản tham chiếu.
- **Dùng.** Chạy các model mới nhất (Whisper, PhoWhisper, Parakeet, Qwen3-ASR, Granite Speech,
  sherpa-onnx…) qua *một* giao diện chung, so sánh chúng chỉ cần đổi một dòng.
- **Triển khai.** Đo cả độ chính xác lẫn tốc độ, streaming độ trễ thấp, lượng tử hóa và phục vụ qua
  API tương thích OpenAI.

**Tiếng Việt được coi trọng ngang tiếng Anh:** chuẩn hóa văn bản có xử lý dấu thanh, benchmark
tiếng Việt, và một bài riêng về fine-tune với dữ liệu tiếng Việt.

**Dành cho ai:** kỹ sư ML và sinh viên đã biết Python và PyTorch cơ bản, muốn làm về tiếng nói.
Không cần biết trước về xử lý tín hiệu hay ASR.

## Danh sách bài giảng

Bài giảng viết bằng tiếng Anh. Mỗi bài có phần lý thuyết và một notebook đã chạy sẵn (có output),
mở được trên Colab. 🧪 = thuật toán chính của bài được tự cài đặt trong repo.
Notebook có ghi **GPU** chạy được trên T4 miễn phí của Colab; các notebook còn lại chạy bằng CPU.

| # | Bài | Mức độ | Thời lượng | Notebook |
|:-:|---|---|:-:|:-:|
| 00 | [Cài đặt, tham quan repo, lần nhận dạng đầu tiên](course/00_setup/README.md) | cơ bản | 1,5 giờ | [Mở][nb00] |
| 01 | [Âm thanh và đặc trưng âm học](course/01_audio_features/README.md) 🧪 | cơ bản | 3 giờ | [Mở][nb01] |
| 02 | [CTC (Connectionist Temporal Classification)](course/02_ctc/README.md) 🧪 | trung bình | 3,5 giờ | [Mở][nb02] |
| 03 | [Bộ mã hóa: Transformer → Conformer → FastConformer / Zipformer](course/03_encoders/README.md) 🧪 | trung bình | 3 giờ | [Mở][nb03] |
| 04 | [Mô hình encoder-decoder và Whisper](course/04_aed_whisper/README.md) | trung bình | 3 giờ | [Mở][nb04] **GPU** |
| 05 | [Transducer: RNN-T, pruned RNN-T, TDT](course/05_transducers/README.md) 🧪 | trung bình → nâng cao | 3,5 giờ | [Mở][nb05] |
| 06 | [Giải mã, mô hình ngôn ngữ, ưu tiên từ khóa](course/06_decoding_lm/README.md) 🧪 | trung bình | 3 giờ | [Mở][nb06] |
| 07 | [Học tự giám sát cho tiếng nói](course/07_ssl/README.md) | trung bình | 3 giờ | [Mở][nb07] **GPU** |
| 08 | [Speech-LLM: encoder + adapter + LLM](course/08_speech_llm/README.md) | trung bình | 3 giờ | [Mở][nb08] **GPU** |
| 09 | [ASR streaming](course/09_streaming/README.md) 🧪 | trung bình | 3 giờ | [Mở][nb09] |
| 10 | [Audio dài, timestamp, căn chỉnh cưỡng bức, phân tách người nói](course/10_long_form/README.md) | trung bình | 3 giờ | [Mở][nb10] **GPU** |
| 11 | [Đánh giá đúng cách](course/11_evaluation/README.md) 🧪 | trung bình | 2,5 giờ | [Mở][nb11] |
| 12 | [Fine-tune cho tiếng Việt](course/12_finetuning_vi/README.md) | nâng cao | 3 giờ | [Mở][nb12] **GPU** |
| 13 | [Lượng tử hóa và tối ưu hiệu năng](course/13_quantization/README.md) | trung bình | 2,5 giờ | [Mở][nb13] **GPU** |
| 14 | [Triển khai: xử lý lô và streaming trực tuyến](course/14_serving/README.md) 🧪 | trung bình | 2,5 giờ | [Mở][nb14] |
| 15 | [ASR trên thiết bị biên](course/15_edge/README.md) | trung bình | 3 giờ | [Mở][nb15] |
| 16 | [Xu hướng mới nhất (tháng 12/2026)](course/16_frontier/README.md) | nâng cao | 3 giờ | [Mở][nb16] |

**Ba lộ trình gợi ý**

| Nếu bạn muốn… | Học theo thứ tự |
|---|---|
| hiểu ASR từ gốc | 01 → 02 → 03 → 05 → 06 → 09 → 11 |
| sớm có dịch vụ ASR tiếng Việt | 11 → 04 → 08 → 12 → 13 → 14 |
| làm ASR độ trễ thấp / voice agent | 09 → 05 → 14 → 15 → 16 |

## Bắt đầu nhanh

**Trên trình duyệt (không cần cài gì):** bấm *Mở* ở bảng trên. Cell đầu tiên tự cài repo vào Colab;
các notebook GPU sẽ yêu cầu runtime T4.

**Trên máy của bạn** (cần [uv](https://docs.astral.sh/uv/) và `ffmpeg`):

```bash
git clone https://github.com/tuandung222/modern-asr-lectures-winter-2026.git
cd modern-asr-lectures-winter-2026
uv sync --group dev --extra serve      # thêm --extra hf để dùng model và dataset của 🤗
uv run pytest -m "not slow"            # bộ test nhanh, dưới 1 phút trên CPU
uv run masr toy-train --steps 400      # train Conformer-CTC trên CPU (~1 phút)
uv run masr bench -m phowhisper-large -d fleurs-vi --limit 200
uv run masr serve -m whisper-large-v3-turbo
```

## Những điểm riêng của tiếng Việt

- **Chuẩn hóa trước khi tính WER:** đưa Unicode về dạng NFC và thống nhất **vị trí dấu thanh**
  (`hòa`/`hoà`, `thủy`/`thuỷ`, `khỏe`/`khoẻ`). Bỏ qua bước này, WER có thể tăng vài điểm dù mô hình
  không nghe sai.
- **Không bao giờ bỏ dấu.** WER tính theo âm tiết, nên báo cáo kèm CER.
- **Số, ngày tháng, tiền tệ:** chọn dạng viết ("15/3") hay dạng nói ("mười lăm tháng ba") và áp
  dụng nhất quán cho cả nhãn lẫn kết quả.
- **Phương ngữ Bắc, Trung, Nam** khác nhau cả thanh điệu lẫn phụ âm; nếu được, hãy báo cáo WER theo
  từng vùng.

Chi tiết: [docs/vietnamese.md](docs/vietnamese.md) và [bài 12](course/12_finetuning_vi/README.md).

## Đóng góp

Mọi góp ý, bài giảng mới hay adapter cho model mới đều được hoan nghênh. Hãy đọc
[`AGENTS.md`](AGENTS.md) và [`docs/LECTURE_STYLE.md`](docs/LECTURE_STYLE.md), chạy
`uv run pytest -m "not slow"` và `uv run ruff check .` trước khi mở pull request.

## Giấy phép

Code và nội dung phát hành theo [Apache-2.0](LICENSE). Model và dataset dùng trong bài giảng giữ
giấy phép riêng; hãy kiểm tra trước khi dùng cho mục đích thương mại.

[nb00]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/00_setup.ipynb
[nb01]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/01_audio_features.ipynb
[nb02]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/02_ctc.ipynb
[nb03]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/03_encoders.ipynb
[nb04]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/04_aed_whisper.ipynb
[nb05]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/05_transducers.ipynb
[nb06]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/06_decoding_lm.ipynb
[nb07]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/07_ssl.ipynb
[nb08]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/08_speech_llm.ipynb
[nb09]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/09_streaming.ipynb
[nb10]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/10_long_form.ipynb
[nb11]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/11_evaluation.ipynb
[nb12]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/12_finetuning_vi.ipynb
[nb13]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/13_quantization.ipynb
[nb14]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/14_serving.ipynb
[nb15]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/15_edge.ipynb
[nb16]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/16_frontier.ipynb
