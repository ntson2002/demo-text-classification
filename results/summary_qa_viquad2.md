# So sánh các mô hình hỏi đáp trích xuất tiếng Việt

UIT-ViQuAD 2.0 `validation.parquet`: 3814 câu hỏi (2653 trả lời được, 1161 không trả lời được), chấm bằng metric `squad_v2` (thang 0–100). Với câu không trả lời được, mô hình chỉ được điểm khi trả lời rỗng. Tập test của bộ dữ liệu không công bố đáp án nên không dùng được.

Xem và so sánh câu trả lời từng câu hỏi: [qa_viquad2_viewer.html](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/qa_viquad2_viewer.html) (xem trực tuyến).

| | xlmr | mbert | opus_claude |
|---|---|---|---|
| EM | 55.5 | 56.7 | 79.7 |
| F1 | 65.2 | 67.2 | 90.5 |
| EM trả lời được (2653) | 53.0 | 53.0 | 72.2 |
| F1 trả lời được (2653) | 67.0 | 68.2 | 87.8 |
| EM không trả lời được (1161) | 61.2 | 65.0 | 96.7 |
| Thời gian (s) | 28.5 GPU | 28.8 GPU | – |
| Kích thước (MB) | 1126.9 | 712.0 | – |

Mô hình fine-tune (cửa sổ 384 token, chồng lấn 128, ngưỡng trả lời rỗng 0.0):
- `xlmr`: XLM-RoBERTa base, fine-tune (Lab 2.10); dự đoán lưu trong [xlmr.json](viquad2_predictions/xlmr.json).
- `mbert`: mBERT base cased, fine-tune (Lab 2.11); dự đoán lưu trong [mbert.json](viquad2_predictions/mbert.json).

LLM (zero-shot, không huấn luyện trên ViQuAD):
- `opus_claude`: Claude Opus 5.5 (Claude Code), zero-shot; prompt trong `scripts/qa_prompt_viquad2.txt`; dự đoán lưu trong [opus_claude.json](viquad2_predictions/opus_claude.json), 0 câu thiếu dự đoán (tính là trả lời rỗng).

## Tham khảo: kết quả của cuộc thi VLSP 2021 ViMRC

Tập validation ở đây chính là tập **Public Test** của cuộc thi (cùng 557 đoạn văn; bản Hugging Face còn 3.814 câu sau khi bỏ trùng, bản gốc 3.821 câu), nên có thể so với cột Public Test. Đáp án của Private Test không được công bố.

| Hệ thống | F1 Public Test | EM Public Test | F1 Private Test | EM Private Test |
|---|---|---|---|---|
| Người | 87.3 | 81.8 | 82.8 | 75.5 |
| Đội đứng đầu mỗi tập (XLM-R, ensemble) | 84.2 | 77.7 | 77.2 | 66.1 |
| Baseline của ban tổ chức (mBERT) | 63.0 | 53.5 | 60.3 | 49.4 |

Lưu ý khi so sánh: các đội thi có thể đã tinh chỉnh theo Public Test; LLM có thể đã gặp Wikipedia và bộ dữ liệu này khi huấn luyện.

Tạo bởi `python scripts/eval_qa_viquad2.py --save`.
