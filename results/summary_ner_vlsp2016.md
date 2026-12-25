# So sánh các mô hình NER tiếng Việt

VLSP 2016 `test.txt`: 2831 câu, 2996 thực thể, chấm mức thực thể (seqeval).

Xem và so sánh dự đoán từng câu: [ner_vlsp2016_viewer.html](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/ner_vlsp2016_viewer.html) (xem trực tuyến).

| | CRF | PhoBERT | opus_claude | qwen_fit_zeroshot |
|---|---|---|---|---|
| Micro-F1 | 0.851 | 0.937 | 0.938 | 0.879 |
| Macro-F1 | 0.780 | 0.895 | 0.891 | 0.757 |
| Precision | 0.885 | 0.931 | 0.938 | 0.874 |
| Recall | 0.820 | 0.942 | 0.938 | 0.885 |
| F1 PER (1294) | 0.890 | 0.976 | 0.975 | 0.968 |
| F1 LOC (1379) | 0.866 | 0.940 | 0.940 | 0.866 |
| F1 ORG (274) | 0.537 | 0.749 | 0.772 | 0.650 |
| F1 MISC (49) | 0.828 | 0.915 | 0.878 | 0.543 |
| Thời gian (s) | 1.9 CPU | 5.4 GPU | – | – |
| Kích thước (MB) | 1.3 | 537.7 | – | – |

LLM (zero-shot, prompt trong `scripts/ner_prompt_vlsp2016.txt`) được xem nhiều câu liên tiếp làm ngữ cảnh, còn CRF và PhoBERT chỉ xem từng câu:
- `opus_claude`: Claude Opus 5.5 (Claude Code), zero-shot; dự đoán lưu trong [opus_claude.json](vlsp2016_predictions/opus_claude.json), 0 câu không đọc được.
- `qwen_fit_zeroshot`: Qwen-27B (FIT API), zero-shot; dự đoán lưu trong [qwen_fit_zeroshot.json](vlsp2016_predictions/qwen_fit_zeroshot.json), 12 câu không đọc được.

Tạo bởi `python scripts/eval_ner_vlsp2016.py --save`.
