# So sánh các mô hình NER

CoNLL-2003 `eng.testb`: 3453 câu, 5648 thực thể, chấm mức thực thể (seqeval).

Xem và so sánh dự đoán từng câu: [ner_viewer.html](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/ner_viewer.html) (xem trực tuyến).

| | CRF | DistilBERT | bert-base-NER | opus_claude | qwen_fit_zeroshot |
|---|---|---|---|---|---|
| Micro-F1 | 0.790 | 0.892 | 0.913 | 0.942 | 0.891 |
| Macro-F1 | 0.786 | 0.878 | 0.898 | 0.931 | 0.871 |
| Precision | 0.802 | 0.883 | 0.907 | 0.941 | 0.906 |
| Recall | 0.779 | 0.902 | 0.919 | 0.944 | 0.876 |
| F1 PER (1617) | 0.835 | 0.964 | 0.957 | 0.987 | 0.957 |
| F1 LOC (1668) | 0.826 | 0.906 | 0.931 | 0.939 | 0.891 |
| F1 ORG (1661) | 0.718 | 0.856 | 0.899 | 0.935 | 0.882 |
| F1 MISC (702) | 0.767 | 0.785 | 0.804 | 0.864 | 0.755 |
| Thời gian (s) | 0.4 CPU | 2.5 GPU | 4.7 GPU | – | – |
| Kích thước (MB) | 1.6 | 265.5 | 430.9 | – | – |

LLM (zero-shot, prompt trong `scripts/ner_prompt.txt`) được xem cả văn bản, còn CRF và BERT chỉ xem từng câu:
- `opus_claude`: Claude Opus 5.5 (Claude Code), zero-shot; dự đoán lưu trong [opus_claude.json](ner_predictions/opus_claude.json), 0 câu không đọc được.
- `qwen_fit_zeroshot`: Qwen-27B (FIT API), zero-shot; dự đoán lưu trong [qwen_fit_zeroshot.json](ner_predictions/qwen_fit_zeroshot.json), 39 câu không đọc được.

Tạo bởi `python scripts/eval_ner.py --save`.
