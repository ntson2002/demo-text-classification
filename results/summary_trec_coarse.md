# TREC question classification — coarse level (6 classes), test = 500 questions (TREC_10)

Cập nhật: 2026-12-04 20:42, chạy lại bằng `python scripts/eval_trec.py`.

Xem dự đoán từng câu và ma trận nhầm lẫn: [trec_viewer.html](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/trec_viewer.html) (xem trực tuyến).

| # | Model | Type | Notebook | Accuracy | Macro F1 | Predictions |
|---|---|---|---|---|---|---|
| 1 | DistilBERT fine-tuned, best checkpoint (epoch 3, checkpoint-1023) | Fine-tuned Transformer | Lab1.4-Classification-TREC-BERT | **0.974** | 0.968 | [bert_distilbert_best.json](trec_predictions/bert_distilbert_best.json) |
| 2 | Claude Opus 5.5 (Claude Code), zero-shot | LLM | opus/opus_trec_coarse_eval.py | 0.972 | 0.967 | [opus_claude.json](trec_predictions/opus_claude.json) |
| 3 | DistilBERT fine-tuned, last checkpoint (epoch 4, checkpoint-1364) | Fine-tuned Transformer | Lab1.4-Classification-TREC-BERT | 0.972 | 0.966 | [bert_distilbert_ckpt1364.json](trec_predictions/bert_distilbert_ckpt1364.json) |
| 4 | Qwen-27B few-shot (3 examples/class) | LLM | Lab1.7-Classification-TREC-LLM-Qwen | 0.948 | 0.938 | [qwen_fit_fewshot.json](trec_predictions/qwen_fit_fewshot.json) |
| 5 | jev-latest (TypeSafe decision model) | Decision model | Lab1.8-Classification-TREC-DecisionModel | 0.938 | 0.928 | [typesafe_jev.json](trec_predictions/typesafe_jev.json) |
| 6 | Qwen-27B zero-shot | LLM | Lab1.7-Classification-TREC-LLM-Qwen | 0.926 | 0.893 | [qwen_fit_zeroshot.json](trec_predictions/qwen_fit_zeroshot.json) |
| 7 | LinearSVC(C=3) + TF-IDF 1-2gram (GridSearch) | Classical ML | Lab1.3 | 0.892 | 0.888 | [lab3_svm_tfidf12_c3.json](trec_predictions/lab3_svm_tfidf12_c3.json) |
| 8 | LinearSVC + Count 1-3gram | Classical ML | Lab1.1 | 0.886 | 0.885 | [lab1_svm_count13.json](trec_predictions/lab1_svm_count13.json) |
| 9 | LinearSVC + TF-IDF 1-2gram (Pipeline) | Classical ML | Lab1.2 | 0.886 | 0.882 | [lab2_svm_tfidf12.json](trec_predictions/lab2_svm_tfidf12.json) |
| 10 | gpt-4o-mini few-shot (3 examples/class) | LLM | Lab1.6-Classification-TREC-LLM-OpenAI | 0.874 | 0.859 | [openai_gpt4omini_fewshot.json](trec_predictions/openai_gpt4omini_fewshot.json) |
| 11 | gpt-4o-mini zero-shot | LLM | Lab1.6-Classification-TREC-LLM-OpenAI | 0.844 | 0.810 | [openai_gpt4omini_zeroshot.json](trec_predictions/openai_gpt4omini_zeroshot.json) |

Notes:
- Mọi model được chấm trên cùng 500 câu với cùng hàm metric (sklearn, macro F1 trên 6 nhãn).
- Classical ML được train lại từ đầu (vài giây) vì notebook không lưu model; cấu hình giống Lab1.1/1.2/1.3.
- DistilBERT: `output/trec_model` là best checkpoint của lần train gần nhất (Lab1.4-Classification-TREC-BERT, checkpoint-1023 = epoch 3); `checkpoint-1364` là epoch 4. Cả notebook Final và notebook clean đều ghi vào `output/trec_model`, nên đây là model của lần train sau cùng.
- LLM gọi với temperature=0; kết quả vẫn có thể lệch nhẹ giữa các lần chạy.
- Claude Opus 5.5 không chạy lại được (không có API key Anthropic): dùng lại dự đoán trong `opus/opus_trec_test_coarse_predictions.json` (0.972; có 2 nhãn bị gõ đổi chỗ ở id 108/109, nếu sửa thì là 0.976).
