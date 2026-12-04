# TREC question classification — coarse level (6 classes), test = 500 questions (TREC_10)

| # | Model | Type | Notebook | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| 1 | Claude Opus 5.5 (Claude Code), zero-shot | LLM | opus/opus_trec_coarse_eval.py | **0.972** | 0.967 |
| 2 | DistilBERT-base-uncased fine-tuned, 4 epochs | Fine-tuned Transformer | Lab4-BERT-TREC-clean | **0.974** | 0.968 |
| 3 | DistilBERT-base-uncased fine-tuned, 4 epochs (checkpoint-1364) | Fine-tuned Transformer | Lab4-...Question Classification Final | 0.968 (Trainer) / 0.970 (reload) | – |
| 4 | Qwen-27B few-shot (3 examples/class) | LLM | Lab4-LLM-TREC-Qwen3.8 | 0.948 | 0.938 |
| 5 | jev-latest (TypeSafe decision model) | Decision model | Lab4-DecisionModel-TREC | 0.938 | 0.928 |
| 6 | Qwen-27B zero-shot | LLM | Lab4-LLM-TREC-Qwen3.8 | 0.926 | 0.893 |
| 7 | LinearSVC(C=3) + TF-IDF 1-2gram (GridSearch) | Classical ML | Lab3 | 0.892 | – |
| 8 | LinearSVC + Count 1-3gram | Classical ML | Lab1 | 0.886 | – |
| 9 | LinearSVC + TF-IDF 1-2gram (Pipeline) | Classical ML | Lab2 | 0.886 | – |
| 10 | gpt-4o-mini few-shot (3 examples/class) | LLM | Lab4-LLM-TREC-OpenAI | 0.870 | 0.847 |
| 11 | gpt-4o-mini zero-shot | LLM | Lab4-LLM-TREC-OpenAI | 0.836 | 0.799 |

Notes:
- Opus 0.972 includes 2 transcription slips (ids 108/109 swapped); intended labels give 0.976.
- Numbers taken from saved notebook outputs (not re-run). Lab3 GridSearch best CV score = 0.864.
