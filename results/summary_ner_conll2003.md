# So sánh các mô hình NER

CoNLL-2003 `eng.testb`: 3453 câu, 5648 thực thể, chấm mức thực thể (seqeval).

| | CRF | DistilBERT | bert-base-NER |
|---|---|---|---|
| Micro-F1 | 0.790 | 0.892 | 0.913 |
| Macro-F1 | 0.786 | 0.878 | 0.898 |
| Precision | 0.802 | 0.883 | 0.907 |
| Recall | 0.779 | 0.902 | 0.919 |
| F1 PER (1617) | 0.835 | 0.964 | 0.957 |
| F1 LOC (1668) | 0.826 | 0.906 | 0.931 |
| F1 ORG (1661) | 0.718 | 0.856 | 0.899 |
| F1 MISC (702) | 0.767 | 0.785 | 0.804 |
| Thời gian (s) | 0.4 CPU | 2.7 GPU | 4.6 GPU |
| Kích thước (MB) | 1.6 | 265.5 | 430.9 |

Tạo bởi `python scripts/eval_ner.py --save`.
