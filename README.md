# Text Mining – các bài lab

Notebook thực hành cho môn Text Mining: phân loại văn bản, hỏi đáp trích xuất, nhận dạng thực thể có tên (NER) và dùng LLM qua API.

## Danh sách lab

Các lab được đánh số theo chủ đề: `Lab<chủ đề>.<thứ tự>-<Chủ đề>-<Dữ liệu / bài toán>-<Phương pháp>.ipynb`.

### 1. Classification – phân loại văn bản

| Lab | Notebook | Nội dung | Dữ liệu |
|---|---|---|---|
| 1.1 | `Lab1.1-Classification-TREC-SVM.ipynb` | Phân loại câu hỏi với Bag-of-Words + LinearSVC | TREC |
| 1.2 | `Lab1.2-Classification-TREC-Pipeline.ipynb` | Gộp các bước thành `Pipeline` (TF-IDF + LinearSVC) | TREC |
| 1.3 | `Lab1.3-Classification-TREC-GridSearch.ipynb` | Dò siêu tham số bằng `GridSearchCV` | TREC |
| 1.4 | `Lab1.4-Classification-TREC-BERT.ipynb` | Fine-tune DistilBERT để phân loại câu hỏi | TREC |
| 1.5 | `Lab1.5-Classification-IMDb-BERT.ipynb` | Fine-tune DistilBERT để phân loại cảm xúc | IMDb |
| 1.6 | `Lab1.6-Classification-TREC-LLM-OpenAI.ipynb` | Phân loại bằng LLM (zero-shot / few-shot) qua OpenAI API | TREC |
| 1.7 | `Lab1.7-Classification-TREC-LLM-Qwen.ipynb` | Phân loại bằng LLM Qwen trên server của Khoa | TREC |
| 1.8 | `Lab1.8-Classification-TREC-DecisionModel.ipynb` | Phân loại bằng decision model TypeSafe `jev` | TREC |

### 2. Extraction – rút trích thông tin

| Lab | Notebook | Nội dung | Dữ liệu |
|---|---|---|---|
| 2.1 | `Lab2.1-Extraction-NER-CoNLL2003-CRF.ipynb` | NER với CRF và đặc trưng thủ công | CoNLL-2003 |
| 2.2 | `Lab2.2-Extraction-NER-CoNLL2003-BERT-Training.ipynb` | Fine-tune DistilBERT cho NER, so sánh với `dslim/bert-base-NER` | CoNLL-2003 |
| 2.3 | `Lab2.3-Extraction-NER-CoNLL2003-BERT-Inference.ipynb` | Dùng mô hình NER đã huấn luyện để dự đoán | CoNLL-2003 |
| 2.4 | `Lab2.4-Extraction-QA-SQuAD-BERT.ipynb` | Fine-tune DistilBERT cho hỏi đáp trích xuất | SQuAD |
| 2.5 | `Lab2.5-Extraction-StructuredOutput-LLM.ipynb` | Rút trích thông tin với structured output của LLM | – |
| 2.6 | `Lab2.6-Extraction-NER-CoNLL2003-LLM-Qwen.ipynb` | NER zero-shot với LLM Qwen (server FIT): prompt, đổi đầu ra có thẻ về nhãn BIO | CoNLL-2003 |
| 2.7 | `Lab2.7-Extraction-NER-VLSP2016-PhoBERT.ipynb` | NER tiếng Việt: fine-tune PhoBERT, tự căn nhãn theo subword | VLSP 2016 |
| 2.8 | `Lab2.8-Extraction-NER-VLSP2016-CRF.ipynb` | NER tiếng Việt với CRF, đặc trưng theo âm tiết và ngữ cảnh | VLSP 2016 |
| 2.9 | `Lab2.9-Extraction-NER-VLSP2016-LLM-Qwen.ipynb` | NER tiếng Việt zero-shot với LLM Qwen (server FIT), so sánh với PhoBERT và CRF | VLSP 2016 |
| 2.10 | `Lab2.10-Extraction-QA-ViQuAD2-XLMR.ipynb` | Hỏi đáp trích xuất tiếng Việt kiểu SQuAD 2.0: fine-tune XLM-RoBERTa, cửa sổ chồng lấn, câu hỏi không trả lời được | UIT-ViQuAD 2.0 |
| 2.11 | `Lab2.11-Extraction-QA-ViQuAD2-mBERT.ipynb` | Cùng bài với Lab 2.10 nhưng dùng mBERT, để so sánh hai mô hình đa ngữ | UIT-ViQuAD 2.0 |

### 3. LLM – dùng LLM qua API

| Lab | Notebook | Nội dung |
|---|---|---|
| 3.1 | `Lab3.1-LLM-UsingAPI.ipynb` | Cách gọi LLM qua API (nên xem trước Lab 1.6, 1.7 và 2.5) |

Các notebook BERT (Lab 1.4, 1.5, 2.2, 2.4, 2.7, 2.10, 2.11) có cùng một khung: Cấu hình → Dữ liệu → Tokenize → Mô hình → Huấn luyện → Đánh giá → Dự đoán.

## Cấu trúc thư mục

```
.
├── Lab*.ipynb              # các bài lab (mở và chạy từ thư mục gốc)
├── data/                   # dữ liệu: trec/, imdb/, conll2003/, vlsp2016/, viquad2/
├── output/                 # mô hình và checkpoint sau khi huấn luyện (không commit)
├── results/                # bảng so sánh các mô hình (TREC, NER, hỏi đáp); *_predictions/ = file dự đoán
├── scripts/
│   ├── eval_trec.py            # chạy lại inference của mọi mô hình TREC, cập nhật results/
│   ├── eval_ner.py             # so sánh các mô hình NER (CRF, BERT, LLM) trên CoNLL-2003
│   ├── eval_ner_vlsp2016.py    # so sánh các mô hình NER tiếng Việt (CRF, PhoBERT, LLM) trên VLSP 2016
│   ├── predict_ner_llm.py      # NER zero-shot bằng LLM (Qwen qua FIT API), lưu vào results/ner_predictions/
│   ├── ner_prompt.txt          # prompt NER dùng chung cho các LLM
│   ├── ner_prompt_vlsp2016.txt # prompt NER tiếng Việt theo quy ước VLSP 2016 (Lab 2.9)
│   ├── eval_qa_viquad2.py      # so sánh các mô hình hỏi đáp tiếng Việt (XLM-R, mBERT, LLM) trên UIT-ViQuAD 2.0
│   ├── qa_prompt_viquad2.txt   # prompt hỏi đáp trích xuất tiếng Việt cho LLM
│   ├── build_qa_viewer.py      # tạo results/qa_viquad2_viewer.html từ results/viquad2_predictions/ (dùng qa_viewer_template.html)
│   ├── build_ner_viewer.py     # tạo results/ner_viewer.html từ results/ner_predictions/ (dùng ner_viewer_template.html)
│   ├── build_trec_viewer.py    # tạo results/trec_viewer.html từ results/trec_predictions/ (dùng trec_viewer_template.html)
│   └── check_version.py        # ghi phiên bản thư viện đang cài vào requirements.txt
├── opus/                   # dự đoán zero-shot của Claude Opus trên TREC, NER (ner_testb/, ner_vlsp2016/) và hỏi đáp (qa_viquad2/)
├── jev-demo/               # trang web demo cho TypeSafe jev (Flask)
├── legacy/                 # bản notebook cũ, giữ lại để tham khảo
├── logs/                   # log gọi API (không commit)
├── requirements.txt
└── .env.sample             # mẫu khai báo proxy và khoá API
```

## Cài đặt

```bash
pip install -r requirements.txt
cp .env.sample .env        # rồi điền proxy (nếu cần) và khoá API (cho các lab dùng LLM)
```

Các notebook dùng đường dẫn tương đối (`data/...`, `output/...`), nên hãy mở Jupyter tại thư mục gốc của repo.

Cell đầu của mỗi notebook nạp cấu hình từ `.env` (proxy, khoá API) và chọn GPU (`CUDA_VISIBLE_DEVICES`). Proxy khai báo trong `.env` qua `HTTP_PROXY` / `HTTPS_PROXY`; máy không cần proxy thì bỏ các dòng đó.

## Kết quả

- So sánh các mô hình phân loại câu hỏi TREC: [`results/summary_trec_coarse.md`](results/summary_trec_coarse.md). Tạo lại bằng `python scripts/eval_trec.py`.
- Xem dự đoán của từng mô hình trên từng câu hỏi TREC, kèm ma trận nhầm lẫn: mở [`results/trec_viewer.html`](results/trec_viewer.html) bằng trình duyệt hoặc [xem trực tuyến](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/trec_viewer.html). Tạo lại bằng `python scripts/build_trec_viewer.py`.
- So sánh các mô hình NER trên CoNLL-2003 (CRF, DistilBERT tự fine-tune, `dslim/bert-base-NER`, Claude Opus và Qwen zero-shot): [`results/summary_ner_conll2003.md`](results/summary_ner_conll2003.md). Tạo lại bằng `python scripts/eval_ner.py --save`, sau khi đã chạy Lab 2.1 và Lab 2.2 để có mô hình trong `output/`.
- Xem và so sánh dự đoán NER của từng mô hình trên từng câu: mở [`results/ner_viewer.html`](results/ner_viewer.html) bằng trình duyệt (file tự chứa dữ liệu, không cần server) hoặc [xem trực tuyến](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/ner_viewer.html). Tạo lại bằng `python scripts/build_ner_viewer.py`.
- So sánh các mô hình NER tiếng Việt trên VLSP 2016 (CRF, PhoBERT, Claude Opus và Qwen zero-shot): [`results/summary_ner_vlsp2016.md`](results/summary_ner_vlsp2016.md). Tạo lại bằng `python scripts/eval_ner_vlsp2016.py --save`, sau khi đã chạy Lab 2.7 và Lab 2.8 để có mô hình trong `output/`. Xem dự đoán từng câu: mở [`results/ner_vlsp2016_viewer.html`](results/ner_vlsp2016_viewer.html) hoặc [xem trực tuyến](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/ner_vlsp2016_viewer.html); tạo lại bằng `python scripts/build_ner_viewer.py --dataset vlsp2016`.
- So sánh các mô hình hỏi đáp trích xuất tiếng Việt trên UIT-ViQuAD 2.0 (XLM-RoBERTa, mBERT, Claude Opus zero-shot), kèm kết quả của cuộc thi VLSP 2021 để tham khảo: [`results/summary_qa_viquad2.md`](results/summary_qa_viquad2.md). Tạo lại bằng `python scripts/eval_qa_viquad2.py --save`, sau khi đã chạy Lab 2.10 và 2.11. Xem câu trả lời của từng mô hình trên từng câu hỏi: mở [`results/qa_viquad2_viewer.html`](results/qa_viquad2_viewer.html) bằng trình duyệt hoặc [xem trực tuyến](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/qa_viquad2_viewer.html); tạo lại bằng `python scripts/build_qa_viewer.py`.
- Mô hình đã huấn luyện nằm trong `output/`: `trec_model`, `imdb_model`, `qa_squad_model`, `ner_conll2003_model`, `crf_conll2003.pkl`, `ner_vlsp2016_phobert`, `crf_vlsp2016.pkl`, `qa_viquad2_xlmr`, `qa_viquad2_mbert`.

## Ghi chú

```
git config --global user.email "ntson2002@gmail.com"
git config --global user.name "Son Nguyen"
```
