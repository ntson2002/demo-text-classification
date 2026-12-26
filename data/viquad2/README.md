# UIT-ViQuAD 2.0 – Hỏi đáp trích xuất tiếng Việt

Bộ dữ liệu đọc hiểu tiếng Việt của nhóm NLP@UIT, xây dựng từ Wikipedia tiếng Việt theo kiểu SQuAD 2.0: mỗi mẫu gồm một đoạn văn, một câu hỏi và đáp án là một đoạn trích trong đoạn văn. Bản 2.0 (dùng trong cuộc thi VLSP 2021 ViMRC) có thêm các câu hỏi **không trả lời được** từ đoạn văn.

| File | Câu hỏi | Trả lời được | Không trả lời được | Đoạn văn | Bài Wikipedia |
|---|---|---|---|---|---|
| `train.parquet` | 28.454 | 19.238 | 9.216 | 4.101 | 138 |
| `validation.parquet` | 3.814 | 2.653 | 1.161 | 557 | 19 |
| `test.parquet` | 7.301 | không có nhãn | không có nhãn | 1.241 | 48 |

## Các cột
- `id`, `uit_id`: mã câu hỏi.
- `title`: tên bài Wikipedia.
- `context`: đoạn văn.
- `question`: câu hỏi.
- `answers`: `{"text": [...], "answer_start": [...]}`, vị trí tính theo ký tự trong `context`. Rỗng khi câu hỏi không trả lời được.
- `is_impossible`: `True` nếu đoạn văn không chứa đáp án.
- `plausible_answers`: với câu không trả lời được, một đoạn trích "có vẻ đúng nhưng sai", cùng cấu trúc với `answers`.

Đọc bằng pandas: `pd.read_parquet("data/viquad2/train.parquet")`, hoặc bằng datasets:
`load_dataset("parquet", data_files={"train": "data/viquad2/train.parquet", "validation": "data/viquad2/validation.parquet"})`.

## Nguồn
Dataset Hugging Face `taidng/UIT-ViQuAD2.0` (cập nhật 2024-04-13), ba file parquet giữ nguyên nội dung, chỉ đổi tên. Theo mô tả ở đó, bản này đã bỏ một số câu hỏi và đáp án trùng lặp so với bản gốc.

## Giấy phép
Trang Hugging Face không ghi giấy phép. Bài báo gốc nói bộ dữ liệu được cung cấp tự do cho cộng đồng nghiên cứu; bản chính thức do nhóm tác giả phát hành tại https://nlp.uit.edu.vn/datasets. Nên coi là chỉ dùng cho nghiên cứu và giảng dạy.

## Lưu ý
- Tập test **không có đáp án** (`answers` rỗng, `is_impossible` luôn là `False`): không dùng để chấm điểm được. Hãy đánh giá trên `validation`.
- Tập train mỗi câu có một đáp án; tập validation có từ 1 đến 3 đáp án cho mỗi câu trả lời được.
- Khoảng 0,8% đáp án của train (154 / 19.238) và 0,5% của validation (22 / 4.065) có `answer_start` không khớp chính xác với `text` trong `context`.
- Train và validation không dùng chung đoạn văn nào. Tập test dùng chung 449 đoạn văn với train và 133 với validation (câu hỏi thì khác).
- Đoạn văn dài: trung vị khoảng 740 ký tự, dài nhất 7.221 ký tự ở train.

## Trích dẫn
- Nguyen et al. (2020), *A Vietnamese Dataset for Evaluating Machine Reading Comprehension*, COLING 2020. https://aclanthology.org/2020.coling-main.233
- Nguyen et al. (2022), *VLSP 2021-ViMRC Challenge: Vietnamese Machine Reading Comprehension*, VNU Journal of Science: Computer Science and Communication Engineering 38(2).
