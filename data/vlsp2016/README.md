# VLSP 2016 – NER tiếng Việt

Dữ liệu nhận dạng thực thể có tên của cuộc thi VLSP 2016, lấy từ báo điện tử tiếng Việt, đã tách từ sẵn. Bốn loại thực thể: PER, LOC, ORG, MISC, gán nhãn theo chuẩn BIO.

| File | Câu | Thực thể | Nội dung |
|---|---|---|---|
| `train.txt` | 14.860 | 13.774 | Mỗi dòng `từ<TAB>nhãn`, câu cách nhau bằng dòng trống |
| `dev.txt` | 1.999 | 1.443 | Như trên |
| `test.txt` | 2.831 | 2.994 | Như trên (tập test chính thức) |
| `test_full_5col.txt` | 2.831 | 2.994 | Tập test bản gốc 5 cột: từ, từ loại, cụm từ, nhãn NER, nhãn NER lồng |

## Nguồn
- `train.txt`, `dev.txt`: dataset Hugging Face `jester6136/vlsp2016`, đã cắt bỏ phần văn bản bổ sung sau `<EOS>` (không thuộc VLSP).
- `test.txt`, `test_full_5col.txt`: repo GitHub `phuonglh/ai.vitk.ner` (`src/main/resources/ner/vi/test.txt`).

## Giấy phép
Trên Hugging Face, `SEACrowd/vlsp2016_ner` ghi giấy phép CC BY-NC 4.0: chỉ dùng cho mục đích phi thương mại. Bản gốc do VLSP (vlsp.org.vn) cung cấp cho mục đích nghiên cứu.

## Lưu ý
- 78 câu của tập test cũng xuất hiện trong tập train; 6 câu trùng giữa train và dev.
- Có 5 nhãn `I-` không đi sau `B-` cùng loại (3 ở train, 2 ở test), giữ nguyên như bản gốc.
