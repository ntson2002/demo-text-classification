"""So sánh các mô hình hỏi đáp trích xuất tiếng Việt trên tập validation của UIT-ViQuAD 2.0
(data/viquad2/validation.parquet; tập test của bộ này không công bố đáp án).

Chấm bằng metric squad_v2: Exact Match và F1, tách riêng nhóm câu trả lời được (HasAns)
và nhóm câu không trả lời được (NoAns, chỉ đúng khi mô hình trả lời rỗng).

    python scripts/eval_qa_viquad2.py                # các mô hình fine-tune + các dự đoán LLM đã lưu
    python scripts/eval_qa_viquad2.py --only xlmr    # chỉ một số mô hình (theo tên cột)
    python scripts/eval_qa_viquad2.py --save         # ghi bảng ra results/summary_qa_viquad2.md và
                                                     # dự đoán của mô hình fine-tune vào results/viquad2_predictions/

Mô hình fine-tune (bỏ qua nếu chưa có thư mục):
    output/qa_viquad2_xlmr     tạo bởi Lab2.10-Extraction-QA-ViQuAD2-XLMR.ipynb
    output/qa_viquad2_mbert    tạo bởi Lab2.11-Extraction-QA-ViQuAD2-mBERT.ipynb

Dự đoán của LLM lưu sẵn trong results/viquad2_predictions/*.json cũng được chấm và thêm vào bảng;
script này không gọi API.
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # chỉ dùng 1 GPU

import evaluate
import pandas as pd

EVAL_FILE = ROOT / "data" / "viquad2" / "validation.parquet"
PRED_DIR = ROOT / "results" / "viquad2_predictions"
SPLIT = "viquad2 validation"
LOCAL_MODELS = {   # tên cột -> (thư mục mô hình, tên hiển thị)
    "xlmr": (ROOT / "output" / "qa_viquad2_xlmr", "XLM-RoBERTa base, fine-tune (Lab 2.10)"),
    "mbert": (ROOT / "output" / "qa_viquad2_mbert", "mBERT base cased, fine-tune (Lab 2.11)"),
}

# Kết quả đã công bố, chép từ Bảng 7 của bài báo tổng kết cuộc thi (Nguyen et al., 2022, arXiv:2203.11400)
REFERENCE = [
    "## Tham khảo: kết quả của cuộc thi VLSP 2021 ViMRC", "",
    "Tập validation ở đây chính là tập **Public Test** của cuộc thi (cùng 557 đoạn văn; bản Hugging Face còn 3.814 câu sau khi bỏ trùng, "
    "bản gốc 3.821 câu), nên có thể so với cột Public Test. Đáp án của Private Test không được công bố.", "",
    "| Hệ thống | F1 Public Test | EM Public Test | F1 Private Test | EM Private Test |", "|---|---|---|---|---|",
    "| Người | 87.3 | 81.8 | 82.8 | 75.5 |",
    "| Đội đứng đầu mỗi tập (XLM-R, ensemble) | 84.2 | 77.7 | 77.2 | 66.1 |",
    "| Baseline của ban tổ chức (mBERT) | 63.0 | 53.5 | 60.3 | 49.4 |", "",
    "Lưu ý khi so sánh: các đội thi có thể đã tinh chỉnh theo Public Test; LLM có thể đã gặp Wikipedia và bộ dữ liệu này khi huấn luyện.", "",
]

VIEWER_URL = ("https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/"
              "blob/main/results/qa_viquad2_viewer.html")

# Giống Lab 2.10 và 2.11
MAX_LENGTH, STRIDE, MAX_ANSWER_TOKENS, N_BEST, NULL_THRESHOLD = 384, 128, 50, 20, 0.0


def load_examples():
    df = pd.read_parquet(EVAL_FILE)
    return [{"id": r.id, "question": r.question, "context": r.context,
             "answers": {"text": list(r.answers["text"]), "answer_start": [int(x) for x in r.answers["answer_start"]]},
             "is_impossible": bool(r.is_impossible)} for r in df.itertuples()]


def predict_local(model_dir, examples, batch_size=64):
    """Chạy mô hình fine-tune: cửa sổ chồng lấn -> logits -> đoạn tốt nhất hoặc rỗng. Trả về ({id: text}, giây)."""
    import numpy as np
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(device).eval()

    t0 = time.time()
    enc = tokenizer([e["question"].strip() for e in examples], [e["context"] for e in examples],
                    max_length=MAX_LENGTH, truncation="only_second", stride=STRIDE,
                    return_overflowing_tokens=True, return_offsets_mapping=True)
    sample_map = enc["overflow_to_sample_mapping"]
    n = len(enc["input_ids"])
    starts, ends = [], []
    for b in range(0, n, batch_size):
        # mọi đầu vào của mô hình: input_ids, attention_mask và token_type_ids (mBERT cần, XLM-R không có)
        batch = tokenizer.pad({k: enc[k][b:b + batch_size] for k in tokenizer.model_input_names if k in enc}, return_tensors="pt")
        with torch.no_grad():
            out = model(**{k: v.to(device) for k, v in batch.items()})
        starts.extend(out.start_logits.float().cpu().numpy())
        ends.extend(out.end_logits.float().cpu().numpy())

    best = {}   # chỉ số câu hỏi -> [text, span_score, null_score]
    for i in range(n):
        ex = examples[sample_map[i]]
        seq_ids, offsets = enc.sequence_ids(i), enc["offset_mapping"][i]
        cur = best.setdefault(sample_map[i], ["", -1e9, 1e9])
        cur[2] = min(cur[2], float(starts[i][0] + ends[i][0]))
        for s in np.argsort(starts[i])[::-1][:N_BEST]:
            for e in np.argsort(ends[i])[::-1][:N_BEST]:
                if s >= len(offsets) or e >= len(offsets) or seq_ids[s] != 1 or seq_ids[e] != 1:
                    continue
                if e < s or e - s + 1 > MAX_ANSWER_TOKENS:
                    continue
                score = float(starts[i][s] + ends[i][e])
                if score > cur[1]:
                    cur[0], cur[1] = ex["context"][offsets[s][0]:offsets[e][1]].strip(), score
    preds = {examples[k]["id"]: (text if span - null > NULL_THRESHOLD else "") for k, (text, span, null) in best.items()}
    return preds, time.time() - t0


def dir_size_mb(path):
    return sum(f.stat().st_size for f in Path(path).glob("*") if f.is_file()) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", help="chỉ chấm các mô hình này (tên cột)")
    ap.add_argument("--save", action="store_true", help="ghi results/summary_qa_viquad2.md và dự đoán của mô hình fine-tune")
    args = ap.parse_args()

    examples = load_examples()
    ids = [e["id"] for e in examples]
    references = [{"id": e["id"], "answers": e["answers"]} for e in examples]
    metric = evaluate.load("squad_v2")
    columns = []   # (tên, điểm, thông tin thêm)

    def score(preds):
        return metric.compute(
            predictions=[{"id": i, "prediction_text": preds.get(i, ""), "no_answer_probability": 0.0 if preds.get(i, "") else 1.0} for i in ids],
            references=references)

    for name, (path, label) in LOCAL_MODELS.items():
        if (args.only and name not in args.only) or not path.exists():
            continue
        preds, secs = predict_local(path, examples)
        columns.append((name, score(preds), {"type": "local", "model": label, "time": f"{secs:.1f} GPU", "size": f"{dir_size_mb(path):.1f}"}))
        if args.save:
            PRED_DIR.mkdir(parents=True, exist_ok=True)
            json.dump({"name": name, "model": label, "type": "local", "split": SPLIT,
                       "time": datetime.now().isoformat(timespec="seconds"), "n_questions": len(ids), "predictions": preds},
                      open(PRED_DIR / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for f in sorted(PRED_DIR.glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        if d.get("type") != "LLM" or (args.only and d["name"] not in args.only):
            continue
        columns.append((d["name"], score(d["predictions"]), {"type": "LLM", "model": d["model"], "file": f.name,
                                                             "prompt": d.get("prompt"), "missing": len(set(ids) - set(d["predictions"]))}))

    if not columns:
        print("Không có mô hình nào để chấm.")
        return
    n_has, n_no = int(columns[0][1]["HasAns_total"]), int(columns[0][1]["NoAns_total"])
    rows = [("EM", "exact"), ("F1", "f1"), (f"EM trả lời được ({n_has})", "HasAns_exact"), (f"F1 trả lời được ({n_has})", "HasAns_f1"),
            (f"EM không trả lời được ({n_no})", "NoAns_exact")]
    lines = ["| | " + " | ".join(c[0] for c in columns) + " |", "|---|" + "---|" * len(columns)]
    for label, key in rows:
        lines.append(f"| {label} | " + " | ".join(f"{c[1][key]:.1f}" for c in columns) + " |")
    lines.append("| Thời gian (s) | " + " | ".join(c[2].get("time", "–") for c in columns) + " |")
    lines.append("| Kích thước (MB) | " + " | ".join(c[2].get("size", "–") for c in columns) + " |")
    table = "\n".join(lines)
    print(f"UIT-ViQuAD 2.0 validation: {len(ids)} câu hỏi ({n_has} trả lời được, {n_no} không trả lời được)\n")
    print(table)

    if args.save:
        out = [f"# So sánh các mô hình hỏi đáp trích xuất tiếng Việt", "",
               f"UIT-ViQuAD 2.0 `validation.parquet`: {len(ids)} câu hỏi ({n_has} trả lời được, {n_no} không trả lời được), "
               "chấm bằng metric `squad_v2` (thang 0–100). Với câu không trả lời được, mô hình chỉ được điểm khi trả lời rỗng. "
               "Tập test của bộ dữ liệu không công bố đáp án nên không dùng được.", "",
               f"Xem và so sánh câu trả lời từng câu hỏi: [qa_viquad2_viewer.html]({VIEWER_URL}) (xem trực tuyến).", "", table, ""]
        local = [c for c in columns if c[2]["type"] == "local"]
        if local:
            out.append(f"Mô hình fine-tune (cửa sổ {MAX_LENGTH} token, chồng lấn {STRIDE}, ngưỡng trả lời rỗng {NULL_THRESHOLD}):")
            out += [f"- `{c[0]}`: {c[2]['model']}; dự đoán lưu trong [{c[0]}.json](viquad2_predictions/{c[0]}.json)." for c in local]
            out.append("")
        llm = [c for c in columns if c[2]["type"] == "LLM"]
        if llm:
            out.append("LLM (zero-shot, không huấn luyện trên ViQuAD):")
            out += [f"- `{c[0]}`: {c[2]['model']}; prompt trong `{c[2]['prompt']}`; dự đoán lưu trong "
                    f"[{c[2]['file']}](viquad2_predictions/{c[2]['file']}), {c[2]['missing']} câu thiếu dự đoán (tính là trả lời rỗng)." for c in llm]
            out.append("")
        out += REFERENCE
        out.append("Tạo bởi `python scripts/eval_qa_viquad2.py --save`.")
        (ROOT / "results" / "summary_qa_viquad2.md").write_text("\n".join(out) + "\n", encoding="utf-8")
        print("\nĐã ghi results/summary_qa_viquad2.md")


if __name__ == "__main__":
    main()
