"""Tạo results/trec_viewer.html: trang xem và so sánh dự đoán của các mô hình trên TREC.

Đọc mọi file trong results/trec_predictions/*.json (tạo bởi scripts/eval_trec.py) rồi
nhúng dữ liệu vào một file HTML duy nhất, mở trực tiếp bằng trình duyệt, không cần server.

    python scripts/build_trec_viewer.py
"""

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results" / "trec_predictions"
TEMPLATE = ROOT / "scripts" / "trec_viewer_template.html"
OUT = ROOT / "results" / "trec_viewer.html"
LABELS = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]
SHORT = {  # tên ngắn cho tiêu đề cột; mô hình không có ở đây thì dùng tên file
    "lab1_svm_count13": "SVM Count", "lab2_svm_tfidf12": "SVM TF-IDF", "lab3_svm_tfidf12_c3": "SVM C=3",
    "bert_distilbert_best": "BERT best", "bert_distilbert_ckpt1364": "BERT last",
    "openai_gpt4omini_zeroshot": "GPT zero-shot", "openai_gpt4omini_fewshot": "GPT few-shot",
    "qwen_fit_zeroshot": "Qwen zero-shot", "qwen_fit_fewshot": "Qwen few-shot",
    "typesafe_jev": "TypeSafe", "opus_claude": "Opus",
}


def main():
    files = sorted(PRED_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"Không có file dự đoán nào trong {PRED_DIR.relative_to(ROOT)}")
    text = gold = None
    models = []
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        preds = r["predictions"]
        if text is None:
            text, gold = [p["text"] for p in preds], [p["gold"] for p in preds]
        assert [p["text"] for p in preds] == text and [p["gold"] for p in preds] == gold, f.name
        models.append({"name": r["name"], "short": SHORT.get(r["name"], r["name"]), "model": r["model"],
                       "type": r["type"], "file": f.name, "pred": [p["pred"] for p in preds]})

    data = {"built": datetime.now().strftime("%Y-%m-%d %H:%M"), "labels": LABELS,
            "text": text, "gold": gold, "models": models}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    OUT.write_text(html, encoding="utf-8")
    print(f"Đã ghi {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} KB): {len(text)} câu, {len(models)} mô hình")


if __name__ == "__main__":
    main()
