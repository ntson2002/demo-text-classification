"""Tạo results/qa_viquad2_viewer.html: trang xem và so sánh câu trả lời của các mô hình trên UIT-ViQuAD 2.0.

Đọc tập validation (data/viquad2/validation.parquet) và mọi file trong results/viquad2_predictions/*.json
(tạo bởi scripts/eval_qa_viquad2.py --save và các dự đoán LLM đã lưu) rồi nhúng dữ liệu vào một file HTML
duy nhất, mở trực tiếp bằng trình duyệt, không cần server.

    python scripts/build_qa_viewer.py
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVAL_FILE = ROOT / "data" / "viquad2" / "validation.parquet"
PRED_DIR = ROOT / "results" / "viquad2_predictions"
TEMPLATE = ROOT / "scripts" / "qa_viewer_template.html"
OUT = ROOT / "results" / "qa_viquad2_viewer.html"
SHORT = {"xlmr": "XLM-R", "mbert": "mBERT", "opus_claude": "Opus", "qwen_fit_zeroshot": "Qwen"}   # tên ngắn; không có thì dùng tên file


def main():
    files = sorted(PRED_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"Không có file dự đoán nào trong {PRED_DIR.relative_to(ROOT)}")
    df = pd.read_parquet(EVAL_FILE)
    contexts, titles = list(dict.fromkeys(df.context)), list(dict.fromkeys(df.title))
    cid, tid = {c: i for i, c in enumerate(contexts)}, {t: i for i, t in enumerate(titles)}
    models = []
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        models.append({"name": r["name"], "short": SHORT.get(r["name"], r["name"]), "model": r["model"], "type": r["type"],
                       "file": f.name, "pred": [r["predictions"].get(i, "") for i in df.id]})

    data = {"built": datetime.now().strftime("%Y-%m-%d %H:%M"), "ctx": contexts, "titles": titles,
            "cid": [cid[c] for c in df.context], "title": [tid[t] for t in df.title], "q": list(df.question),
            "gold": [list(a["text"]) for a in df.answers], "start": [[int(x) for x in a["answer_start"]] for a in df.answers],
            "models": models}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    OUT.write_text(html, encoding="utf-8")
    print(f"Đã ghi {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} KB): {len(df)} câu hỏi, {len(models)} mô hình")


if __name__ == "__main__":
    main()
