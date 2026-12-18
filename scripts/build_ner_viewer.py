"""Tạo results/ner_viewer.html: trang xem và so sánh dự đoán NER của các mô hình.

Đọc mọi file trong results/ner_predictions/*.json (tạo bởi scripts/eval_ner.py --save
và scripts/predict_ner_llm.py) rồi nhúng dữ liệu vào một file HTML duy nhất, mở trực
tiếp bằng trình duyệt, không cần server.

    python scripts/build_ner_viewer.py
"""

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results" / "ner_predictions"
TEMPLATE = ROOT / "scripts" / "ner_viewer_template.html"
OUT = ROOT / "results" / "ner_viewer.html"
ORDER = ["CRF", "DistilBERT", "bert-base-NER"]      # mô hình cục bộ trước, LLM sau


def to_spans(labels):
    """Nhãn BIO -> danh sách [vị trí đầu, vị trí cuối, loại] (cùng cách tách với seqeval)."""
    spans, start, typ = [], None, None
    for i, label in enumerate(labels + ["O"]):
        prefix, _, t = label.partition("-")
        if start is not None and (prefix != "I" or t != typ):
            spans.append([start, i - 1, typ])
            start = None
        if prefix in ("B", "I") and start is None:
            start, typ = i, t
    return spans


def doc_ids(split, n_sentences):
    """Số thứ tự văn bản của từng câu, theo các dòng -DOCSTART- trong file dữ liệu."""
    ids, doc, in_sentence = [], -1, False
    for line in open(ROOT / "data" / "conll2003" / f"eng.{split}"):
        line = line.strip()
        if line.startswith("-DOCSTART-"):
            doc, in_sentence = doc + 1, False
        elif not line:
            in_sentence = False
        elif not in_sentence:
            ids.append(max(doc, 0))
            in_sentence = True
    assert len(ids) == n_sentences, (len(ids), n_sentences)
    return ids


def main():
    files = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(PRED_DIR.glob("*.json"))]
    if not files:
        raise SystemExit(f"Không có file dự đoán nào trong {PRED_DIR.relative_to(ROOT)}")
    files.sort(key=lambda r: (ORDER.index(r["name"]) if r["name"] in ORDER else len(ORDER), r["name"]))

    first = files[0]
    tokens = [s["tokens"] for s in first["sentences"]]
    gold = [s["gold"] for s in first["sentences"]]
    models = []
    for r in files:
        if r["split"] != first["split"] or [s["tokens"] for s in r["sentences"]] != tokens:
            print(f"Bỏ qua {r['name']}: không cùng tập dữ liệu với {first['name']}")
            continue
        assert [s["gold"] for s in r["sentences"]] == gold, r["name"]
        models.append({"name": r["name"], "model": r["model"], "unparsed": r["unparsed_sentence_ids"],
                       "pred": [to_spans(s["pred"]) for s in r["sentences"]]})

    data = {"split": f"eng.{first['split']}", "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "tokens": tokens, "doc": doc_ids(first["split"], len(tokens)),
            "gold": [to_spans(g) for g in gold], "models": models}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    OUT.write_text(html, encoding="utf-8")
    print(f"Đã ghi {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB): "
          f"{len(tokens)} câu, {len(models)} mô hình: {', '.join(m['name'] for m in models)}")


if __name__ == "__main__":
    main()
