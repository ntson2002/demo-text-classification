"""So sánh các mô hình NER trên tập test CoNLL-2003 (data/conll2003/eng.testb).

Chấm ở mức thực thể bằng seqeval (một thực thể chỉ đúng khi đúng cả biên lẫn loại),
nên điểm của CRF ở đây thấp hơn điểm mức token in trong notebook Lab2.1.

    python scripts/eval_ner.py                      # CRF + DistilBERT + dslim/bert-base-NER
    python scripts/eval_ner.py --only crf           # chỉ một số mô hình (theo tên cột)
    python scripts/eval_ner.py --model my=path/or/hub-id   # thêm mô hình transformers khác
    python scripts/eval_ner.py --split testa        # chấm trên tập validation
    python scripts/eval_ner.py --save               # ghi bảng ra results/summary_ner_conll2003.md và
                                                    # dự đoán của CRF/BERT vào results/ner_predictions/

Mô hình cần có sẵn:
    output/crf_conll2003.pkl      tạo bởi Lab2.1-Extraction-NER-CoNLL2003-CRF.ipynb
    output/ner_conll2003_model    tạo bởi Lab2.2-Extraction-NER-CoNLL2003-BERT-Training.ipynb
    dslim/bert-base-NER           tải từ Hugging Face (cần proxy trong .env)

Dự đoán của LLM lưu sẵn trong results/ner_predictions/*.json (tạo bởi
scripts/predict_ner_llm.py) cũng được chấm và thêm vào bảng; script này không gọi API.
"""

import argparse
import json
import os
import pickle
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")                           # proxy để tải mô hình từ Hugging Face
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # chỉ dùng 1 GPU

from seqeval.metrics import classification_report

DATA_DIR = ROOT / "data" / "conll2003"
CRF_PATH = ROOT / "output" / "crf_conll2003.pkl"
PRED_DIR = ROOT / "results" / "ner_predictions"     # dự đoán của LLM đã lưu sẵn
TRANSFORMER_MODELS = {
    "DistilBERT": "output/ner_conll2003_model",
    "bert-base-NER": "dslim/bert-base-NER",
}
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]


# --- Đọc dữ liệu và đặc trưng CRF: giống hệt notebook Lab2.1 -----------------

def read_conll(path):
    """Đọc file CoNLL -> danh sách câu, mỗi câu là danh sách (từ, POS, nhãn NER)."""
    sents, sent = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("-DOCSTART-"):
                if sent:
                    sents.append(sent)
                sent = []
            else:
                word, pos, _chunk, ner = line.split()
                sent.append((word, pos, ner))
    if sent:
        sents.append(sent)
    return sents


def word2features(sent, i):
    word, postag = sent[i][0], sent[i][1]
    features = {
        "bias": 1.0,
        "word.lower()": word.lower(),
        "word[-3:]": word[-3:],
        "word[-2:]": word[-2:],
        "word.isupper()": word.isupper(),
        "word.istitle()": word.istitle(),
        "word.isdigit()": word.isdigit(),
        "postag": postag,
        "postag[:2]": postag[:2],
    }
    for offset, prefix in [(-1, "-1:"), (1, "+1:")]:
        j = i + offset
        if 0 <= j < len(sent):
            w, p = sent[j][0], sent[j][1]
            features.update({
                prefix + "word.lower()": w.lower(),
                prefix + "word.istitle()": w.istitle(),
                prefix + "word.isupper()": w.isupper(),
                prefix + "postag": p,
                prefix + "postag[:2]": p[:2],
            })
    if i == 0:
        features["BOS"] = True
    if i == len(sent) - 1:
        features["EOS"] = True
    return features


# --- Dự đoán ------------------------------------------------------------------

def predict_crf(sents):
    with open(CRF_PATH, "rb") as f:
        crf = pickle.load(f)
    start = time.time()
    X = [[word2features(s, i) for i in range(len(s))] for s in sents]
    y_pred = [list(p) for p in crf.predict(X)]
    return y_pred, time.time() - start, CRF_PATH.stat().st_size / 1e6, "CPU"


def predict_transformer(path, sents, batch_size=64):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).to(device).eval()
    words = [[w for w, _, _ in s] for s in sents]

    y_pred, start = [], time.time()
    for i in range(0, len(words), batch_size):
        batch = words[i:i + batch_size]
        enc = tokenizer(batch, is_split_into_words=True, truncation=True,
                        padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model(**enc).logits.argmax(-1).cpu()
        for j, ws in enumerate(batch):
            # Nhãn của một từ = nhãn của subword đầu tiên; từ bị cắt do truncation -> "O"
            first = {}
            for pos, wid in enumerate(enc.word_ids(j)):
                if wid is not None and wid not in first:
                    first[wid] = model.config.id2label[ids[j, pos].item()]
            y_pred.append([first.get(k, "O") for k in range(len(ws))])
    seconds = time.time() - start
    size_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6
    return y_pred, seconds, size_mb, "GPU" if device == "cuda" else "CPU"


# --- Bảng kết quả -------------------------------------------------------------

def build_table(results, support):
    names = list(results)
    rows = [("Micro-F1", [f"{results[n]['report']['micro avg']['f1-score']:.3f}" for n in names]),
            ("Macro-F1", [f"{results[n]['report']['macro avg']['f1-score']:.3f}" for n in names]),
            ("Precision", [f"{results[n]['report']['micro avg']['precision']:.3f}" for n in names]),
            ("Recall", [f"{results[n]['report']['micro avg']['recall']:.3f}" for n in names])]
    for t in ENTITY_TYPES:
        rows.append((f"F1 {t} ({support[t]})", [f"{results[n]['report'][t]['f1-score']:.3f}" for n in names]))
    rows.append(("Thời gian (s)", [f"{results[n]['seconds']:.1f} {results[n]['device']}"
                                   if results[n]["seconds"] is not None else "–" for n in names]))
    rows.append(("Kích thước (MB)", [f"{results[n]['size_mb']:.1f}"
                                     if results[n]["size_mb"] is not None else "–" for n in names]))

    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {label} | " + " | ".join(vals) + " |" for label, vals in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="testb", choices=["testa", "testb"],
                    help="testa = validation, testb = test (mặc định)")
    ap.add_argument("--only", nargs="+", metavar="TÊN",
                    help="chỉ chấm các mô hình này (crf, DistilBERT, bert-base-NER, ...)")
    ap.add_argument("--model", action="append", default=[], metavar="TÊN=ĐƯỜNG_DẪN",
                    help="thêm một mô hình token-classification của transformers")
    ap.add_argument("--save", action="store_true",
                    help="ghi bảng ra results/summary_ner_conll2003.md")
    args = ap.parse_args()

    models = dict(TRANSFORMER_MODELS)
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--model cần dạng TÊN=ĐƯỜNG_DẪN, nhận được: {spec}")
        models[name] = path
    wanted = {n.lower() for n in args.only} if args.only else None

    sents = read_conll(DATA_DIR / f"eng.{args.split}")
    y_true = [[label for _, _, label in s] for s in sents]

    results, local_preds = {}, {}
    def add(name, output):
        y_pred, seconds, size_mb, device = output
        if seconds is not None:
            local_preds[name] = y_pred
        results[name] = {"report": classification_report(y_true, y_pred, output_dict=True),
                         "seconds": seconds, "size_mb": size_mb, "device": device}
        print(f"{name}: micro-F1 = {results[name]['report']['micro avg']['f1-score']:.3f}", flush=True)

    if wanted is None or "crf" in wanted:
        add("CRF", predict_crf(sents))
    for name, path in models.items():
        if wanted is None or name.lower() in wanted:
            add(name, predict_transformer(path, sents))
    notes = []
    for f in sorted(PRED_DIR.glob("*.json")):            # dự đoán LLM đã lưu
        saved = json.loads(f.read_text(encoding="utf-8"))
        name = saved["name"]
        if saved.get("type") != "LLM":                   # file do chính script này ghi (CRF, BERT)
            continue
        if saved.get("split") != args.split or (wanted is not None and name.lower() not in wanted):
            continue
        assert [s["gold"] for s in saved["sentences"]] == y_true, f"{f.name}: không khớp với eng.{args.split}"
        add(name, ([s["pred"] for s in saved["sentences"]], None, None, None))
        notes.append(f"- `{name}`: {saved['model']}; dự đoán lưu trong "
                     f"[{f.name}](ner_predictions/{f.name}), {len(saved['unparsed_sentence_ids'])} câu không đọc được.")
    if not results:
        ap.error("không có mô hình nào khớp với --only")

    report = next(iter(results.values()))["report"]
    support = {t: int(report[t]["support"]) for t in ENTITY_TYPES}
    header = (f"CoNLL-2003 `eng.{args.split}`: {len(sents)} câu, "
              f"{int(report['micro avg']['support'])} thực thể, chấm mức thực thể (seqeval).")
    table = build_table(results, support)
    if notes:
        table += ("\n\nLLM (zero-shot, prompt trong `scripts/ner_prompt.txt`) được xem cả văn bản, "
                  "còn CRF và BERT chỉ xem từng câu:\n" + "\n".join(notes))
    print(f"\n{header}\n\n{table}")

    if args.save:
        out = ROOT / "results" / "summary_ner_conll2003.md"
        out.write_text(f"# So sánh các mô hình NER\n\n{header}\n\n"
                       "Xem và so sánh dự đoán từng câu: [ner_viewer.html](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/ner_viewer.html) (xem trực tuyến).\n\n"
                       f"{table}\n\n"
                       "Tạo bởi `python scripts/eval_ner.py --save`.\n")
        print(f"\nĐã ghi {out.relative_to(ROOT)}")

        # Lưu dự đoán của CRF / BERT để xem trong results/ner_viewer.html
        from datetime import datetime
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        for name, y_pred in local_preds.items():
            file_name = name.lower().replace("-", "_") + ".json"
            (PRED_DIR / file_name).write_text(json.dumps({
                "name": name, "model": name, "type": "local", "split": args.split,
                "time": datetime.now().isoformat(timespec="seconds"), "n_sentences": len(sents),
                "unparsed_sentence_ids": [],
                "sentences": [{"id": i, "tokens": [w for w, _, _ in s], "gold": g, "pred": p}
                              for i, (s, g, p) in enumerate(zip(sents, y_true, y_pred))]},
                ensure_ascii=False), encoding="utf-8")
            print(f"Đã ghi results/ner_predictions/{file_name}")


if __name__ == "__main__":
    main()
