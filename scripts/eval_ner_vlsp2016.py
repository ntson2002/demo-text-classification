"""So sánh các mô hình NER tiếng Việt trên tập test VLSP 2016 (data/vlsp2016/test.txt).

Chấm ở mức thực thể bằng seqeval (một thực thể chỉ đúng khi đúng cả biên lẫn loại).

    python scripts/eval_ner_vlsp2016.py                 # CRF + PhoBERT + các dự đoán LLM đã lưu
    python scripts/eval_ner_vlsp2016.py --only crf      # chỉ một số mô hình (theo tên cột)
    python scripts/eval_ner_vlsp2016.py --save          # ghi bảng ra results/summary_ner_vlsp2016.md và
                                                        # dự đoán của CRF/PhoBERT vào results/vlsp2016_predictions/

Mô hình cần có sẵn:
    output/crf_vlsp2016.pkl          tạo bởi Lab2.8-Extraction-NER-VLSP2016-CRF.ipynb
    output/ner_vlsp2016_phobert      tạo bởi Lab2.7-Extraction-NER-VLSP2016-PhoBERT.ipynb

Dự đoán của LLM lưu sẵn trong results/vlsp2016_predictions/*.json (Qwen: tạo bởi
Lab2.9-Extraction-NER-VLSP2016-LLM-Qwen.ipynb) cũng được chấm và thêm vào bảng;
script này không gọi API.
"""

import argparse
import json
import os
import pickle
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # chỉ dùng 1 GPU

from seqeval.metrics import classification_report

TEST_FILE = ROOT / "data" / "vlsp2016" / "test.txt"
CRF_PATH = ROOT / "output" / "crf_vlsp2016.pkl"
PHOBERT_PATH = ROOT / "output" / "ner_vlsp2016_phobert"
PRED_DIR = ROOT / "results" / "vlsp2016_predictions"
SPLIT = "vlsp2016 test"
ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
VIEWER_URL = ("https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/"
              "blob/main/results/ner_vlsp2016_viewer.html")


def read_conll(path):
    """Đọc file 2 cột -> danh sách câu, mỗi câu là danh sách (từ, nhãn NER)."""
    sents, sent = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if sent:
                    sents.append(sent)
                sent = []
            else:
                word, ner = line.split("\t")
                sent.append((word, ner))
    if sent:
        sents.append(sent)
    return sents


# --- Đặc trưng CRF: giống hệt notebook Lab2.8 ---------------------------------

def word_shape(word):
    syllables = word.split("_")
    return {
        "lower": word.lower(),
        "istitle": word[0].isupper(),
        "isupper": word.isupper(),
        "isdigit": word.isdigit(),
        "alltitle": all(s[:1].isupper() for s in syllables),
    }


def word2features(sent, i):
    word = sent[i][0]
    syllables = word.split("_")
    features = {"bias": 1.0}
    features.update({"word." + k: v for k, v in word_shape(word).items()})
    features.update({
        "word.n_syllables": len(syllables),
        "word.first_syllable": syllables[0].lower(),
        "word.last_syllable": syllables[-1].lower(),
        "word.has_digit": any(ch.isdigit() for ch in word),
        "word.is_punct": not any(ch.isalnum() for ch in word),
    })
    for offset in (-2, -1, 1, 2):
        j = i + offset
        if 0 <= j < len(sent):
            features.update({f"{offset:+d}:word.{k}": v for k, v in word_shape(sent[j][0]).items()})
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


def predict_phobert(sents, batch_size=64, max_len=256):
    """Tokenizer của PhoBERT không có word_ids(), nên tokenize từng từ như Lab2.7."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(PHOBERT_PATH)
    model = AutoModelForTokenClassification.from_pretrained(PHOBERT_PATH).to(device).eval()

    y_pred, start = [], time.time()
    for b in range(0, len(sents), batch_size):
        batch = sents[b:b + batch_size]
        encoded = []
        for sent in batch:
            ids, first = [tokenizer.cls_token_id], []          # first = vị trí subword đầu của mỗi từ
            for word, _ in sent:
                piece = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(word)) or [tokenizer.unk_token_id]
                if len(ids) + len(piece) > max_len - 1:
                    break
                first.append(len(ids))
                ids += piece
            encoded.append((ids + [tokenizer.sep_token_id], first))
        width = max(len(ids) for ids, _ in encoded)
        input_ids = torch.tensor([ids + [tokenizer.pad_token_id] * (width - len(ids)) for ids, _ in encoded])
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in encoded])
        with torch.no_grad():
            pred_ids = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).cpu()
        for j, (sent, (_, first)) in enumerate(zip(batch, encoded)):
            labels = [model.config.id2label[pred_ids[j, pos].item()] for pos in first]
            y_pred.append(labels + ["O"] * (len(sent) - len(labels)))    # từ bị cắt -> "O"
    seconds = time.time() - start
    size_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6
    return y_pred, seconds, size_mb, "GPU" if device == "cuda" else "CPU"


LOCAL_MODELS = {"CRF": predict_crf, "PhoBERT": predict_phobert}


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
    ap.add_argument("--only", nargs="+", metavar="TÊN",
                    help="chỉ chấm các mô hình này (crf, phobert, qwen_fit_zeroshot, ...)")
    ap.add_argument("--save", action="store_true",
                    help="ghi bảng ra results/summary_ner_vlsp2016.md")
    args = ap.parse_args()
    wanted = {n.lower() for n in args.only} if args.only else None

    sents = read_conll(TEST_FILE)
    tokens = [[w for w, _ in s] for s in sents]
    y_true = [[label for _, label in s] for s in sents]

    results, local_preds = {}, {}
    def add(name, output):
        y_pred, seconds, size_mb, device = output
        if seconds is not None:
            local_preds[name] = y_pred
        results[name] = {"report": classification_report(y_true, y_pred, output_dict=True),
                         "seconds": seconds, "size_mb": size_mb, "device": device}
        print(f"{name}: micro-F1 = {results[name]['report']['micro avg']['f1-score']:.3f}", flush=True)

    for name, predict in LOCAL_MODELS.items():
        if wanted is None or name.lower() in wanted:
            add(name, predict(sents))
    notes = []
    for f in sorted(PRED_DIR.glob("*.json")):            # dự đoán LLM đã lưu
        saved = json.loads(f.read_text(encoding="utf-8"))
        name = saved["name"]
        if saved.get("type") != "LLM":                   # file do chính script này ghi (CRF, PhoBERT)
            continue
        if wanted is not None and name.lower() not in wanted:
            continue
        assert [s["tokens"] for s in saved["sentences"]] == tokens, f"{f.name}: không khớp với tập test"
        add(name, ([s["pred"] for s in saved["sentences"]], None, None, None))
        notes.append(f"- `{name}`: {saved['model']}; dự đoán lưu trong "
                     f"[{f.name}](vlsp2016_predictions/{f.name}), {len(saved['unparsed_sentence_ids'])} câu không đọc được.")
    if not results:
        ap.error("không có mô hình nào khớp với --only")

    report = next(iter(results.values()))["report"]
    support = {t: int(report[t]["support"]) for t in ENTITY_TYPES}
    header = (f"VLSP 2016 `test.txt`: {len(sents)} câu, "
              f"{int(report['micro avg']['support'])} thực thể, chấm mức thực thể (seqeval).")
    table = build_table(results, support)
    if notes:
        table += ("\n\nLLM (zero-shot, prompt trong `scripts/ner_prompt_vlsp2016.txt`) được xem nhiều câu liên tiếp "
                  "làm ngữ cảnh, còn CRF và PhoBERT chỉ xem từng câu:\n" + "\n".join(notes))
    print(f"\n{header}\n\n{table}")

    if args.save:
        out = ROOT / "results" / "summary_ner_vlsp2016.md"
        out.write_text(f"# So sánh các mô hình NER tiếng Việt\n\n{header}\n\n"
                       f"Xem và so sánh dự đoán từng câu: [ner_vlsp2016_viewer.html]({VIEWER_URL}) (xem trực tuyến).\n\n"
                       f"{table}\n\n"
                       "Tạo bởi `python scripts/eval_ner_vlsp2016.py --save`.\n", encoding="utf-8")
        print(f"\nĐã ghi {out.relative_to(ROOT)}")

        PRED_DIR.mkdir(parents=True, exist_ok=True)      # để xem trong results/ner_vlsp2016_viewer.html
        for name, y_pred in local_preds.items():
            file_name = name.lower() + ".json"
            (PRED_DIR / file_name).write_text(json.dumps({
                "name": name, "model": name, "type": "local", "split": SPLIT,
                "time": datetime.now().isoformat(timespec="seconds"), "n_sentences": len(sents),
                "unparsed_sentence_ids": [],
                "sentences": [{"id": i, "tokens": t, "gold": g, "pred": p}
                              for i, (t, g, p) in enumerate(zip(tokens, y_true, y_pred))]},
                ensure_ascii=False), encoding="utf-8")
            print(f"Đã ghi results/vlsp2016_predictions/{file_name}")


if __name__ == "__main__":
    main()
