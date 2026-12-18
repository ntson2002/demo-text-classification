"""Chạy lại inference của tất cả các model trên TREC test (500 câu, nhãn coarse)
và cập nhật bảng so sánh results/summary_trec_coarse.md.

Mỗi model ghi dự đoán vào results/trec_predictions/<tên>.json. Model nào đã có file
dự đoán thì được bỏ qua, trừ khi truyền --force.

Các model gọi API trả phí (openai, qwen, jev) không bao giờ được gọi lại nếu
không có --call-api: mặc định script dùng lại dự đoán đã lưu, kể cả khi có --force.

    python scripts/eval_trec.py                 # chạy model còn thiếu (không gọi API)
    python scripts/eval_trec.py --force         # chạy lại model cục bộ (classical, bert)
    python scripts/eval_trec.py --only qwen jev --call-api          # gọi API cho model còn thiếu
    python scripts/eval_trec.py --only qwen jev --call-api --force  # gọi lại API dù đã có kết quả
    python scripts/eval_trec.py --summary-only  # chỉ tạo lại bảng

Cấu hình của từng model giống notebook gốc:
    Lab1.1  CountVectorizer(1,3) + LinearSVC
    Lab1.2  Pipeline Count(1,2) + TF-IDF + LinearSVC
    Lab1.3  Pipeline Count(1,2) + TF-IDF + LinearSVC(C=3)
    Lab1.4-Classification-TREC-BERT  output/trec_model (best checkpoint) và output/trec_model/checkpoint-1364
    Lab1.6-Classification-TREC-LLM-OpenAI / Lab1.7-Classification-TREC-LLM-Qwen  zero-shot và few-shot (3 ví dụ/nhãn, seed 42)
    Lab1.8-Classification-TREC-DecisionModel  TypeSafe jev-latest, choice với 6 nhãn
    opus/  Claude Opus 5.5: không gọi lại được qua API, chỉ chấm lại từ file có sẵn
"""

import argparse
import codecs
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
PRED_DIR = ROOT / "results" / "trec_predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")                           # proxy (HTTP_PROXY, ...) và khoá API
PROXY = os.environ.get("HTTPS_PROXY", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")   # 1 GPU trống, tránh treo multi-GPU
os.environ["TOKENIZERS_PARALLELISM"] = "false"

LABELS = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]


def read_trec(path):
    data = []
    with codecs.open(path, "rb") as f:
        for row in f:
            label, _, text = row.replace(b"\xf0", b" ").strip().decode().partition(" ")
            data.append({"text": text, "label": label.split(":")[0]})
    return data


TRAIN = read_trec("data/trec/train_5500.label")
TEST = read_trec("data/trec/TREC_10.label")
TEST_TEXTS = [d["text"] for d in TEST]


def save(name, preds, meta):
    assert len(preds) == len(TEST)
    out = {"name": name, **meta, "time": datetime.now().isoformat(timespec="seconds"),
           "predictions": [{"id": i, "text": d["text"], "gold": d["label"], "pred": p}
                           for i, (d, p) in enumerate(zip(TEST, preds))]}
    json.dump(out, open(PRED_DIR / f"{name}.json", "w"), ensure_ascii=False, indent=1)
    acc = sum(p == d["label"] for p, d in zip(preds, TEST)) / len(TEST)
    print(f"  -> {name}: accuracy = {acc:.3f}", flush=True)


# ----------------------------------------------------------------------------- classical ML
def run_classical():
    from sklearn import svm
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    from sklearn.pipeline import Pipeline

    X, y = [d["text"] for d in TRAIN], [d["label"] for d in TRAIN]
    configs = {
        "lab1_svm_count13": ("LinearSVC + Count 1-3gram", "Lab1.1",
                             Pipeline([("vect", CountVectorizer(ngram_range=(1, 3))),
                                       ("clf", svm.LinearSVC())])),
        "lab2_svm_tfidf12": ("LinearSVC + TF-IDF 1-2gram (Pipeline)", "Lab1.2",
                             Pipeline([("vect", CountVectorizer(ngram_range=(1, 2))),
                                       ("tfidf", TfidfTransformer(use_idf=True)),
                                       ("clf", svm.LinearSVC())])),
        "lab3_svm_tfidf12_c3": ("LinearSVC(C=3) + TF-IDF 1-2gram (GridSearch)", "Lab1.3",
                                Pipeline([("vect", CountVectorizer(ngram_range=(1, 2))),
                                          ("tfidf", TfidfTransformer(use_idf=True)),
                                          ("clf", svm.LinearSVC(C=3.0))])),
    }
    for name, (desc, nb, clf) in configs.items():
        clf.fit(X, y)
        save(name, list(clf.predict(TEST_TEXTS)),
             {"model": desc, "type": "Classical ML", "notebook": nb})


# ----------------------------------------------------------------------------- BERT
def run_bert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, path, desc in [
        ("bert_distilbert_best", "output/trec_model", "DistilBERT fine-tuned, best checkpoint (epoch 3, checkpoint-1023)"),
        ("bert_distilbert_ckpt1364", "output/trec_model/checkpoint-1364", "DistilBERT fine-tuned, last checkpoint (epoch 4, checkpoint-1364)"),
    ]:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        preds = []
        for i in range(0, len(TEST_TEXTS), 64):
            batch = tok(TEST_TEXTS[i:i + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                ids = model(**batch).logits.argmax(-1).tolist()
            preds += [model.config.id2label[j] for j in ids]
        save(name, preds, {"model": desc, "type": "Fine-tuned Transformer",
                           "notebook": "Lab1.4-Classification-TREC-BERT", "path": path})


# ----------------------------------------------------------------------------- LLM (OpenAI / Qwen)
SYSTEM_PROMPT = """You are a question classifier for the TREC question classification task.
Classify the question by the type of answer it expects, using exactly one of these labels:
- ABBR: abbreviation or expansion of an abbreviation (e.g. "What does NASA stand for?")
- DESC: description, definition, manner or reason (e.g. "What is a virus?", "Why is the sky blue?", "How do bees make honey?")
- ENTY: an entity such as an animal, color, food, product, event, language, sport, substance, term, etc.
- HUM: a person, group of people, organization or title (e.g. "Who invented the telephone?")
- LOC: a location such as a city, country, mountain, state (e.g. "Where is the Eiffel Tower?")
- NUM: a numeric value such as a date, count, distance, money, percentage, size, speed, temperature
"""

RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "question_class", "strict": True, "schema": {
    "type": "object", "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"], "additionalProperties": False}}}


def few_shot_messages():
    random.seed(42)          # giống notebook: random.seed(42) rồi random.sample
    msgs = []
    for lab in LABELS:
        for ex in random.sample([d for d in TRAIN if d["label"] == lab], 3):
            msgs += [{"role": "user", "content": ex["text"]},
                     {"role": "assistant", "content": json.dumps({"label": ex["label"]})}]
    return msgs


def run_chat_llm(prefix, client, model, notebook, workers=8):
    shots = few_shot_messages()

    def classify(q, few):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + (shots if few else []) + [{"role": "user", "content": q}]
        for attempt in range(5):
            try:
                r = client.chat.completions.create(model=model, messages=msgs, temperature=0,
                                                   response_format=RESPONSE_FORMAT)
                return json.loads(r.choices[0].message.content)["label"]
            except Exception as e:
                if attempt == 4:
                    print(f"    lỗi: {e!r} -> {q}", flush=True)
                    return "ERROR"
                time.sleep(2 ** attempt)

    for few in (False, True):
        mode = "few-shot (3 examples/class)" if few else "zero-shot"
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            preds = list(ex.map(lambda q: classify(q, few), TEST_TEXTS))
        print(f"  {prefix} {mode}: {time.time() - t0:.0f}s", flush=True)
        save(f"{prefix}_{'fewshot' if few else 'zeroshot'}", preds,
             {"model": f"{model} {mode}", "type": "LLM", "notebook": notebook})


def run_openai():
    import openai
    run_chat_llm("openai_gpt4omini", openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"]),
                 "gpt-4o-mini", "Lab1.6-Classification-TREC-LLM-OpenAI")


def run_qwen():
    import openai
    client = openai.OpenAI(api_key=os.environ["FIT_API_TOKEN"], base_url=os.environ["FIT_BASE_URL"])
    run_chat_llm("qwen_fit", client, os.environ["FIT_MODEL"], "Lab1.7-Classification-TREC-LLM-Qwen")


# ----------------------------------------------------------------------------- TypeSafe jev
JEV_QUESTIONS = {"answer_type": {
    "type": "choice",
    "instructions": "What type of answer does this question expect?",
    "criteria": {
        "ABBR": "An abbreviation, or the expansion/meaning of an abbreviation (e.g. 'What does NASA stand for?')",
        "DESC": "A description, definition, manner or reason (e.g. 'What is a virus?', 'Why is the sky blue?', 'How do bees make honey?')",
        "ENTY": "An entity such as an animal, color, food, product, event, language, sport, substance, term or other thing",
        "HUM": "A person, group of people, organization or title (e.g. 'Who invented the telephone?')",
        "LOC": "A location such as a city, country, mountain, state or other place (e.g. 'Where is the Eiffel Tower?')",
        "NUM": "A numeric value such as a date, count, distance, money, percentage, size, speed or temperature",
    }}}


def run_jev(workers=4):
    import threading
    import requests

    url = "https://api.typesafe.ai/v1/systemone"
    log_file = ROOT / "logs" / f"typesafe_trec_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    log_file.parent.mkdir(exist_ok=True)
    lock = threading.Lock()
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {os.environ['TYPESAFE_API_KEY']}"
    if PROXY:
        session.proxies = {"http": PROXY, "https": PROXY}

    def classify(d):
        payload = {"model": "jev-latest", "state": {"question": d["text"]}, "questions": JEV_QUESTIONS}
        rec = {"time": datetime.now().isoformat(timespec="seconds"), "url": url, "gold": d["label"], "request": payload}
        pred = "ERROR"
        for attempt in range(5):
            try:
                t0 = time.time()
                r = session.post(url, json=payload, timeout=60)
                rec.update(status_code=r.status_code, elapsed_s=round(time.time() - t0, 3))
                r.raise_for_status()
                rec["response"] = r.json()
                pred = rec["response"]["answers"]["answer_type"]["choice"]
                break
            except Exception as e:
                rec["error"] = repr(e)
                time.sleep(2 ** attempt)
        with lock, open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return pred

    with ThreadPoolExecutor(max_workers=workers) as ex:
        preds = list(ex.map(classify, TEST))
    print(f"  log: {log_file}", flush=True)
    save("typesafe_jev", preds, {"model": "jev-latest (TypeSafe decision model)", "type": "Decision model",
                                 "notebook": "Lab1.8-Classification-TREC-DecisionModel", "log": str(log_file.relative_to(ROOT))})


# ----------------------------------------------------------------------------- Opus (không gọi lại được)
def run_opus():
    src = json.load(open("opus/opus_trec_test_coarse_predictions.json"))
    assert [x["text"] for x in src] == TEST_TEXTS
    save("opus_claude", [x["pred_coarse"] for x in src],
         {"model": "Claude Opus 5.5 (Claude Code), zero-shot", "type": "LLM",
          "notebook": "opus/opus_trec_coarse_eval.py", "note": "dự đoán cũ, không chạy lại (không có API key Anthropic)"})


RUNNERS = {"classical": run_classical, "bert": run_bert, "openai": run_openai,
           "qwen": run_qwen, "jev": run_jev, "opus": run_opus}
OUTPUTS = {"classical": ["lab1_svm_count13", "lab2_svm_tfidf12", "lab3_svm_tfidf12_c3"],
           "bert": ["bert_distilbert_best", "bert_distilbert_ckpt1364"],
           "openai": ["openai_gpt4omini_zeroshot", "openai_gpt4omini_fewshot"],
           "qwen": ["qwen_fit_zeroshot", "qwen_fit_fewshot"],
           "jev": ["typesafe_jev"], "opus": ["opus_claude"]}
API_MODELS = {"openai", "qwen", "jev"}   # gọi API bên ngoài: chỉ chạy khi có --call-api


# ----------------------------------------------------------------------------- bảng so sánh
def write_summary():
    from sklearn.metrics import accuracy_score, f1_score

    rows = []
    for f in sorted(PRED_DIR.glob("*.json")):
        r = json.load(open(f))
        y = [p["gold"] for p in r["predictions"]]
        yp = [p["pred"] for p in r["predictions"]]
        rows.append({**r, "acc": accuracy_score(y, yp),
                     "f1": f1_score(y, yp, labels=LABELS, average="macro", zero_division=0),
                     "errors": sum(p == "ERROR" for p in yp), "file": f.name})
    rows.sort(key=lambda r: (-r["acc"], -r["f1"]))
    best = rows[0]["acc"]

    lines = ["# TREC question classification — coarse level (6 classes), test = 500 questions (TREC_10)", "",
             f"Cập nhật: {datetime.now():%Y-%m-%d %H:%M}, chạy lại bằng `python scripts/eval_trec.py`.", "",
             "Xem dự đoán từng câu và ma trận nhầm lẫn: [trec_viewer.html](https://htmlpreview.github.io/?https://github.com/ntson2002/demo-text-classification/blob/main/results/trec_viewer.html) (xem trực tuyến).", "",
             "| # | Model | Type | Notebook | Accuracy | Macro F1 | Predictions |",
             "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        acc = f"**{r['acc']:.3f}**" if r["acc"] == best else f"{r['acc']:.3f}"
        lines.append(f"| {i} | {r['model']} | {r['type']} | {r['notebook']} | {acc} | {r['f1']:.3f} | "
                     f"[{r['file']}](trec_predictions/{r['file']}) |")
    lines += ["", "Notes:",
              "- Mọi model được chấm trên cùng 500 câu với cùng hàm metric (sklearn, macro F1 trên 6 nhãn).",
              "- Classical ML được train lại từ đầu (vài giây) vì notebook không lưu model; cấu hình giống Lab1.1/1.2/1.3.",
              "- DistilBERT: `output/trec_model` là best checkpoint của lần train gần nhất (Lab1.4-Classification-TREC-BERT, "
              "checkpoint-1023 = epoch 3); `checkpoint-1364` là epoch 4. Cả notebook Final và notebook clean đều ghi "
              "vào `output/trec_model`, nên đây là model của lần train sau cùng.",
              "- LLM gọi với temperature=0; kết quả vẫn có thể lệch nhẹ giữa các lần chạy.",
              "- Claude Opus 5.5 không chạy lại được (không có API key Anthropic): dùng lại dự đoán trong "
              "`opus/opus_trec_test_coarse_predictions.json` (0.972; có 2 nhãn bị gõ đổi chỗ ở id 108/109, "
              "nếu sửa thì là 0.976)."]
    errs = [r for r in rows if r["errors"]]
    if errs:
        lines.append("- Có request lỗi (tính là sai): " + ", ".join(f"{r['file']} ({r['errors']})" for r in errs))
    Path("results/summary_trec_coarse.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(RUNNERS))
    ap.add_argument("--force", action="store_true", help="chạy lại cả model đã có file dự đoán")
    ap.add_argument("--call-api", action="store_true",
                    help="cho phép gọi API của LLM / TypeSafe (openai, qwen, jev); mặc định dùng lại kết quả đã lưu")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    if not args.summary_only:
        for key in args.only or RUNNERS:
            have = all((PRED_DIR / f"{n}.json").exists() for n in OUTPUTS[key])
            if key in API_MODELS and not args.call_api:
                print(f"[{key}] " + ("dùng lại kết quả đã lưu" if have else "CHƯA có kết quả")
                      + ", không gọi API (thêm --call-api để gọi)")
                continue
            if not args.force and have:
                print(f"[{key}] đã có, bỏ qua (dùng --force để chạy lại)")
                continue
            print(f"[{key}] đang chạy...", flush=True)
            try:
                RUNNERS[key]()
            except Exception as e:
                print(f"[{key}] LỖI: {e!r}", file=sys.stderr, flush=True)
    write_summary()
