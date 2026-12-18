"""Dự đoán NER zero-shot bằng LLM trên CoNLL-2003 và lưu vào results/ner_predictions/.

LLM nhận từng văn bản (các câu đã tách từ, không có nhãn) kèm prompt trong
scripts/ner_prompt.txt, và trả lại chính các câu đó với thực thể bọc trong thẻ
<PER>, <LOC>, <ORG>, <MISC>. Script đổi kết quả sang nhãn BIO cho từng từ; câu nào
LLM chép sai từ thì được hỏi lại riêng, vẫn sai thì coi như không có thực thể.

    # Gọi Qwen qua FIT API (cần FIT_API_TOKEN, FIT_BASE_URL, FIT_MODEL trong .env)
    python scripts/predict_ner_llm.py api --name qwen_fit_zeroshot

    # Nạp kết quả đã gán nhãn sẵn (vd. Claude Opus chạy trong Claude Code, không có API key)
    python scripts/predict_ner_llm.py import --name opus_claude --dir opus/ner_testb \\
        --model "Claude Opus 5.5 (Claude Code), zero-shot"

File đã có thì không gọi lại API, trừ khi thêm --force. Chấm điểm: python scripts/eval_ner.py
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

PRED_DIR = ROOT / "results" / "ner_predictions"
PROMPT = (ROOT / "scripts" / "ner_prompt.txt").read_text(encoding="utf-8")
TAG = re.compile(r"(</?(?:PER|LOC|ORG|MISC)>)")
BLOCK_SIZE = 30   # số câu tối đa trong một lần gọi API


def read_docs(split):
    """-> danh sách văn bản; mỗi văn bản là danh sách câu {"id", "tokens", "gold"}.
    id đánh số liên tục theo thứ tự trong file, giống read_conll của eval_ner.py."""
    docs, sent = [], []

    def flush():
        if sent:
            docs[-1].append({"tokens": [w for w, _ in sent], "gold": [g for _, g in sent]})
            sent.clear()

    with open(ROOT / "data" / "conll2003" / f"eng.{split}") as f:
        for line in f:
            line = line.strip()
            if line.startswith("-DOCSTART-"):
                flush()
                docs.append([])
            elif not line:
                flush()
            else:
                word, _pos, _chunk, ner = line.split()
                sent.append((word, ner))
    flush()
    docs = [d for d in docs if d]
    for i, s in enumerate(s for d in docs for s in d):
        s["id"] = i
    return docs


def parse_line(annotated, tokens):
    """Câu có thẻ -> nhãn BIO. Trả về None nếu các từ không khớp với câu gốc."""
    labels, words, current, begin = [], [], None, False
    for part in TAG.split(annotated):
        if TAG.fullmatch(part):
            if part.startswith("</"):
                current = None
            else:
                current, begin = part[1:-1], True
            continue
        for w in part.split():
            words.append(w)
            if current is None:
                labels.append("O")
            else:
                labels.append(("B-" if begin else "I-") + current)
                begin = False
    return labels if words == tokens else None


def parse_output(text, sents):
    """Văn bản LLM trả về -> {id: nhãn} cho những câu chép đúng."""
    by_id = {s["id"]: s for s in sents}
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s*[\t ]\s*(.*)$", line)
        if not m or int(m.group(1)) not in by_id:
            continue
        sid = int(m.group(1))
        labels = parse_line(m.group(2), by_id[sid]["tokens"])
        if labels is not None:
            out.setdefault(sid, labels)
    return out


def save(name, docs, preds, meta):
    sents = [s for d in docs for s in d]
    missing = [s["id"] for s in sents if s["id"] not in preds]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = {"name": name, **meta, "time": datetime.now().isoformat(timespec="seconds"),
           "n_sentences": len(sents), "unparsed_sentence_ids": missing,
           "sentences": [{"id": s["id"], "tokens": s["tokens"], "gold": s["gold"],
                          "pred": preds.get(s["id"], ["O"] * len(s["tokens"]))} for s in sents]}
    path = PRED_DIR / f"{name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    from seqeval.metrics import f1_score
    f1 = f1_score([s["gold"] for s in out["sentences"]], [s["pred"] for s in out["sentences"]])
    print(f"Đã ghi {path.relative_to(ROOT)}: {len(sents)} câu, {len(missing)} câu không đọc được "
          f"(coi như không có thực thể), micro-F1 = {f1:.3f}")


# ----------------------------------------------------------------------------- gọi API
def run_api(args):
    import openai
    client = openai.OpenAI(api_key=os.environ["FIT_API_TOKEN"], base_url=os.environ["FIT_BASE_URL"], timeout=300)
    model = os.environ["FIT_MODEL"]
    docs = read_docs(args.split)
    if args.limit_docs:
        docs = docs[:args.limit_docs]

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"ner_{args.name}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    lock = threading.Lock()
    stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def ask(sents, doc_id, stage):
        text = "\n".join(f"{s['id']}\t{' '.join(s['tokens'])}" for s in sents)
        max_tokens = min(8000, 300 + 4 * sum(len(s["tokens"]) for s in sents))
        rec = {"doc": doc_id, "stage": stage, "ids": [s["id"] for s in sents]}
        content = ""
        for attempt in range(3):
            try:
                r = client.chat.completions.create(
                    model=model, temperature=0, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": PROMPT},
                              {"role": "user", "content": f"# document {doc_id}\n{text}"}])
                content = r.choices[0].message.content or ""
                with lock:
                    stats["calls"] += 1
                    stats["prompt_tokens"] += r.usage.prompt_tokens
                    stats["completion_tokens"] += r.usage.completion_tokens
                break
            except Exception as e:
                rec["error"] = repr(e)
                time.sleep(2 ** attempt)
        rec["response"] = content
        with lock, open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return parse_output(content, sents)

    def label_doc(item):
        doc_id, doc = item
        got = {}
        for i in range(0, len(doc), BLOCK_SIZE):
            block = doc[i:i + BLOCK_SIZE]
            got.update(ask(block, doc_id, "doc"))
            failed = [s for s in block if s["id"] not in got]
            if failed and len(failed) < len(block):      # hỏi lại riêng nhóm câu bị sai
                got.update(ask(failed, doc_id, "retry"))
            for s in block:                               # cuối cùng hỏi từng câu một
                if s["id"] not in got:
                    got.update(ask([s], doc_id, "single"))
        return got

    start, preds = time.time(), {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, got in enumerate(ex.map(label_doc, enumerate(docs)), 1):
            preds.update(got)
            if n % 25 == 0 or n == len(docs):
                print(f"  {n}/{len(docs)} văn bản, {time.time() - start:.0f}s", flush=True)
    print(f"  {stats['calls']} lần gọi API, {stats['prompt_tokens']} + {stats['completion_tokens']} token; log: "
          f"{log_file.relative_to(ROOT)}")
    save(args.name, docs, preds, {
        "model": args.model or f"{model} (FIT API), zero-shot", "type": "LLM", "split": args.split,
        "prompt": "scripts/ner_prompt.txt", "seconds": round(time.time() - start, 1),
        "api_calls": stats["calls"], "log": str(log_file.relative_to(ROOT))})


# ----------------------------------------------------------------------------- nạp file có sẵn
def run_import(args):
    docs = read_docs(args.split)
    sents = [s for d in docs for s in d]
    files = sorted(Path(args.dir).glob("*.txt"))
    if not files:
        sys.exit(f"Không thấy file .txt nào trong {args.dir}")
    preds = {}
    for f in files:
        preds.update(parse_output(f.read_text(encoding="utf-8"), sents))
    save(args.name, docs, preds, {"model": args.model or args.name, "type": "LLM", "split": args.split,
                                  "prompt": "scripts/ner_prompt.txt", "source": str(args.dir)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("api", "import"):
        p = sub.add_parser(cmd)
        p.add_argument("--name", required=True, help="tên file kết quả (không có .json)")
        p.add_argument("--model", help="mô tả mô hình ghi vào file kết quả")
        p.add_argument("--split", default="testb", choices=["testa", "testb"])
        p.add_argument("--force", action="store_true", help="ghi đè file kết quả đã có")
    sub.choices["api"].add_argument("--workers", type=int, default=8)
    sub.choices["api"].add_argument("--limit-docs", type=int, help="chỉ chạy N văn bản đầu (để thử)")
    sub.choices["import"].add_argument("--dir", required=True, help="thư mục chứa các file .txt đã gán nhãn")
    args = ap.parse_args()

    if (PRED_DIR / f"{args.name}.json").exists() and not args.force:
        sys.exit(f"results/ner_predictions/{args.name}.json đã có, bỏ qua (thêm --force để ghi đè)")
    {"api": run_api, "import": run_import}[args.cmd](args)
