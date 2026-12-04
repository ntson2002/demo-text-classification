"""Trang web demo cho Jev (TypeSafe): sửa request JSON, gửi đi, xem output.

Trình duyệt không gọi thẳng api.typesafe.ai (lộ API key, vướng CORS), nên server
Flask nhỏ này làm proxy: nhận nguyên body từ trang web, gắn Authorization rồi
chuyển tiếp tới POST /v1/systemone, trả lại nguyên văn response kèm thời gian gọi.
Các ví dụ mẫu nằm trong static/samples.js.

    .venv/bin/python jev-demo/app.py            # mở http://127.0.0.1:8766
    .venv/bin/python jev-demo/app.py --port 9000
"""

import argparse
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT.parent / ".env")

TYPESAFE_API_URL = os.environ.get("TYPESAFE_API_URL", "https://api.typesafe.ai")
TYPESAFE_API_KEY = os.environ.get("TYPESAFE_API_KEY", "")
TIMEOUT = 60

session = requests.Session()
session.trust_env = False  # bỏ qua HTTPS_PROXY (squid MITM TLS), xem CLAUDE.md
session.headers["Authorization"] = f"Bearer {TYPESAFE_API_KEY}"

app = Flask(__name__, static_folder=None)


@app.get("/")
def index():
    return send_from_directory(ROOT / "static", "index.html")


@app.get("/static/<path:name>")
def static_file(name):
    return send_from_directory(ROOT / "static", name)


@app.get("/api/models")
def models():
    try:
        response = session.get(f"{TYPESAFE_API_URL}/v1/models", timeout=TIMEOUT)
        return response.content, response.status_code, {"Content-Type": "application/json"}
    except requests.RequestException as exc:
        return jsonify({"error": str(exc)}), 502


@app.post("/api/systemone")
def systemone():
    """Chuyển tiếp nguyên body (không sửa gì) để trang web thấy đúng lỗi 422 nếu có."""
    started = time.perf_counter()
    try:
        response = session.post(
            f"{TYPESAFE_API_URL}/v1/systemone",
            data=request.get_data(),
            headers={"Content-Type": "application/json"},
            timeout=TIMEOUT,
        )
    except requests.RequestException as exc:
        return jsonify({"status": 0, "error": str(exc)}), 502
    elapsed_ms = (time.perf_counter() - started) * 1000
    try:
        body = response.json()
    except ValueError:
        body = response.text
    return jsonify(
        {
            "status": response.status_code,
            "latency_ms": round(elapsed_ms),
            "request_id": response.headers.get("x-typesafe-request-id"),
            "body": body,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not TYPESAFE_API_KEY:
        raise SystemExit(f"Thiếu TYPESAFE_API_KEY (export hoặc thêm vào {ROOT.parent / '.env'})")
    print(f"Mở http://127.0.0.1:{args.port}")
    app.run(host="127.0.0.1", port=args.port, threaded=True)
