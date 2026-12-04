"""MEDI-MERCY 웹 (EC2 Flask).

    /               한 페이지 화면 (업로드 → 데이터 분석 → 전처리 파이프라인)
    /api/data       화면 데이터 (static/data/pipelines.json + 업로드 기록)
    /api/upload     zip 업로드 → 내 S3 uploads/ 로 전달 (미리 서명된 주소 사용)
    /api/predict    사진 한 장 -> Lambda -> SageMaker Endpoint (수업 구조, 화면에서는 쓰지 않는다)
    /health         Flask 상태

EC2 역할은 S3 권한이 없다. 그래서 내 PC에서 만든 미리 서명된 PUT 주소(private/upload_slots.json, 7일)로
S3에 보낸다. 서명된 주소는 화면이나 API 응답에 절대 내보내지 않는다.
"""
import base64
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import boto3
import urllib3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_ZIP_BYTES = 3 * 1024 ** 3
HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "private"
SLOTS = PRIVATE / "upload_slots.json"
UPLOADS = PRIVATE / "uploads.json"
DATA = HERE / "static" / "data" / "pipelines.json"
_lock = threading.Lock()
_http = urllib3.PoolManager(timeout=urllib3.Timeout(connect=10, read=1800), retries=False)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Prefixed:
    """앞에서 읽은 몇 바이트를 다시 붙여 스트림처럼 읽게 한다."""

    def __init__(self, head, stream):
        self.head, self.stream = head, stream

    def read(self, size=-1):
        if self.head:
            if size is None or size < 0:
                out, self.head = self.head + self.stream.read(), b""
                return out
            out, self.head = self.head[:size], self.head[size:]
            if len(out) < size:
                out += self.stream.read(size - len(out))
            return out
        return self.stream.read(size)


def create_app(lambda_client=None, function_name=None, s3_put=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_ZIP_BYTES + 1024 * 1024
    app.json.ensure_ascii = False
    function = function_name or os.environ.get("LAMBDA_FUNCTION_NAME", "p1-cxr-aws-say3-13-predict")
    PRIVATE.mkdir(exist_ok=True)
    if lambda_client is None:
        lambda_client = boto3.client("lambda", region_name=os.environ.get("AWS_DEFAULT_REGION", "ap-northeast-2"),
            config=Config(connect_timeout=5, read_timeout=95, retries={"total_max_attempts": 1}))

    def default_put(url, body, length):
        response = _http.request("PUT", url, body=body, preload_content=True,
                                 headers={"Content-Type": "application/zip", "Content-Length": str(length)})
        return response.status, response.data[:300].decode("utf-8", "replace")
    put = s3_put or default_put

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        slots = read_json(SLOTS, {})
        return jsonify({"ok": True, "service": "EC2 Flask", "upload_slots_until": slots.get("expires_at")})

    @app.get("/api/data")
    def data():
        payload = read_json(DATA, {"pipelines": []})
        payload["uploads"] = [{k: u[k] for k in ("filename", "size_mb", "s3_uri", "uploaded_at", "status")}
                              for u in read_json(UPLOADS, [])]
        return jsonify(payload)

    @app.post("/api/upload")
    def upload():
        """본문 전체가 zip이다 (multipart가 아니다). 디스크에 저장하지 않고 S3로 흘려보낸다."""
        length = request.content_length
        name = os.path.basename(unquote(request.headers.get("X-Filename", "dataset.zip")))[:120] or "dataset.zip"
        if not length:
            return jsonify({"ok": False, "error": "파일 크기를 알 수 없다. 다시 선택한다"}), 411
        if length > MAX_ZIP_BYTES:
            return jsonify({"ok": False, "error": "zip은 3 GiB 이하만 받는다"}), 413
        if not name.lower().endswith(".zip"):
            return jsonify({"ok": False, "error": ".zip 파일만 올릴 수 있다"}), 400
        head = request.stream.read(4)
        if head != b"PK\x03\x04":
            return jsonify({"ok": False, "error": "zip 파일이 아니다"}), 400
        with _lock:
            slots = read_json(SLOTS, {})
            used = {u["slot"] for u in read_json(UPLOADS, [])}
            free = [s for s in slots.get("slots", []) if s["slot"] not in used]
            expired = slots.get("expires_at", "") < now()
            if not free or expired:
                return jsonify({"ok": False, "error": "업로드 칸이 없거나 만료됐다. 관리자가 업로드 칸을 다시 만들어야 한다"}), 503
            slot = free[0]
            uploads = read_json(UPLOADS, [])
            uploads.append({"slot": slot["slot"], "filename": name, "size_mb": round(length / 1024 ** 2, 1),
                            "s3_uri": slot["s3_uri"], "uploaded_at": now(), "status": "업로드 중"})
            write_json(UPLOADS, uploads)
        started = time.time()
        try:
            status, detail = put(slot["put_url"], Prefixed(head, request.stream), length)
        except Exception as error:                       # noqa: BLE001
            status, detail = 0, type(error).__name__
        with _lock:
            uploads = read_json(UPLOADS, [])
            for u in uploads:
                if u["slot"] == slot["slot"] and u["status"] == "업로드 중":
                    u["status"] = "엔진 실행 대기" if status == 200 else "업로드 실패"
            if status != 200:
                uploads = [u for u in uploads if not (u["slot"] == slot["slot"] and u["status"] == "업로드 실패")]
            write_json(UPLOADS, uploads)
        if status != 200:
            app.logger.error("S3 업로드 실패 status=%s %s", status, detail)
            return jsonify({"ok": False, "error": f"S3 업로드에 실패했다 (상태 {status})"}), 502
        return jsonify({"ok": True, "filename": name, "s3_uri": slot["s3_uri"], "size_mb": round(length / 1024 ** 2, 1),
                        "seconds": round(time.time() - started, 1), "status": "엔진 실행 대기"})

    @app.post("/api/predict")
    def predict():
        upload_file = request.files.get("image")
        if upload_file is None:
            return jsonify({"ok": False, "error": "image 항목으로 파일을 올리세요."}), 400
        body = upload_file.read(MAX_IMAGE_BYTES + 1)
        if not body or len(body) > MAX_IMAGE_BYTES:
            return jsonify({"ok": False, "error": "파일은 0보다 크고 2 MiB 이하여야 합니다."}), 400
        if body.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif body.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        else:
            return jsonify({"ok": False, "error": "실제 JPEG 또는 PNG 파일을 선택하세요."}), 400
        start = time.perf_counter()
        try:
            response = lambda_client.invoke(FunctionName=function, InvocationType="RequestResponse",
                Payload=json.dumps({"content_type": mime, "image_base64": base64.b64encode(body).decode("ascii")}).encode())
            result = json.loads(response["Payload"].read())
            if response.get("FunctionError") or not result.get("ok"):
                return jsonify({"ok": False, "error": result.get("error", "Lambda 실행 오류")}), 502
        except (BotoCoreError, ClientError, ValueError):
            app.logger.exception("Lambda 호출 실패")
            return jsonify({"ok": False, "error": "Lambda 연결에 실패했습니다. Endpoint가 켜져 있는지 확인하세요."}), 502
        result["web_roundtrip_ms"] = round((time.perf_counter() - start) * 1000, 2)
        result["input_sha256"] = hashlib.sha256(body).hexdigest()
        return jsonify(result)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify({"ok": False, "error": "파일이 너무 크다. zip은 3 GiB 이하"}), 413

    return app
